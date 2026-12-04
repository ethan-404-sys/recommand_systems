"""L1 BCT (Basket-Conditional Transformer): permutation-invariant Transformer encoder (Appendix B)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from slate_basket.models.base import BasketInstance, SlateRecommender, SlateRecord


def _freq_to_bucket(freq: int) -> int:
    """Map personal purchase frequency to bucket ID in {1..5} (0 reserved for padding/current context)."""
    if freq <= 0:
        return 0
    if freq == 1:
        return 1
    if freq == 2:
        return 2
    if freq <= 4:
        return 3
    if freq <= 8:
        return 4
    return 5


class BasketContextEncoder(nn.Module):
    """Shared BCT/AR encoder without positional embeddings, with tied item embeddings."""

    def __init__(
        self,
        n_items: int,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        dropout: float = 0.1,
        *,
        autoregressive: bool = False,
    ) -> None:
        super().__init__()
        self.n_items = n_items
        self.pad_id = n_items + int(autoregressive)
        self.d_model = d_model

        self.item_emb = nn.Embedding(self.pad_id + 1, d_model, padding_idx=self.pad_id)
        # 0 = PAD, 1 = history H, 2 = observed O, 3 = generated prefix (AR only).
        self.type_emb = nn.Embedding(3 + int(autoregressive), d_model, padding_idx=0)
        # Frequency bucket embedding for history items (0..5)
        self.freq_emb = nn.Embedding(6, d_model, padding_idx=0)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)

        nn.init.normal_(self.item_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[self.pad_id].zero_()

    def encode_context(
        self,
        token_ids: torch.Tensor,      # (B, L)
        type_ids: torch.Tensor,       # (B, L)
        freq_buckets: torch.Tensor,   # (B, L)
    ) -> torch.Tensor:
        """Encode (H, O, prefix) with a Transformer and masked mean pooling."""
        x = self.item_emb(token_ids) + self.type_emb(type_ids) + self.freq_emb(freq_buckets)
        pad_mask = token_ids == self.pad_id
        # Guard against completely empty contexts
        pad_mask[:, 0] &= ~pad_mask.all(dim=1)

        h = self.encoder(x, src_key_padding_mask=pad_mask)
        valid = (~pad_mask).unsqueeze(-1).to(h.dtype)
        # Upweight the current basket (observed or generated) relative to history.
        basket_weight = (type_ids >= 2).unsqueeze(-1).to(h.dtype) * 1.5
        weights = valid * (basket_weight + (type_ids == 1).unsqueeze(-1).to(h.dtype)).clamp(min=1e-4)
        pooled = (h * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        return self.out_norm(pooled)


class BCTModule(BasketContextEncoder):
    """Independent item scorer with a learned personal-frequency residual."""

    def __init__(
        self,
        n_items: int,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        dropout: float = 0.1,
        hist_res_dropout: float = 0.35,
    ) -> None:
        super().__init__(n_items, d_model, n_heads, n_layers, dropout)
        if not 0.0 <= hist_res_dropout <= 1.0:
            raise ValueError("hist_res_dropout must be in [0, 1]")
        self.hist_res_dropout = hist_res_dropout
        # Keep parameter names and shapes unchanged for existing checkpoints.
        self.output_bias = nn.Parameter(torch.zeros(n_items))
        self.hist_logfreq_weight = nn.Parameter(torch.tensor(1.0))
        self.hist_present_weight = nn.Parameter(torch.tensor(0.5))

    def _drop_history_residual(self, residual: torch.Tensor) -> torch.Tensor:
        # One inverted-dropout draw per order. When dropped, the encoder must
        # rank the whole catalog without the linear repeat shortcut.
        if not self.training or not self.hist_res_dropout:
            return residual
        keep = F.dropout(residual.new_ones((residual.shape[0], 1)), self.hist_res_dropout, training=True)
        return residual * keep

    def score_items(
        self,
        ctx: torch.Tensor,
        item_ids: torch.Tensor,
        cand_hist_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score candidate item IDs (B, C) using tied embeddings + personal-frequency residual."""
        cand_emb = self.item_emb(item_ids)                           # (B, C, d)
        cand_bias = self.output_bias[item_ids]                       # (B, C)
        logits = torch.einsum("bd,bcd->bc", ctx, cand_emb) + cand_bias
        if cand_hist_counts is not None:
            logf = torch.log1p(cand_hist_counts)
            pres = (cand_hist_counts > 0).to(logits.dtype)
            logf_bonus = self.hist_logfreq_weight * logf
            present_bonus = self.hist_present_weight * pres
            if not self.training or not self.hist_res_dropout:
                return logits + logf_bonus + present_bonus  # Preserve legacy eval arithmetic.
            logits = logits + self._drop_history_residual(logf_bonus + present_bonus)
        return logits

    def score_all_catalog_tensors(
        self,
        ctx: torch.Tensor,
        hist_ids: torch.Tensor | None = None,      # (B, H_res), pad_id = n_items
        hist_counts: torch.Tensor | None = None,   # (B, H_res), float32
    ) -> torch.Tensor:
        """Vectorized full-catalog scoring (B, V) with GPU scatter_add history residual."""
        w = self.item_emb.weight[: self.n_items]
        logits = F.linear(ctx, w, self.output_bias)
        if hist_ids is not None and hist_counts is not None:
            valid = hist_ids < self.n_items
            safe_ids = hist_ids.clamp(max=self.n_items - 1)
            bonus = (
                self.hist_logfreq_weight * torch.log1p(hist_counts)
                + self.hist_present_weight
            ) * valid.to(logits.dtype)
            logits.scatter_add_(1, safe_ids, self._drop_history_residual(bonus).to(logits.dtype))
        return logits

    def score_all_catalog(
        self,
        ctx: torch.Tensor,
        hist_freqs: Sequence[Mapping[int, int]] | None = None,
    ) -> torch.Tensor:
        """Score all catalog items (B, V) using tied embeddings + personal-frequency residual."""
        if hist_freqs is None:
            return self.score_all_catalog_tensors(ctx)
        h_ids, h_cnts = pack_history_residual_tensors(hist_freqs, pad_id=self.pad_id, max_hist_res=512)
        return self.score_all_catalog_tensors(
            ctx,
            h_ids.to(ctx.device, non_blocking=True),
            h_cnts.to(ctx.device, non_blocking=True),
        )


def pack_history_residual_tensors(
    hist_freqs: Sequence[Mapping[int, int]],
    pad_id: int,
    max_hist_res: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack user history dicts into padded (B, H_res) ID and count tensors for vectorized scatter_add."""
    bsz = len(hist_freqs)
    max_len = 1
    rows_id: list[list[int]] = []
    rows_cnt: list[list[float]] = []
    for hf in hist_freqs:
        if not hf:
            rows_id.append([])
            rows_cnt.append([])
            continue
        if len(hf) > max_hist_res:
            items_sorted = sorted(hf.items(), key=lambda kv: (-kv[1], kv[0]))[:max_hist_res]
        else:
            items_sorted = list(hf.items())
        ids = [int(it) for it, _ in items_sorted]
        cnts = [float(cnt) for _, cnt in items_sorted]
        if len(ids) > max_len:
            max_len = len(ids)
        rows_id.append(ids)
        rows_cnt.append(cnts)

    h_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    h_cnts = torch.zeros((bsz, max_len), dtype=torch.float32)
    for i, (ids, cnts) in enumerate(zip(rows_id, rows_cnt)):
        L = len(ids)
        if L > 0:
            h_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
            h_cnts[i, :L] = torch.tensor(cnts, dtype=torch.float32)
    return h_ids, h_cnts


def build_bct_tensors(
    hist_freqs: Sequence[Mapping[int, int]],
    obs_lists: Sequence[Sequence[int]],
    pad_id: int,
    max_hist: int = 48,
    max_obs: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack batch of (H_freq, O) into padded token, type, and frequency-bucket tensors."""
    bsz = len(obs_lists)
    max_len = 1
    packed: list[tuple[list[int], list[int], list[int]]] = []
    for hf, obs in zip(hist_freqs, obs_lists):
        obs_set = set(obs)
        if hf:
            top_h = sorted(
                ((it, cnt) for it, cnt in hf.items() if it not in obs_set),
                key=lambda kv: (-kv[1], kv[0]),
            )[:max_hist]
        else:
            top_h = []
        o_trunc = list(obs)[:max_obs]

        toks = [it for it, _ in top_h] + o_trunc
        types = [1] * len(top_h) + [2] * len(o_trunc)
        fb = [_freq_to_bucket(cnt) for _, cnt in top_h] + [0] * len(o_trunc)
        if len(toks) > max_len:
            max_len = len(toks)
        packed.append((toks, types, fb))

    token_t = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    type_t = torch.zeros((bsz, max_len), dtype=torch.long)
    freq_t = torch.zeros((bsz, max_len), dtype=torch.long)
    for i, (toks, types, fb) in enumerate(packed):
        L = len(toks)
        if L > 0:
            token_t[i, :L] = torch.tensor(toks, dtype=torch.long)
            type_t[i, :L] = torch.tensor(types, dtype=torch.long)
            freq_t[i, :L] = torch.tensor(fb, dtype=torch.long)
    return token_t, type_t, freq_t


def _gather_hist_counts(
    hist_freqs: Sequence[Mapping[int, int]],
    cand_mat: np.ndarray,
) -> torch.Tensor:
    bsz, c_len = cand_mat.shape
    out = np.zeros((bsz, c_len), dtype=np.float32)
    for i, hf in enumerate(hist_freqs):
        if not hf:
            continue
        row = cand_mat[i]
        for j in range(c_len):
            cnt = hf.get(int(row[j]))
            if cnt is not None:
                out[i, j] = float(cnt)
    return torch.from_numpy(out)


@dataclass
class BCTConfig:
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    dropout: float = 0.1
    max_hist: int = 48
    max_obs: int = 32
    max_hist_res: int = 256
    batch_size: int = 512
    lr: float = 1.5e-3
    weight_decay: float = 1e-4
    epochs: int = 12
    patience: int = 3
    n_negatives: int = 256
    max_train_samples_per_epoch: int = 0   # 0 = full training baskets (no subsampling)
    use_full_softmax: bool = True
    hist_res_dropout: float = 0.35
    hist_weight_decay: float = 1e-2


class BCTRecommender(SlateRecommender):
    """Basket-Conditional Transformer trainer and shared-pool scorer (L1 focal independent scorer)."""

    name = "BCT"
    level = "L1"
    prefix_consistent = True

    def __init__(
        self,
        n_items: int,
        config: BCTConfig | None = None,
        device: str | None = None,
    ) -> None:
        self.n_items = n_items
        self.cfg = config or BCTConfig()
        if not self.cfg.hist_weight_decay >= 0.0:
            raise ValueError("hist_weight_decay must be nonnegative")
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.model = BCTModule(
            n_items=n_items,
            d_model=self.cfg.d_model,
            n_heads=self.cfg.n_heads,
            n_layers=self.cfg.n_layers,
            dropout=self.cfg.dropout,
            hist_res_dropout=self.cfg.hist_res_dropout,
        ).to(self.device)
        self.seed = 13
        self.user_hist_freq: Mapping[str, Mapping[int, int]] = {}

    def _use_amp(self) -> bool:
        return self.device.type == "cuda" and torch.cuda.is_bf16_supported()

    @torch.no_grad()
    def _evaluate_val_recall(
        self,
        val_data: tuple[list[dict[int, int]], list[list[int]], list[set[int]]],
        k: int = 10,
        batch_size: int = 512,
    ) -> float:
        """Compute full-catalog Recall@K (excluding O) on held-out val_role == 'tuning' split."""
        val_h, val_o, val_t = val_data
        if not val_o:
            return 0.0
        self.model.eval()
        top_items, _ = self.topk_catalog_batch(val_h, val_o, top_n=k, batch_size=batch_size, exclude_observed=True)
        recalls = []
        for i, tgt_set in enumerate(val_t):
            if not tgt_set:
                continue
            hits = sum(1 for it in top_items[i].tolist() if it in tgt_set)
            recalls.append(hits / len(tgt_set))
        self.model.train()
        return float(np.mean(recalls)) if recalls else 0.0

    def fit(
        self,
        train_data: list[tuple[dict[int, int], list[int]]],
        val_data: tuple[list[dict[int, int]], list[list[int]], list[set[int]]] | None = None,
        seed: int = 13,
    ) -> None:
        """Train BCT with unbiased multi-positive full-catalog cross-entropy (Appendix B).

        Pre-sorts user histories once to keep GPU utilization high, masks observed items O from
        the softmax denominator (matching basket completion T cap O = empty), and supports early
        stopping strictly on the disjoint `val_role == 'tuning'` subset.
        """
        self.seed = seed
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        rng = np.random.default_rng(seed)

        # Pre-sort each example's history once so per-epoch batching is fast
        max_h_enc = self.cfg.max_hist
        max_h_res = self.cfg.max_hist_res
        pre_h_ids: list[np.ndarray] = []
        pre_h_cnts: list[np.ndarray] = []
        pre_h_fb: list[np.ndarray] = []
        pre_baskets: list[np.ndarray] = []
        for hf, basket in train_data:
            if hf:
                items_sorted = sorted(hf.items(), key=lambda kv: (-kv[1], kv[0]))[:max_h_res]
                ids_arr = np.fromiter((int(it) for it, _ in items_sorted), dtype=np.int32, count=len(items_sorted))
                cnts_arr = np.fromiter((float(c) for _, c in items_sorted), dtype=np.float32, count=len(items_sorted))
                fb_arr = np.fromiter((_freq_to_bucket(int(c)) for _, c in items_sorted), dtype=np.int8, count=len(items_sorted))
            else:
                ids_arr = np.empty(0, dtype=np.int32)
                cnts_arr = np.empty(0, dtype=np.float32)
                fb_arr = np.empty(0, dtype=np.int8)
            pre_h_ids.append(ids_arr)
            pre_h_cnts.append(cnts_arr)
            pre_h_fb.append(fb_arr)
            pre_baskets.append(np.asarray(basket, dtype=np.int32))

        opt = torch.optim.AdamW(
            self.model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay
        )

        n_total = len(train_data)
        cap = self.cfg.max_train_samples_per_epoch
        n_per_epoch = min(n_total, cap) if cap and cap > 0 else n_total
        steps_per_epoch = max(1, (n_per_epoch + self.cfg.batch_size - 1) // self.cfg.batch_size)
        total_steps = steps_per_epoch * self.cfg.epochs
        warmup_steps = min(steps_per_epoch, max(10, total_steps // 10))

        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(max(1, warmup_steps))
            prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

        use_full_sm = self.cfg.use_full_softmax or self.device.type == "cuda"
        use_amp = self._use_amp()
        pad_id = self.model.pad_id

        # Negative sampling CDF only if running sampled-softmax fallback on CPU
        neg_cdf: np.ndarray | None = None
        if not use_full_sm:
            item_freq = np.ones(self.n_items, dtype=np.float64)
            for b_arr in pre_baskets:
                item_freq[b_arr] += 1.0
            neg_probs = np.power(item_freq, 0.75)
            neg_probs /= neg_probs.sum()
            neg_cdf = np.cumsum(neg_probs)
            neg_cdf[-1] = 1.0

        best_val = -1.0
        best_state: dict | None = None
        no_improve = 0

        print(
            f"  [BCT seed={seed}] device={self.device} amp_bf16={use_amp} full_softmax={use_full_sm} "
            f"d_model={self.cfg.d_model} layers={self.cfg.n_layers} "
            f"samples/epoch={n_per_epoch:,}/{n_total:,} batch={self.cfg.batch_size}",
            flush=True,
        )

        self.model.train()
        for epoch in range(1, self.cfg.epochs + 1):
            t0 = time.perf_counter()
            if n_per_epoch < n_total:
                indices = rng.choice(n_total, size=n_per_epoch, replace=False)
            else:
                indices = rng.permutation(n_total)

            total_loss = 0.0
            n_batches = 0

            for start in range(0, len(indices), self.cfg.batch_size):
                batch_idx = indices[start : start + self.cfg.batch_size]
                bsz = len(batch_idx)

                # Pack encoder tokens, history residuals, observed mask, and target indices
                tok_rows: list[np.ndarray] = []
                typ_rows: list[np.ndarray] = []
                fb_rows: list[np.ndarray] = []
                obs_rows: list[np.ndarray] = []
                tgt_rows: list[np.ndarray] = []
                h_res_id_rows: list[np.ndarray] = []
                h_res_cnt_rows: list[np.ndarray] = []

                max_tok_l = 1
                max_obs_l = 1
                max_tgt_l = 1
                max_hres_l = 1

                for idx in batch_idx:
                    ii = int(idx)
                    b_arr = pre_baskets[ii]
                    blen = len(b_arr)
                    m = max(1, int(rng.integers(1, blen)))
                    perm = rng.permutation(blen)
                    obs_arr = b_arr[perm[m:]]
                    tgt_arr = b_arr[perm[:m]]

                    h_ids_full = pre_h_ids[ii]
                    h_cnts_full = pre_h_cnts[ii]
                    h_fb_full = pre_h_fb[ii]

                    # Exclude observed items from H tokens in encoder
                    if len(h_ids_full) > 0:
                        obs_set = set(obs_arr.tolist())
                        keep_enc = [j for j, it in enumerate(h_ids_full.tolist()) if it not in obs_set][:max_h_enc]
                        h_enc_ids = h_ids_full[keep_enc]
                        h_enc_fb = h_fb_full[keep_enc]
                    else:
                        h_enc_ids = h_ids_full
                        h_enc_fb = h_fb_full

                    o_trunc = obs_arr[: self.cfg.max_obs]
                    n_he = len(h_enc_ids)
                    n_ot = len(o_trunc)
                    toks = np.concatenate((h_enc_ids, o_trunc)) if (n_he or n_ot) else np.empty(0, dtype=np.int32)
                    typs = np.empty(n_he + n_ot, dtype=np.int8)
                    typs[:n_he] = 1
                    typs[n_he:] = 2
                    fbs = np.empty(n_he + n_ot, dtype=np.int8)
                    fbs[:n_he] = h_enc_fb
                    fbs[n_he:] = 0

                    tok_rows.append(toks)
                    typ_rows.append(typs)
                    fb_rows.append(fbs)
                    obs_rows.append(obs_arr)
                    tgt_rows.append(tgt_arr[:32])
                    h_res_id_rows.append(h_ids_full)
                    h_res_cnt_rows.append(h_cnts_full)

                    if len(toks) > max_tok_l:
                        max_tok_l = len(toks)
                    if len(obs_arr) > max_obs_l:
                        max_obs_l = len(obs_arr)
                    if min(len(tgt_arr), 32) > max_tgt_l:
                        max_tgt_l = min(len(tgt_arr), 32)
                    if len(h_ids_full) > max_hres_l:
                        max_hres_l = len(h_ids_full)

                tok_mat = np.full((bsz, max_tok_l), pad_id, dtype=np.int64)
                typ_mat = np.zeros((bsz, max_tok_l), dtype=np.int64)
                fb_mat = np.zeros((bsz, max_tok_l), dtype=np.int64)
                obs_mat = np.full((bsz, max_obs_l), pad_id, dtype=np.int64)
                tgt_mat = np.full((bsz, max_tgt_l), pad_id, dtype=np.int64)
                tgt_msk = np.zeros((bsz, max_tgt_l), dtype=np.float32)
                hres_id_mat = np.full((bsz, max_hres_l), pad_id, dtype=np.int64)
                hres_cnt_mat = np.zeros((bsz, max_hres_l), dtype=np.float32)

                for i in range(bsz):
                    lt = len(tok_rows[i])
                    if lt > 0:
                        tok_mat[i, :lt] = tok_rows[i]
                        typ_mat[i, :lt] = typ_rows[i]
                        fb_mat[i, :lt] = fb_rows[i]
                    lo = len(obs_rows[i])
                    if lo > 0:
                        obs_mat[i, :lo] = obs_rows[i]
                    lg = len(tgt_rows[i])
                    if lg > 0:
                        tgt_mat[i, :lg] = tgt_rows[i]
                        tgt_msk[i, :lg] = 1.0
                    lh = len(h_res_id_rows[i])
                    if lh > 0:
                        hres_id_mat[i, :lh] = h_res_id_rows[i]
                        hres_cnt_mat[i, :lh] = h_res_cnt_rows[i]

                tok_t = torch.from_numpy(tok_mat).to(self.device, non_blocking=True)
                typ_t = torch.from_numpy(typ_mat).to(self.device, non_blocking=True)
                fb_t = torch.from_numpy(fb_mat).to(self.device, non_blocking=True)
                obs_t = torch.from_numpy(obs_mat).to(self.device, non_blocking=True)
                tgt_t = torch.from_numpy(tgt_mat).to(self.device, non_blocking=True)
                tgt_m = torch.from_numpy(tgt_msk).to(self.device, non_blocking=True)
                hres_id_t = torch.from_numpy(hres_id_mat).to(self.device, non_blocking=True)
                hres_cnt_t = torch.from_numpy(hres_cnt_mat).to(self.device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    ctx = self.model.encode_context(tok_t, typ_t, fb_t)
                    if use_full_sm:
                        logits = self.model.score_all_catalog_tensors(ctx, hres_id_t, hres_cnt_t)
                        # Mask observed items O strictly out of denominator (pad_id lands in col n_items)
                        obs_mask = torch.zeros((bsz, self.n_items + 1), dtype=torch.bool, device=self.device)
                        obs_mask.scatter_(1, obs_t, True)
                        logits_f32 = logits.float().masked_fill(obs_mask[:, : self.n_items], -1e9)
                        log_probs = F.log_softmax(logits_f32, dim=-1)
                        safe_t = tgt_t.clamp(max=self.n_items - 1)
                        gathered = log_probs.gather(1, safe_t)
                        per_ex = -(gathered * tgt_m).sum(dim=1) / tgt_m.sum(dim=1).clamp(min=1.0)
                        loss = per_ex.mean()
                    else:
                        assert neg_cdf is not None
                        rand_negs = np.searchsorted(neg_cdf, rng.random(self.cfg.n_negatives)).astype(np.int64)
                        pos_pick = np.array([int(r[0]) for r in tgt_rows], dtype=np.int64)
                        cand_mat = np.empty((bsz, 1 + self.cfg.n_negatives), dtype=np.int64)
                        cand_mat[:, 0] = pos_pick
                        cand_mat[:, 1:] = rand_negs[None, :]
                        cand_t = torch.from_numpy(cand_mat).to(self.device)
                        # Gather history counts for sampled candidates
                        cand_h = _gather_hist_counts(
                            [train_data[int(idx)][0] for idx in batch_idx], cand_mat
                        ).to(self.device)
                        logits = self.model.score_items(ctx, cand_t, cand_hist_counts=cand_h).float()
                        collision = cand_t[:, 1:] == cand_t[:, :1]
                        collision |= (cand_t[:, 1:, None] == obs_t[:, None, :]).any(dim=-1)
                        logits[:, 1:] = logits[:, 1:].masked_fill(collision, -1e9)
                        labels = torch.zeros(bsz, dtype=torch.long, device=self.device)
                        loss = F.cross_entropy(logits, labels)

                if self.cfg.hist_weight_decay:
                    loss = loss + self.cfg.hist_weight_decay * (
                        self.model.hist_logfreq_weight.square() + self.model.hist_present_weight.square()
                    )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                scheduler.step()

                total_loss += float(loss.item())
                n_batches += 1

            dt = time.perf_counter() - t0
            msg = (
                f"  [BCT seed={seed}] epoch {epoch}/{self.cfg.epochs} | "
                f"loss={total_loss / max(1, n_batches):.4f} | "
                f"w_logf={self.model.hist_logfreq_weight.item():.3f} "
                f"w_pres={self.model.hist_present_weight.item():.3f} | "
                f"lr={scheduler.get_last_lr()[0]:.2e} | {dt:.1f}s"
            )
            if val_data is not None:
                val_rec = self._evaluate_val_recall(val_data, k=10)
                msg += f" | val_tuning_Recall@10={val_rec:.4f}"
                if val_rec > best_val + 1e-4:
                    best_val = val_rec
                    best_state = copy.deepcopy(self.model.state_dict())
                    no_improve = 0
                else:
                    no_improve += 1
                print(msg, flush=True)
                if no_improve >= self.cfg.patience:
                    print(f"  [BCT seed={seed}] Early stopping at epoch {epoch} (best val Recall@10={best_val:.4f}).", flush=True)
                    break
            else:
                print(msg, flush=True)

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()

    @torch.no_grad()
    def score_batch_candidates(
        self,
        hist_freqs: Sequence[Mapping[int, int]],
        obs_lists: Sequence[Sequence[int]],
        candidate_pools: Sequence[Sequence[int]],
        batch_size: int = 512,
    ) -> np.ndarray:
        """Score fixed-size candidate pools (N_orders, N_pool) in fast batched forward passes."""
        self.model.eval()
        n_orders = len(obs_lists)
        pool_len = len(candidate_pools[0])
        out = np.empty((n_orders, pool_len), dtype=np.float32)
        use_amp = self._use_amp()

        for start in range(0, n_orders, batch_size):
            end = min(n_orders, start + batch_size)
            sub_h = hist_freqs[start:end]
            cand_arr = np.asarray(candidate_pools[start:end], dtype=np.int64)
            tok_t, typ_t, frq_t = build_bct_tensors(
                sub_h,
                obs_lists[start:end],
                pad_id=self.model.pad_id,
                max_hist=self.cfg.max_hist,
                max_obs=self.cfg.max_obs,
            )
            cand_h = _gather_hist_counts(sub_h, cand_arr).to(self.device, non_blocking=True)
            cand_t = torch.from_numpy(cand_arr).to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                ctx = self.model.encode_context(
                    tok_t.to(self.device, non_blocking=True),
                    typ_t.to(self.device, non_blocking=True),
                    frq_t.to(self.device, non_blocking=True),
                )
                logits = self.model.score_items(ctx, cand_t, cand_hist_counts=cand_h)
            out[start:end] = logits.float().cpu().numpy()
        return out

    @torch.no_grad()
    def topk_catalog_batch(
        self,
        hist_freqs: Sequence[Mapping[int, int]],
        obs_lists: Sequence[Sequence[int]],
        top_n: int = 250,
        batch_size: int = 512,
        exclude_observed: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return top_n catalog items and their BCT logits per order (used by candidate pool builder)."""
        self.model.eval()
        n_orders = len(obs_lists)
        k_use = min(top_n, self.n_items)
        top_items = np.empty((n_orders, k_use), dtype=np.int32)
        top_scores = np.empty((n_orders, k_use), dtype=np.float32)
        use_amp = self._use_amp()

        for start in range(0, n_orders, batch_size):
            end = min(n_orders, start + batch_size)
            sub_h = hist_freqs[start:end]
            sub_o = obs_lists[start:end]
            tok_t, typ_t, frq_t = build_bct_tensors(
                sub_h,
                sub_o,
                pad_id=self.model.pad_id,
                max_hist=self.cfg.max_hist,
                max_obs=self.cfg.max_obs,
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                ctx = self.model.encode_context(
                    tok_t.to(self.device, non_blocking=True),
                    typ_t.to(self.device, non_blocking=True),
                    frq_t.to(self.device, non_blocking=True),
                )
                full_logits = self.model.score_all_catalog(ctx, hist_freqs=sub_h).float()

            if exclude_observed:
                for i, obs in enumerate(sub_o):
                    if len(obs) > 0:
                        valid_o = [int(x) for x in obs if 0 <= int(x) < self.n_items]
                        if valid_o:
                            full_logits[i, valid_o] = -1e9

            vals, idxs = torch.topk(full_logits, k=k_use, dim=1)
            top_items[start:end] = idxs.cpu().numpy().astype(np.int32)
            top_scores[start:end] = vals.cpu().numpy().astype(np.float32)
        return top_items, top_scores

    def get_normalized_item_embeddings(self) -> np.ndarray:
        """Return L2-normalized item embedding matrix (n_items, d_model) for MMR & DPP."""
        with torch.no_grad():
            w = self.model.item_emb.weight[: self.n_items].detach().cpu().numpy().astype(np.float32)
        norms = np.linalg.norm(w, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return w / norms

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "n_items": self.n_items,
                "cfg": self.cfg.__dict__,
                "seed": self.seed,
                "state_dict": self.model.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, device: str | None = None) -> "BCTRecommender":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        valid_fields = set(BCTConfig.__dataclass_fields__.keys())
        cfg_dict = {k: v for k, v in ckpt["cfg"].items() if k in valid_fields}
        rec = cls(n_items=int(ckpt["n_items"]), config=BCTConfig(**cfg_dict), device=device)
        rec.seed = int(ckpt["seed"])
        rec.model.load_state_dict(ckpt["state_dict"])
        rec.model.eval()
        return rec

    def recommend_slate(self, instance: BasketInstance, k: int = 10) -> SlateRecord:
        t0 = time.perf_counter()
        hf = self.user_hist_freq.get(instance.user_id, {})
        scores = self.score_batch_candidates([hf], [instance.observed_items], [instance.candidate_pool])[0]
        order = np.argsort(-scores, kind="mergesort")
        slate = [int(instance.candidate_pool[idx]) for idx in order[:k]]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return SlateRecord(
            dataset=instance.dataset,
            method=self.name,
            level=self.level,
            checkpoint=f"bct_seed{self.seed}",
            seed=self.seed,
            user_id=instance.user_id,
            order_id=instance.order_id,
            mask_id=instance.mask_id,
            pool_id=instance.pool_id,
            k=k,
            slate=slate,
            latency_ms=dt_ms,
            forward_passes=1,
        )
