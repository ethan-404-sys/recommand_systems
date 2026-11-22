"""L1 BCT (Basket-Conditional Transformer): permutation-invariant Transformer encoder (Appendix B)."""

from __future__ import annotations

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


class BCTModule(nn.Module):
    """Permutation-invariant Transformer encoder over (i) frequent past items and (ii) current context O.

    Combines:
      - Permutation-invariant Transformer encoder with masked mean pooling + residual skip
      - Tied item embeddings for catalog/candidate logits
      - Learned personal-frequency copy/repeat residual over items in user history H (strictly using H only)
    """

    def __init__(
        self,
        n_items: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_items = n_items
        self.pad_id = n_items
        self.d_model = d_model

        self.item_emb = nn.Embedding(n_items + 1, d_model, padding_idx=self.pad_id)
        # Segment/type embedding: 0 = PAD, 1 = history item H, 2 = observed basket item O
        self.type_emb = nn.Embedding(3, d_model, padding_idx=0)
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
        self.output_bias = nn.Parameter(torch.zeros(n_items))
        # Learned repeat-history residual weights (log1p frequency + binary in-history indicator)
        self.hist_logfreq_weight = nn.Parameter(torch.tensor(1.0))
        self.hist_present_weight = nn.Parameter(torch.tensor(0.5))

        nn.init.normal_(self.item_emb.weight, mean=0.0, std=0.05)
        with torch.no_grad():
            self.item_emb.weight[self.pad_id].zero_()

    def encode_context(
        self,
        token_ids: torch.Tensor,      # (B, L)
        type_ids: torch.Tensor,       # (B, L)
        freq_buckets: torch.Tensor,   # (B, L)
    ) -> torch.Tensor:
        """Encode permutation-invariant (H, O) context via Transformer + masked mean pooling."""
        x = self.item_emb(token_ids) + self.type_emb(type_ids) + self.freq_emb(freq_buckets)
        pad_mask = token_ids == self.pad_id
        # Guard against completely empty contexts
        all_pad = pad_mask.all(dim=1)
        if all_pad.any():
            pad_mask = pad_mask.clone()
            pad_mask[all_pad, 0] = False

        h = self.encoder(x, src_key_padding_mask=pad_mask)
        valid = (~pad_mask).unsqueeze(-1).float()
        # Separate attention/mean weight for current basket O vs history H
        obs_boost = (type_ids == 2).unsqueeze(-1).float() * 1.5 + (type_ids == 1).unsqueeze(-1).float()
        weights = valid * torch.clamp(obs_boost, min=1e-4)
        pooled = (h * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        return self.out_norm(pooled)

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
            pres = (cand_hist_counts > 0).float()
            logits = logits + self.hist_logfreq_weight * logf + self.hist_present_weight * pres
        return logits

    def score_all_catalog(
        self,
        ctx: torch.Tensor,
        hist_freqs: Sequence[Mapping[int, int]] | None = None,
    ) -> torch.Tensor:
        """Score all catalog items (B, V) using tied embeddings + personal-frequency residual."""
        w = self.item_emb.weight[: self.n_items]
        logits = F.linear(ctx, w, self.output_bias)
        if hist_freqs is not None:
            w_logf = float(self.hist_logfreq_weight.item())
            w_pres = float(self.hist_present_weight.item())
            bonus = torch.zeros_like(logits)
            for i, hf in enumerate(hist_freqs):
                if not hf:
                    continue
                idxs = list(hf.keys())
                vals = [w_logf * float(np.log1p(c)) + w_pres for c in hf.values()]
                bonus[i, idxs] = torch.tensor(vals, dtype=logits.dtype, device=logits.device)
            logits = logits + bonus
        return logits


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
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.1
    max_hist: int = 48
    max_obs: int = 32
    batch_size: int = 256
    lr: float = 2e-3
    weight_decay: float = 1e-4
    epochs: int = 4
    n_negatives: int = 128
    n_hard_hist_negatives: int = 32
    max_train_samples_per_epoch: int = 40_000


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
        ).to(self.device)
        self.seed = 13
        self.user_hist_freq: Mapping[str, Mapping[int, int]] = {}

    def fit(
        self,
        train_data: list[tuple[dict[int, int], list[int]]],
        val_data=None,
        seed: int = 13,
    ) -> None:
        """Train BCT with multi-positive BCE over targets + hard in-history & popularity negatives."""
        self.seed = seed
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)

        opt = torch.optim.AdamW(
            self.model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay
        )

        # Popularity-weighted negative sampling distribution (alpha = 0.75)
        item_freq = np.ones(self.n_items, dtype=np.float64)
        for _, basket in train_data:
            for it in basket:
                item_freq[it] += 1.0
        neg_probs = np.power(item_freq, 0.75)
        neg_probs /= neg_probs.sum()
        neg_cdf = np.cumsum(neg_probs)
        neg_cdf[-1] = 1.0

        # Initialize output_bias with log item popularity for instant calibration of global prior
        with torch.no_grad():
            log_prior = np.log(item_freq / item_freq.sum()).astype(np.float32)
            self.model.output_bias.copy_(torch.from_numpy(log_prior).to(self.device))

        n_total = len(train_data)
        self.model.train()
        max_pos = 16
        c_total = max_pos + self.cfg.n_hard_hist_negatives + self.cfg.n_negatives

        for epoch in range(1, self.cfg.epochs + 1):
            t0 = time.perf_counter()
            if n_total > self.cfg.max_train_samples_per_epoch:
                indices = rng.choice(n_total, size=self.cfg.max_train_samples_per_epoch, replace=False)
            else:
                indices = rng.permutation(n_total)

            total_loss = 0.0
            n_batches = 0
            for start in range(0, len(indices), self.cfg.batch_size):
                batch_idx = indices[start : start + self.cfg.batch_size]
                bsz = len(batch_idx)
                h_list: list[dict[int, int]] = []
                o_list: list[list[int]] = []

                cand_mat = np.zeros((bsz, c_total), dtype=np.int64)
                label_mat = np.zeros((bsz, c_total), dtype=np.float32)
                mask_mat = np.zeros((bsz, c_total), dtype=np.float32)

                # Shared random negatives per batch
                rand_negs = np.searchsorted(neg_cdf, rng.random(self.cfg.n_negatives)).astype(np.int64)

                for i, idx in enumerate(batch_idx):
                    hf, basket = train_data[int(idx)]
                    blen = len(basket)
                    m = max(1, int(rng.integers(1, blen)))
                    perm = rng.permutation(blen)
                    obs = [basket[p] for p in perm[m:]]
                    tgts = [basket[p] for p in perm[:m]]
                    basket_set = set(basket)

                    h_list.append(hf)
                    o_list.append(obs)

                    # Positives (up to max_pos targets from this basket)
                    t_use = tgts[:max_pos]
                    n_p = len(t_use)
                    cand_mat[i, :n_p] = t_use
                    label_mat[i, :n_p] = 1.0
                    mask_mat[i, :n_p] = 1.0

                    # Hard negatives from user's own history H \ B (crucial so BCT learns context beyond repeat!)
                    h_negs = [it for it in hf.keys() if it not in basket_set]
                    if h_negs:
                        n_hn = min(len(h_negs), self.cfg.n_hard_hist_negatives)
                        chosen_hn = rng.choice(h_negs, size=n_hn, replace=False) if len(h_negs) > n_hn else h_negs
                        s0 = max_pos
                        cand_mat[i, s0 : s0 + n_hn] = chosen_hn
                        mask_mat[i, s0 : s0 + n_hn] = 1.0

                    # Global popularity negatives (mask out accidental basket collisions)
                    s1 = max_pos + self.cfg.n_hard_hist_negatives
                    cand_mat[i, s1:] = rand_negs
                    for j, neg_it in enumerate(rand_negs.tolist()):
                        if neg_it not in basket_set:
                            mask_mat[i, s1 + j] = 1.0

                tok_t, typ_t, frq_t = build_bct_tensors(
                    h_list, o_list, pad_id=self.model.pad_id,
                    max_hist=self.cfg.max_hist, max_obs=self.cfg.max_obs,
                )
                cand_h = _gather_hist_counts(h_list, cand_mat).to(self.device)
                cand_t = torch.from_numpy(cand_mat).to(self.device)
                lbl_t = torch.from_numpy(label_mat).to(self.device)
                msk_t = torch.from_numpy(mask_mat).to(self.device)

                ctx = self.model.encode_context(
                    tok_t.to(self.device), typ_t.to(self.device), frq_t.to(self.device)
                )
                logits = self.model.score_items(ctx, cand_t, cand_hist_counts=cand_h)

                # Multi-label BCE with positive upweighting to balance pos/neg ratio
                pos_w = torch.tensor(6.0, device=self.device)
                bce = F.binary_cross_entropy_with_logits(logits, lbl_t, pos_weight=pos_w, reduction="none")
                loss = (bce * msk_t).sum() / msk_t.sum().clamp(min=1.0)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()

                total_loss += float(loss.item())
                n_batches += 1

            dt = time.perf_counter() - t0
            print(
                f"  [BCT seed={seed}] epoch {epoch}/{self.cfg.epochs} | "
                f"loss={total_loss / max(1, n_batches):.4f} | "
                f"w_logf={self.model.hist_logfreq_weight.item():.2f} | {dt:.1f}s",
                flush=True,
            )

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
            cand_h = _gather_hist_counts(sub_h, cand_arr).to(self.device)
            cand_t = torch.from_numpy(cand_arr).to(self.device)
            ctx = self.model.encode_context(
                tok_t.to(self.device), typ_t.to(self.device), frq_t.to(self.device)
            )
            logits = self.model.score_items(ctx, cand_t, cand_hist_counts=cand_h)
            out[start:end] = logits.cpu().numpy()
        return out

    @torch.no_grad()
    def topk_catalog_batch(
        self,
        hist_freqs: Sequence[Mapping[int, int]],
        obs_lists: Sequence[Sequence[int]],
        top_n: int = 250,
        batch_size: int = 256,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return top_n catalog items and their BCT logits per order (used by candidate pool builder)."""
        self.model.eval()
        n_orders = len(obs_lists)
        top_items = np.empty((n_orders, top_n), dtype=np.int32)
        top_scores = np.empty((n_orders, top_n), dtype=np.float32)
        for start in range(0, n_orders, batch_size):
            end = min(n_orders, start + batch_size)
            sub_h = hist_freqs[start:end]
            tok_t, typ_t, frq_t = build_bct_tensors(
                sub_h,
                obs_lists[start:end],
                pad_id=self.model.pad_id,
                max_hist=self.cfg.max_hist,
                max_obs=self.cfg.max_obs,
            )
            ctx = self.model.encode_context(
                tok_t.to(self.device), typ_t.to(self.device), frq_t.to(self.device)
            )
            full_logits = self.model.score_all_catalog(ctx, hist_freqs=sub_h)
            vals, idxs = torch.topk(full_logits, k=min(top_n, self.n_items), dim=1)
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
        rec = cls(n_items=int(ckpt["n_items"]), config=BCTConfig(**ckpt["cfg"]), device=device)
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
