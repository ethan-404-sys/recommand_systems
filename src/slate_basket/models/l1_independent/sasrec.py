"""L1 SASRec (Kang & McAuley 2018): causal sequential Transformer with O appended as latest session."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from slate_basket.models.base import BasketInstance, SlateRecommender, SlateRecord


class SASRecModule(nn.Module):
    def __init__(
        self,
        n_items: int,
        max_len: int = 80,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.n_items = n_items
        self.pad_id = n_items
        self.max_len = max_len
        self.d_model = d_model

        self.item_emb = nn.Embedding(n_items + 1, d_model, padding_idx=self.pad_id)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.emb_drop = nn.Dropout(dropout)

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

        nn.init.normal_(self.item_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[self.pad_id].zero_()

    def encode_last(self, seq_ids: torch.Tensor) -> torch.Tensor:
        """Left-padded sequence (B, L) -> causal Transformer -> final position state (B, d)."""
        bsz, L = seq_ids.shape
        pos = torch.arange(L, device=seq_ids.device).unsqueeze(0).expand(bsz, L)
        x = self.emb_drop(self.item_emb(seq_ids) + self.pos_emb(pos))

        causal_mask = torch.triu(
            torch.ones((L, L), dtype=torch.bool, device=seq_ids.device), diagonal=1
        )
        pad_mask = seq_ids == self.pad_id
        # Avoid all-masked rows causing NaN in attention
        all_pad = pad_mask.all(dim=1)
        if all_pad.any():
            pad_mask = pad_mask.clone()
            pad_mask[all_pad, -1] = False

        h = self.encoder(x, mask=causal_mask, src_key_padding_mask=pad_mask)
        return self.out_norm(h[:, -1, :])

    def score_items(self, ctx: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        cand_emb = self.item_emb(item_ids)
        cand_bias = self.output_bias[item_ids]
        return torch.einsum("bd,bcd->bc", ctx, cand_emb) + cand_bias

    def score_all_catalog(self, ctx: torch.Tensor) -> torch.Tensor:
        w = self.item_emb.weight[: self.n_items]
        return F.linear(ctx, w, self.output_bias)


def _pack_left_padded(seqs: Sequence[Sequence[int]], pad_id: int, max_len: int) -> torch.Tensor:
    bsz = len(seqs)
    L = min(max_len, max(1, max((len(s) for s in seqs), default=1)))
    out = np.full((bsz, L), pad_id, dtype=np.int64)
    for i, s in enumerate(seqs):
        trunc = s[-L:]
        if len(trunc) > 0:
            out[i, L - len(trunc) :] = trunc
    return torch.from_numpy(out)


@dataclass
class SASRecConfig:
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.2
    max_len: int = 80
    batch_size: int = 512
    lr: float = 1.5e-3
    weight_decay: float = 1e-4
    epochs: int = 12
    patience: int = 3
    n_negatives: int = 256
    max_train_samples_per_epoch: int = 0   # 0 = full training baskets
    use_full_softmax: bool = True


class SASRecRecommender(SlateRecommender):
    name = "SASRec"
    level = "L1"
    prefix_consistent = True

    def __init__(
        self,
        n_items: int,
        config: SASRecConfig | None = None,
        device: str | None = None,
    ) -> None:
        self.n_items = n_items
        self.cfg = config or SASRecConfig()
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
        self.model = SASRecModule(
            n_items=n_items,
            max_len=self.cfg.max_len,
            d_model=self.cfg.d_model,
            n_heads=self.cfg.n_heads,
            n_layers=self.cfg.n_layers,
            dropout=self.cfg.dropout,
        ).to(self.device)
        self.seed = 13

    def _use_amp(self) -> bool:
        return self.device.type == "cuda" and torch.cuda.is_bf16_supported()

    @torch.no_grad()
    def _evaluate_val_recall(
        self,
        val_data: tuple[list[list[int]], list[list[int]], list[set[int]]],
        k: int = 10,
        batch_size: int = 512,
    ) -> float:
        """Compute full-catalog Recall@K (excluding O) on held-out val_role == 'tuning' split."""
        val_seqs, val_obs, val_tgts = val_data
        if not val_seqs:
            return 0.0
        self.model.eval()
        use_amp = self._use_amp()
        recalls: list[float] = []
        n_orders = len(val_seqs)
        for start in range(0, n_orders, batch_size):
            end = min(n_orders, start + batch_size)
            seq_t = _pack_left_padded(val_seqs[start:end], self.model.pad_id, self.cfg.max_len).to(
                self.device, non_blocking=True
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                ctx = self.model.encode_last(seq_t)
                logits = self.model.score_all_catalog(ctx).float()
            for i, obs in enumerate(val_obs[start:end]):
                if obs:
                    valid_o = [int(x) for x in obs if 0 <= int(x) < self.n_items]
                    if valid_o:
                        logits[i, valid_o] = -1e9
            _, top_idx = torch.topk(logits, k=min(k, self.n_items), dim=1)
            top_np = top_idx.cpu().numpy()
            for i, tgt_set in enumerate(val_tgts[start:end]):
                if not tgt_set:
                    continue
                hits = sum(1 for it in top_np[i].tolist() if it in tgt_set)
                recalls.append(hits / len(tgt_set))
        self.model.train()
        return float(np.mean(recalls)) if recalls else 0.0

    def fit(
        self,
        train_sequences: list[tuple[list[int], list[int]]],
        val_data: tuple[list[list[int]], list[list[int]], list[set[int]]] | None = None,
        seed: int = 13,
    ) -> None:
        """Train SASRec on (prior_seq_tail, current_basket) pairs from train orders only."""
        self.seed = seed
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        rng = np.random.default_rng(seed)

        opt = torch.optim.AdamW(
            self.model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay
        )

        n_total = len(train_sequences)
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

        neg_cdf: np.ndarray | None = None
        if not use_full_sm:
            item_freq = np.ones(self.n_items, dtype=np.float64)
            for _, basket in train_sequences:
                for it in basket:
                    item_freq[it] += 1.0
            neg_probs = np.power(item_freq, 0.75)
            neg_probs /= neg_probs.sum()
            neg_cdf = np.cumsum(neg_probs)
            neg_cdf[-1] = 1.0

        best_val = -1.0
        best_state: dict | None = None
        no_improve = 0

        print(
            f"  [SASRec seed={seed}] device={self.device} amp_bf16={use_amp} full_softmax={use_full_sm} "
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
                seq_batch: list[list[int]] = []
                obs_rows: list[list[int]] = []
                tgt_rows: list[list[int]] = []
                max_obs_l = 1
                max_tgt_l = 1

                for idx in batch_idx:
                    hist_tail, basket = train_sequences[int(idx)]
                    blen = len(basket)
                    m = int(rng.integers(1, blen))
                    perm = rng.permutation(blen)
                    obs = [basket[p] for p in perm[m:]]
                    tgts = [basket[p] for p in perm[:m]][:32]
                    seq_batch.append(hist_tail + obs)
                    obs_rows.append(obs)
                    tgt_rows.append(tgts)
                    if len(obs) > max_obs_l:
                        max_obs_l = len(obs)
                    if len(tgts) > max_tgt_l:
                        max_tgt_l = len(tgts)

                seq_t = _pack_left_padded(seq_batch, pad_id, self.cfg.max_len).to(self.device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    ctx = self.model.encode_last(seq_t)
                    if use_full_sm:
                        obs_mat = np.full((bsz, max_obs_l), pad_id, dtype=np.int64)
                        tgt_mat = np.full((bsz, max_tgt_l), pad_id, dtype=np.int64)
                        tgt_msk = np.zeros((bsz, max_tgt_l), dtype=np.float32)
                        for i in range(bsz):
                            lo = len(obs_rows[i])
                            if lo > 0:
                                obs_mat[i, :lo] = obs_rows[i]
                            lg = len(tgt_rows[i])
                            if lg > 0:
                                tgt_mat[i, :lg] = tgt_rows[i]
                                tgt_msk[i, :lg] = 1.0
                        obs_t = torch.from_numpy(obs_mat).to(self.device, non_blocking=True)
                        tgt_t = torch.from_numpy(tgt_mat).to(self.device, non_blocking=True)
                        tgt_m = torch.from_numpy(tgt_msk).to(self.device, non_blocking=True)

                        logits = self.model.score_all_catalog(ctx)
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
                        pos_list = [r[0] for r in tgt_rows]
                        u_rand = rng.random(self.cfg.n_negatives)
                        neg_ids = np.searchsorted(neg_cdf, u_rand).astype(np.int64)
                        cand_mat = np.empty((bsz, 1 + self.cfg.n_negatives), dtype=np.int64)
                        cand_mat[:, 0] = np.asarray(pos_list, dtype=np.int64)
                        cand_mat[:, 1:] = neg_ids[None, :]
                        cand_t = torch.from_numpy(cand_mat).to(self.device)
                        logits = self.model.score_items(ctx, cand_t).float()
                        collision = cand_t[:, 1:] == cand_t[:, :1]
                        logits[:, 1:] = logits[:, 1:].masked_fill(collision, -1e9)
                        labels = torch.zeros(bsz, dtype=torch.long, device=self.device)
                        loss = F.cross_entropy(logits, labels)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                scheduler.step()

                total_loss += float(loss.item())
                n_batches += 1

            dt = time.perf_counter() - t0
            msg = (
                f"  [SASRec seed={seed}] epoch {epoch}/{self.cfg.epochs} | "
                f"loss={total_loss / max(1, n_batches):.4f} | "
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
                    print(f"  [SASRec seed={seed}] Early stopping at epoch {epoch} (best val Recall@10={best_val:.4f}).", flush=True)
                    break
            else:
                print(msg, flush=True)

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()

    @torch.no_grad()
    def score_batch_candidates(
        self,
        seq_lists: Sequence[Sequence[int]],
        candidate_pools: Sequence[Sequence[int]],
        batch_size: int = 512,
    ) -> np.ndarray:
        self.model.eval()
        n_orders = len(seq_lists)
        pool_len = len(candidate_pools[0])
        out = np.empty((n_orders, pool_len), dtype=np.float32)
        use_amp = self._use_amp()
        for start in range(0, n_orders, batch_size):
            end = min(n_orders, start + batch_size)
            seq_t = _pack_left_padded(seq_lists[start:end], self.model.pad_id, self.cfg.max_len).to(
                self.device, non_blocking=True
            )
            cand_t = torch.tensor(candidate_pools[start:end], dtype=torch.long, device=self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                ctx = self.model.encode_last(seq_t)
                scores = self.model.score_items(ctx, cand_t)
            out[start:end] = scores.float().cpu().numpy()
        return out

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
    def load(cls, path: Path, device: str | None = None) -> "SASRecRecommender":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        valid_fields = set(SASRecConfig.__dataclass_fields__.keys())
        cfg_dict = {k: v for k, v in ckpt["cfg"].items() if k in valid_fields}
        rec = cls(n_items=int(ckpt["n_items"]), config=SASRecConfig(**cfg_dict), device=device)
        rec.seed = int(ckpt["seed"])
        rec.model.load_state_dict(ckpt["state_dict"])
        rec.model.eval()
        return rec

    def recommend_slate(self, instance: BasketInstance, k: int = 10) -> SlateRecord:
        t0 = time.perf_counter()
        seq = instance.history_items + instance.observed_items
        scores = self.score_batch_candidates([seq], [instance.candidate_pool])[0]
        order = np.argsort(-scores, kind="mergesort")
        slate = [int(instance.candidate_pool[idx]) for idx in order[:k]]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return SlateRecord(
            dataset=instance.dataset,
            method=self.name,
            level=self.level,
            checkpoint=f"sasrec_seed{self.seed}",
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
