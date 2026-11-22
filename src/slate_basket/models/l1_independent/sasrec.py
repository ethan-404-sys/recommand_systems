"""L1 SASRec (Kang & McAuley 2018): causal sequential Transformer with O appended as latest session."""

from __future__ import annotations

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
        d_model: int = 128,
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


def _pack_left_padded(seqs: Sequence[Sequence[int]], pad_id: int, max_len: int) -> torch.Tensor:
    bsz = len(seqs)
    L = min(max_len, max(1, max((len(s) for s in seqs), default=1)))
    out = torch.full((bsz, L), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        trunc = s[-L:]
        if trunc:
            out[i, L - len(trunc) :] = torch.tensor(trunc, dtype=torch.long)
    return out


@dataclass
class SASRecConfig:
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.2
    max_len: int = 80
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 5
    n_negatives: int = 256
    max_train_samples_per_epoch: int = 80_000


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

    def fit(
        self,
        train_sequences: list[tuple[list[int], list[int]]],
        val_data=None,
        seed: int = 13,
    ) -> None:
        """Train SASRec on (prior_seq_tail, current_basket) pairs from train orders only."""
        self.seed = seed
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)

        opt = torch.optim.AdamW(
            self.model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay
        )

        item_freq = np.ones(self.n_items, dtype=np.float64)
        for _, basket in train_sequences:
            for it in basket:
                item_freq[it] += 1.0
        neg_probs = np.power(item_freq, 0.75)
        neg_probs /= neg_probs.sum()
        neg_cdf = np.cumsum(neg_probs)
        neg_cdf[-1] = 1.0

        n_total = len(train_sequences)
        self.model.train()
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
                seq_batch: list[list[int]] = []
                pos_list: list[int] = []
                for idx in batch_idx:
                    hist_tail, basket = train_sequences[int(idx)]
                    blen = len(basket)
                    m = int(rng.integers(1, blen))
                    perm = rng.permutation(blen)
                    obs = [basket[p] for p in perm[m:]]
                    tgts = [basket[p] for p in perm[:m]]
                    pos_item = int(tgts[int(rng.integers(0, len(tgts)))])
                    seq_batch.append(hist_tail + obs)
                    pos_list.append(pos_item)

                seq_t = _pack_left_padded(seq_batch, self.model.pad_id, self.cfg.max_len).to(self.device)
                u_rand = rng.random(self.cfg.n_negatives)
                neg_ids = np.searchsorted(neg_cdf, u_rand).astype(np.int64)
                cand_mat = np.empty((bsz, 1 + self.cfg.n_negatives), dtype=np.int64)
                cand_mat[:, 0] = np.asarray(pos_list, dtype=np.int64)
                cand_mat[:, 1:] = neg_ids[None, :]
                cand_t = torch.from_numpy(cand_mat).to(self.device)

                ctx = self.model.encode_last(seq_t)
                logits = self.model.score_items(ctx, cand_t)
                collision = cand_t[:, 1:] == cand_t[:, :1]
                logits[:, 1:] = logits[:, 1:].masked_fill(collision, -1e9)

                labels = torch.zeros(bsz, dtype=torch.long, device=self.device)
                loss = F.cross_entropy(logits, labels)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()

                total_loss += float(loss.item())
                n_batches += 1

            dt = time.perf_counter() - t0
            print(
                f"  [SASRec seed={seed}] epoch {epoch}/{self.cfg.epochs} | "
                f"loss={total_loss / max(1, n_batches):.4f} | {dt:.1f}s",
                flush=True,
            )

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
        for start in range(0, n_orders, batch_size):
            end = min(n_orders, start + batch_size)
            seq_t = _pack_left_padded(seq_lists[start:end], self.model.pad_id, self.cfg.max_len).to(self.device)
            cand_t = torch.tensor(candidate_pools[start:end], dtype=torch.long, device=self.device)
            ctx = self.model.encode_last(seq_t)
            out[start:end] = self.model.score_items(ctx, cand_t).cpu().numpy()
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
        rec = cls(n_items=int(ckpt["n_items"]), config=SASRecConfig(**ckpt["cfg"]), device=device)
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
