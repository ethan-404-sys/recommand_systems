"""DDBC-H: absorbing-state basket diffusion with parallel item commits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from slate_basket.models.l4_generative.dmsg_h import (
    Context,
    HistoryTensors,
    Items,
    _block,
    _DiffusionConfig,
    _DiffusionContext,
    _DiffusionRecommender,
)


@dataclass
class DDBCHConfig(_DiffusionConfig):
    n_steps: int = 10
    max_slate_size: int = 20
    condition_mask_ratio: bool = True


class DDBCHModule(_DiffusionContext):
    """BCT conditioned on H (type 1), O (type 2), and revealed T (type 3)."""

    def __init__(self, n_items: int, cfg: DDBCHConfig) -> None:
        super().__init__(n_items, cfg)
        self.type_emb = nn.Embedding(4, cfg.d_model, padding_idx=0)
        self.mask_condition = None
        if cfg.condition_mask_ratio:
            self.mask_condition = nn.Sequential(nn.Linear(1, cfg.d_model), nn.SiLU(), nn.Linear(cfg.d_model, cfg.d_model))

    def forward(self, base: Context, revealed: torch.Tensor, mask_ratio: torch.Tensor) -> torch.Tensor:
        tokens, types, buckets = base
        ctx = self.encode_context(
            torch.cat((tokens, revealed), dim=1),
            torch.cat((types, 3 * (revealed != self.pad_id).long()), dim=1),
            torch.cat((buckets, torch.zeros_like(revealed)), dim=1),
        )
        if self.mask_condition is not None:
            ctx = ctx + self.mask_condition(mask_ratio[:, None])
        return ctx

    def catalog_logits(self, ctx: torch.Tensor, history: HistoryTensors) -> torch.Tensor:
        logits = F.linear(ctx, self.item_emb.weight[:self.n_items], self.output_bias).float()
        return self.add_catalog_history(logits, history)


def _corrupt(targets: Items, rng: np.random.Generator) -> tuple[list[int], list[int]]:
    """Uniform absorbing corruption, leaving at least one positive unrevealed."""
    r = int(rng.random() * (len(targets) - 1))
    order = rng.permutation(targets).tolist()
    return order[:r], order[r:]


class DDBCHRecommender(_DiffusionRecommender):
    name = "DDBC-H"
    _config_type = DDBCHConfig
    _catalog_score_rows = 1

    def __init__(self, n_items: int, config: DDBCHConfig | None = None, device: str | None = None) -> None:
        cfg = config or DDBCHConfig()
        if min(cfg.n_steps, cfg.max_slate_size) < 1:
            raise ValueError("n_steps and max_slate_size must be positive")
        self._horizon = cfg.max_slate_size
        steps = min(cfg.n_steps, self._horizon)
        per_step, extra = divmod(self._horizon, steps)
        self._commit_sizes = tuple(per_step + (s < extra) for s in range(steps))
        super().__init__(n_items, cfg, device)

    def _make_model(self) -> DDBCHModule:
        return DDBCHModule(self.n_items, self.cfg)

    def _training_loss(
        self, history: Sequence[np.ndarray], observed: Sequence[Items], targets: Sequence[Items],
        rng: np.random.Generator,
    ) -> torch.Tensor:
        revealed, masked = zip(*(_corrupt(t, rng) for t in targets))
        ratio = torch.tensor([len(m) / len(t) for m, t in zip(masked, targets)], device=self.device)
        return self._masked_loss(history, observed, revealed, masked, ratio)

    def _masked_loss(
        self, history: Sequence[np.ndarray], observed: Sequence[Items], revealed: Sequence[Items],
        masked: Sequence[Items], ratio: torch.Tensor,
    ) -> torch.Tensor:
        base = self._context(history, observed)
        h = self._history_tensors(history)
        obs = self._tensor_rows(observed, self.pad_id)
        prefix = self._tensor_rows(revealed, self.pad_id)
        targets = self._tensor_rows(masked, self.pad_id)
        with self._amp():
            ctx = self.model(base, prefix, ratio)
            logits = self.model.catalog_logits(ctx, h)
        logits.masked_fill_(_block(self.n_items, obs, prefix), -torch.inf)
        valid = targets != self.pad_id
        pos = logits.gather(1, targets.clamp(max=self.n_items - 1)).masked_fill(~valid, 0.0)
        # Uniform weights over unrevealed positives; exact, unsampled catalog denominator.
        return (logits.logsumexp(1) - pos.sum(1) / valid.sum(1)).mean()

    def _decode(
        self, base: Context, history: HistoryTensors | None, k: int, blocked: torch.Tensor,
        pool: torch.Tensor | None = None, bias: torch.Tensor | None = None, generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        b, width = blocked.shape
        committed = base[0].new_empty((b, 0))
        # Cache the pool embedding lookup and history bias across all denoising steps.
        vectors = None
        if pool is not None:
            table = self.model.item_emb.weight
            if self._use_bf16:
                table = table.to(torch.bfloat16)
            vectors = table[pool].transpose(1, 2)
        with self._amp():  # Keep autocast's parameter cache alive across denoising steps.
            for step_size in self._commit_sizes:
                written = committed.size(1)
                ratio = self.model.output_bias.new_full((b,), 1 - written / self._horizon)
                ctx = self.model(base, committed, ratio)
                if vectors is None:
                    logits = self.model.catalog_logits(ctx, history)
                else:
                    logits = torch.bmm(ctx[:, None, :], vectors).squeeze(1).float() + bias
                logits.masked_fill_(blocked, -torch.inf)
                # Keep topk's width independent of K, including when K ends mid-step.
                # This also keeps tied-score ordering consistent between budgets.
                col = logits.topk(min(step_size, width), dim=1, sorted=True).indices[:, :min(step_size, k - written)]
                items = col if pool is None else pool.gather(1, col)
                committed = torch.cat((committed, items.masked_fill(blocked.gather(1, col), self.pad_id)), dim=1)
                if committed.size(1) == k:
                    break
                blocked.scatter_(1, col, True)
        return committed

    def _forward_passes(self, k: int) -> int:
        passes = 0
        for size in self._commit_sizes:
            if k <= 0:
                break
            k -= size
            passes += 1
        return passes
