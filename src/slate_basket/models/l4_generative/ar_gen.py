"""L4 AR-Gen and AR-Static: shared conditional set predictor (Appendix B)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
import time
from typing import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
import torch
from torch import nn
from torch.nn import functional as F

from slate_basket.models.base import BasketInstance, SlateRecommender, SlateRecord
from slate_basket.models.l1_independent.bct import (
    BasketContextEncoder,
    _freq_to_bucket,
    _gather_hist_counts,
)

History = Mapping[int, int]
PreparedHistory = NDArray[np.int32]  # (item ID, prior count) rows in frequency-descending order
Items = Sequence[int]
TuningData = tuple[Sequence[History], Sequence[Items], Sequence[set[int]]]
Context = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass
class ARGenConfig:
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    dropout: float = 0.1
    max_hist: int = 48
    max_obs: int = 32
    batch_size: int = 512
    lr: float = 1.5e-3
    weight_decay: float = 1e-4
    epochs: int = 12
    patience: int = 3
    max_train_samples_per_epoch: int = 0
    max_hist_res: int = 256
    hist_res_dropout: float = 0.35
    hist_weight_decay: float = 1e-2


class ARGenModule(BasketContextEncoder):
    """BCT backbone and repeat-history residual, with a generated segment and tied EOS output."""

    def __init__(self, n_items: int, cfg: ARGenConfig) -> None:
        super().__init__(n_items, cfg.d_model, cfg.n_heads, cfg.n_layers, cfg.dropout, autoregressive=True)
        self.eos_id = n_items
        self.output_bias = nn.Parameter(torch.zeros(n_items + 1))
        if not 0.0 <= cfg.hist_res_dropout <= 1.0:
            raise ValueError("hist_res_dropout must be in [0, 1]")
        self.hist_res_dropout = cfg.hist_res_dropout
        self.hist_logfreq_weight = nn.Parameter(torch.tensor(1.0))
        self.hist_present_weight = nn.Parameter(torch.tensor(0.5))

    def encode_prefix(self, base: Context, prefix: torch.Tensor) -> torch.Tensor:
        token, segment, freq = base
        return self.encode_context(
            torch.cat((token, prefix), dim=1),
            torch.cat((segment, (prefix != self.pad_id).long() * 3), dim=1),
            torch.cat((freq, torch.zeros_like(prefix)), dim=1),
        )

    def history_residual(self, ids: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        """BCT's log-frequency and presence bonus; EOS and PAD never receive it."""
        valid = (ids >= 0) & (ids < self.n_items) & (counts > 0)
        bonus = self.hist_logfreq_weight * counts.masked_fill(~valid, 0.0).log1p()
        bonus = bonus + self.hist_present_weight * valid
        if self.training and self.hist_res_dropout:
            # Match BCT: drop (or rescale) the entire residual for an order.
            keep = F.dropout(bonus.new_ones((bonus.shape[0], 1)), self.hist_res_dropout, training=True)
            bonus = bonus * keep
        return bonus

    def score_catalog(
        self, ctx: torch.Tensor, hist_ids: torch.Tensor | None = None, hist_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits = F.linear(ctx, self.item_emb.weight[: self.eos_id + 1], self.output_bias)
        if hist_ids is not None and hist_counts is not None:
            bonus = self.history_residual(hist_ids, hist_counts)
            # Invalid entries contribute zero and do not even index the EOS column.
            logits.scatter_add_(1, hist_ids.clamp(0, self.n_items - 1), bonus.to(logits.dtype))
        return logits


def _pad_rows(rows: Sequence[Items], pad_id: int) -> torch.Tensor:
    out = np.full((len(rows), max(map(len, rows), default=0)), pad_id, dtype=np.int64)
    for i, row in enumerate(rows):
        out[i, :len(row)] = row
    return torch.from_numpy(out)


class ARGenRecommender(SlateRecommender):
    """Conditional autoregressive set model; input histories must precede each basket."""

    name = "AR-Gen"
    level = "L4"

    def __init__(self, n_items: int, config: ARGenConfig | None = None, device: str | None = None) -> None:
        if n_items < 1:
            raise ValueError("n_items must be positive")
        self.n_items = n_items
        self.cfg = config or ARGenConfig()
        if self.cfg.max_hist_res < 0 or not self.cfg.hist_weight_decay >= 0.0:
            raise ValueError("max_hist_res and hist_weight_decay must be nonnegative")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.model = ARGenModule(n_items, self.cfg).to(self.device)
        self.eos_id = self.model.eos_id
        self.pad_id = self.model.pad_id
        self.seed = 13
        self.user_hist_freq: Mapping[str, History] = {}

    def _amp(self) -> torch.amp.autocast:
        return torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self._use_bf16)

    def _prepare_history(self, history: History, limit: int) -> PreparedHistory:
        ordered = sorted(
            ((item, count) for item, count in history.items() if 0 <= item < self.n_items and count > 0),
            key=lambda pair: (-pair[1], pair[0]),
        )
        # Compact storage: chronological snapshots are numerous and cannot share a user's final H.
        return np.asarray(ordered[:limit], dtype=np.int32).reshape(-1, 2)

    def _context(self, histories: Sequence[History | PreparedHistory], observed: Sequence[Items]) -> Context:
        tokens: list[list[int]] = []
        segments: list[list[int]] = []
        freqs: list[list[int]] = []
        for history, obs in zip(histories, observed):
            obs_set = set(obs)
            limit = self.cfg.max_hist + len(obs_set)
            ordered = self._prepare_history(history, limit) if isinstance(history, Mapping) else history[:limit]
            top = [(item, count) for item, count in ordered.tolist() if item not in obs_set][:self.cfg.max_hist]
            current = list(obs[:self.cfg.max_obs])
            tokens.append(([item for item, _ in top] + current) or [self.pad_id])
            segments.append(([1] * len(top) + [2] * len(current)) or [0])
            freqs.append(([_freq_to_bucket(count) for _, count in top] + [0] * len(current)) or [0])
        return (
            _pad_rows(tokens, self.pad_id).to(self.device, non_blocking=True),
            _pad_rows(segments, 0).to(self.device, non_blocking=True),
            _pad_rows(freqs, 0).to(self.device, non_blocking=True),
        )

    def _residual_tensors(self, histories: Sequence[PreparedHistory]) -> tuple[torch.Tensor, torch.Tensor]:
        limit = min(self.cfg.max_hist_res, max(map(len, histories), default=0))
        ids = np.full((len(histories), limit), self.pad_id, dtype=np.int64)
        counts = np.zeros((len(histories), limit), dtype=np.float32)
        for i, history in enumerate(histories):
            row = history[:limit]
            ids[i, :len(row)] = row[:, 0]
            counts[i, :len(row)] = row[:, 1]
        return (
            torch.from_numpy(ids).to(self.device, non_blocking=True),
            torch.from_numpy(counts).to(self.device, non_blocking=True),
        )

    def _prefix_loss(
        self,
        histories: Sequence[History | PreparedHistory],
        observed: Sequence[Items],
        prefixes: Sequence[Items],
        positives: Sequence[Items],
    ) -> torch.Tensor:
        prefix = _pad_rows(prefixes, self.pad_id).to(self.device, non_blocking=True)
        obs = _pad_rows(observed, self.pad_id).to(self.device, non_blocking=True)
        targets = _pad_rows(positives, self.pad_id).to(self.device, non_blocking=True)
        prepared = [
            self._prepare_history(h, max(self.cfg.max_hist_res, self.cfg.max_hist + len(o)))
            if isinstance(h, Mapping) else h
            for h, o in zip(histories, observed)
        ]
        hist_ids, hist_counts = self._residual_tensors(prepared)
        with self._amp():
            ctx = self.model.encode_prefix(self._context(prepared, observed), prefix)
            logits = self.model.score_catalog(ctx, hist_ids, hist_counts).float()

        # Use an extra scratch column for PAD so it cannot mask EOS.
        blocked = torch.zeros((len(observed), self.pad_id + 1), dtype=torch.bool, device=self.device)
        blocked.scatter_(1, obs, True).scatter_(1, prefix, True)
        logits.masked_fill_(blocked[:, :self.pad_id], -torch.inf)
        valid = targets != self.pad_id
        pos_logits = logits.gather(1, targets.clamp(max=self.eos_id)).masked_fill(~valid, 0.0)
        # Cross-entropy against a uniform distribution over the remaining targets.
        return (logits.logsumexp(dim=1) - pos_logits.sum(dim=1) / valid.sum(dim=1)).mean()

    @torch.no_grad()
    def _tuning_loss(
        self, val_data: tuple[Sequence[PreparedHistory], Sequence[Items], Sequence[set[int]]],
    ) -> float:
        self.model.eval()
        histories, observed, targets = val_data
        # Reuse the same held-out prefix draws across epochs for comparable losses.
        rng = np.random.default_rng(self.seed)
        total = 0.0
        for start in range(0, len(observed), self.cfg.batch_size):
            stop = min(start + self.cfg.batch_size, len(observed))
            prefixes: list[list[int]] = []
            positives: list[list[int]] = []
            for target in targets[start:stop]:
                order = rng.permutation(sorted(target)).tolist()
                step = int(rng.integers(len(order) + 1))
                prefixes.append(order[:step])
                positives.append(order[step:] or [self.eos_id])
            loss = self._prefix_loss(histories[start:stop], observed[start:stop], prefixes, positives)
            total += loss.item() * (stop - start)
        return total / len(observed)

    def fit(
        self,
        train_data: Sequence[tuple[History, Items]],
        val_data: TuningData | None = None,
        seed: int = 13,
        *,
        val_role: str = "tuning",
    ) -> None:
        """Fit on chronological train-only examples and optionally prefiltered tuning users.

        Like BCT, the tuple interface assumes the caller supplies role-filtered
        rows, since it carries no user IDs. Explicit non-tuning roles are rejected.
        """
        if not len(train_data) or min(self.cfg.batch_size, self.cfg.epochs, self.cfg.patience) < 1:
            raise ValueError("training data, batch size, epochs and patience must be nonempty/positive")
        prepared_val = None
        if val_data is not None:
            if val_role != "tuning":
                raise ValueError("early stopping requires val_role == 'tuning'")
            h, o, t = val_data
            if not len(o) or len(h) != len(o) or len(t) != len(o):
                raise ValueError("tuning data must contain aligned nonempty batches")
            for obs, target in zip(o, t):
                if not target.isdisjoint(obs):
                    raise ValueError("observed and target items must be disjoint")
                if any(not 0 <= item < self.n_items for item in (*obs, *target)):
                    raise ValueError("tuning items must be in the item catalog")
            prepared_val = (
                [self._prepare_history(row, max(self.cfg.max_hist_res, self.cfg.max_hist + len(obs)))
                 for row, obs in zip(h, o)], o, t,
            )

        self.seed = seed
        torch.manual_seed(seed)
        self.model = ARGenModule(self.n_items, self.cfg).to(self.device)
        rng = np.random.default_rng(seed)
        baskets = [np.asarray(list(dict.fromkeys(basket)), dtype=np.int64) for _, basket in train_data]
        if any(len(b) and (b.min() < 0 or b.max() >= self.n_items) for b in baskets):
            raise ValueError("training baskets must contain only catalog items")
        # Even if all observed items overlap H, enough cached rows remain for the encoder's top H.
        histories = [
            self._prepare_history(history, max(self.cfg.max_hist_res, self.cfg.max_hist + len(basket)))
            for (history, _), basket in zip(train_data, baskets)
        ]
        n = len(baskets)
        cap = self.cfg.max_train_samples_per_epoch
        n_epoch = min(n, cap) if cap > 0 else n
        batch_size = self.cfg.batch_size
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        steps = ((n_epoch + batch_size - 1) // batch_size) * self.cfg.epochs
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.05 * self.cfg.lr)
        best_loss, stale = float("inf"), 0
        best_state: dict[str, torch.Tensor] | None = None
        for epoch in range(1, self.cfg.epochs + 1):
            self.model.train()
            indices = rng.permutation(n) if n_epoch == n else rng.choice(n, size=n_epoch, replace=False)
            total = torch.zeros((), device=self.device)
            for start in range(0, n_epoch, batch_size):
                h_batch: list[PreparedHistory] = []
                observed: list[list[int]] = []
                prefixes: list[list[int]] = []
                positives: list[list[int]] = []
                for idx in indices[start:start + batch_size]:
                    basket = rng.permutation(baskets[idx]).tolist()
                    m = int(rng.integers(1, len(basket))) if len(basket) >= 2 else len(basket)
                    # Uniform over all prefixes, including s=0 and terminal s=m.
                    step = int(rng.integers(m + 1))
                    h_batch.append(histories[idx])
                    observed.append(basket[m:])
                    prefixes.append(basket[:step])
                    positives.append(basket[step:m] or [self.eos_id])
                opt.zero_grad(set_to_none=True)
                loss = self._prefix_loss(h_batch, observed, prefixes, positives)
                if self.cfg.hist_weight_decay:
                    loss = loss + self.cfg.hist_weight_decay * (
                        self.model.hist_logfreq_weight.square() + self.model.hist_present_weight.square()
                    )
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                schedule.step()
                total += loss.detach() * len(h_batch)

            msg = f"  [AR-Gen seed={seed}] epoch {epoch}/{self.cfg.epochs} | loss={total.item() / n_epoch:.4f}"
            if prepared_val is not None:
                val_loss = self._tuning_loss(prepared_val)
                msg += f" | val_tuning_NLL={val_loss:.4f}"
                if val_loss < best_loss - 1e-4:
                    best_loss, stale = val_loss, 0
                    best_state = {key: value.detach().to("cpu", copy=True) for key, value in self.model.state_dict().items()}
                else:
                    stale += 1
            print(msg, flush=True)
            if stale >= self.cfg.patience:
                break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()

    @staticmethod
    def _check_inputs(
        histories: Sequence[History], observed: Sequence[Items], pools: Sequence[Items], batch_size: int,
    ) -> None:
        if len(histories) != len(observed) or len(pools) != len(observed) or batch_size < 1:
            raise ValueError("inputs must have equal lengths and batch_size must be positive")

    def _pool_ids(self, observed: Sequence[Items], pools: Sequence[Items], min_items: int = 0) -> torch.Tensor:
        # Keep column alignment for AR-Static; PAD masks duplicates, O, and ragged tails.
        rows: list[list[int]] = []
        for obs, pool in zip(observed, pools):
            seen = set(obs)
            if any(not 0 <= item < self.n_items for item in seen):
                raise ValueError("observed items must be in the item catalog")
            row = []
            for item in pool:
                if not 0 <= item < self.n_items:
                    raise ValueError("candidate pools must contain only catalog items")
                row.append(self.pad_id if item in seen else int(item))
                seen.add(item)
            if sum(item != self.pad_id for item in row) < min_items:
                raise ValueError("candidate pool has fewer than k distinct unobserved items")
            rows.append(row)
        return _pad_rows(rows, self.pad_id)

    def _pool_parameters(
        self, ids: torch.Tensor, histories: Sequence[History],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        counts = _gather_hist_counts(histories, ids.numpy()).to(self.device, non_blocking=True)
        ids = ids.to(self.device, non_blocking=True)
        # This order-specific bias is fixed across the entire beam or sample trajectory.
        bias = self.model.output_bias[ids.clamp(max=self.eos_id)] + self.model.history_residual(ids, counts)
        return ids, self.model.item_emb(ids), bias

    def _pool_logits(
        self,
        base: Context,
        prefix: torch.Tensor,
        embeddings: torch.Tensor,
        bias: torch.Tensor,
    ) -> torch.Tensor:
        orders, paths, steps = prefix.shape
        token, segment, freq = base
        expanded = (
            token.repeat_interleave(paths, dim=0),
            segment.repeat_interleave(paths, dim=0),
            freq.repeat_interleave(paths, dim=0),
        ) if paths != 1 else base
        with self._amp():
            ctx = self.model.encode_prefix(expanded, prefix.reshape(orders * paths, steps)).reshape(orders, paths, -1)
            # Reuse each order's pool embeddings across all of its beams/draws.
            return torch.bmm(ctx, embeddings.transpose(1, 2)).float() + bias[:, None, :]

    @torch.no_grad()
    def score_static_batch(
        self,
        hist_freqs: Sequence[History],
        obs_lists: Sequence[Items],
        candidate_pools: Sequence[Items],
        batch_size: int = 512,
    ) -> np.ndarray:
        """One-pass raw item logits, in pool order; masked/ragged entries are -inf."""
        self._check_inputs(hist_freqs, obs_lists, candidate_pools, batch_size)
        self.model.eval()
        n = len(obs_lists)
        out = np.full((n, max(map(len, candidate_pools), default=0)), -np.inf, dtype=np.float32)
        for start in range(0, n, batch_size):
            sub = slice(start, start + batch_size)
            ids, embeddings, bias = self._pool_parameters(
                self._pool_ids(obs_lists[sub], candidate_pools[sub]), hist_freqs[sub],
            )
            base = self._context(hist_freqs[sub], obs_lists[sub])
            b, width = ids.shape
            prefix = ids.new_empty((b, 1, 0))
            logits = self._pool_logits(base, prefix, embeddings, bias)[:, 0]
            out[start:start + b, :width] = logits.masked_fill(ids == self.pad_id, -torch.inf).cpu().numpy()
        return out

    @torch.no_grad()
    def generate_slates_batch(
        self,
        hist_freqs: Sequence[History],
        obs_lists: Sequence[Items],
        candidate_pools: Sequence[Items],
        k: int = 10,
        beam_width: int = 1,
        batch_size: int = 256,
    ) -> tuple[list[list[int]], list[float]]:
        """Decode exactly k items; return best slates and constrained sequence log-probabilities."""
        self._check_inputs(hist_freqs, obs_lists, candidate_pools, batch_size)
        if k < 0 or beam_width not in (1, 2, 4):
            raise ValueError("k must be nonnegative and beam_width must be 1, 2 or 4")
        self.model.eval()
        slates: list[list[int]] = []
        scores: list[float] = []
        for start in range(0, len(obs_lists), batch_size):
            sub = slice(start, start + batch_size)
            ids = self._pool_ids(obs_lists[sub], candidate_pools[sub], min_items=k)
            b, width = ids.shape
            if not k:
                slates.extend([] for _ in range(b))
                scores.extend([0.0] * b)
                continue
            base = self._context(hist_freqs[sub], obs_lists[sub])
            ids, embeddings, bias = self._pool_parameters(ids, hist_freqs[sub])  # EOS is absent entirely.
            prefix = ids.new_empty((b, 1, 0))
            blocked = (ids == self.pad_id).unsqueeze(1)
            score = bias.new_zeros((b, 1))
            order = torch.arange(b, device=self.device)[:, None]
            for _ in range(k):
                logits = self._pool_logits(base, prefix, embeddings, bias).masked_fill_(blocked, -torch.inf)
                expansions = (score.unsqueeze(-1) + logits.log_softmax(dim=-1)).flatten(1)
                score, chosen = expansions.topk(min(beam_width, expansions.shape[1]), dim=1)
                parent, col = chosen // width, chosen % width
                prefix = torch.cat((prefix[order, parent], ids[order, col].unsqueeze(-1)), dim=-1)
                blocked = blocked[order, parent].scatter_(2, col.unsqueeze(-1), True)
            slates.extend(prefix[:, 0].cpu().tolist())
            scores.extend(score[:, 0].cpu().tolist())
        return slates, scores

    @torch.no_grad()
    def sample_missing_sets_batch(
        self,
        hist_freqs: Sequence[History],
        obs_lists: Sequence[Items],
        candidate_pools: Sequence[Items],
        n_samples: int = 256,
        max_steps: int = 16,
        seed: int = 42,
        batch_size: int = 128,
    ) -> list[list[list[int]]]:
        """Sample in-pool sets with EOS, keeping at most batch_size trajectories per forward."""
        self._check_inputs(hist_freqs, obs_lists, candidate_pools, batch_size)
        if n_samples < 0 or max_steps < 0:
            raise ValueError("n_samples and max_steps must be nonnegative")
        self.model.eval()
        if not n_samples or not max_steps:
            return [[[] for _ in range(n_samples)] for _ in obs_lists]
        gen = torch.Generator(device=self.device if self.device.type == "cuda" else "cpu").manual_seed(seed)
        # Tile across both orders and independent draws; reuse order/pool tensors.
        draws = min(n_samples, 16, batch_size)
        orders = max(1, batch_size // draws)
        result: list[list[list[int]]] = []
        for start in range(0, len(obs_lists), orders):
            sub = slice(start, start + orders)
            pool = self._pool_ids(obs_lists[sub], candidate_pools[sub])
            base = self._context(hist_freqs[sub], obs_lists[sub])
            b, eos_col = pool.shape
            ids = torch.cat((pool, pool.new_full((b, 1), self.eos_id)), dim=1)
            ids, embeddings, bias = self._pool_parameters(ids, hist_freqs[sub])
            order = torch.arange(b, device=self.device)[:, None]
            collected: list[list[list[int]]] = [[] for _ in range(b)]
            for offset in range(0, n_samples, draws):
                count = min(draws, n_samples - offset)
                blocked = (ids == self.pad_id).unsqueeze(1).expand(-1, count, -1).clone()
                prefix = ids.new_empty((b, count, 0))
                active = torch.ones((b, count), dtype=torch.bool, device=self.device)
                for _ in range(min(max_steps, eos_col + 1)):
                    logits = self._pool_logits(base, prefix, embeddings, bias)
                    logits.masked_fill_(blocked, -torch.inf)
                    logits[..., :eos_col].masked_fill_(~active.unsqueeze(-1), -torch.inf)
                    probs = logits.flatten(0, 1).softmax(dim=-1).to(gen.device)
                    col = torch.multinomial(probs, 1, generator=gen).reshape(b, count).to(self.device)
                    active &= col != eos_col
                    item = ids[order, col].masked_fill(~active, self.pad_id)
                    prefix = torch.cat((prefix, item.unsqueeze(-1)), dim=-1)
                    # Even after a trajectory stops it must have a valid (EOS-only) distribution.
                    blocked.scatter_(2, col.unsqueeze(-1), True)
                    blocked[..., eos_col] = False
                    if not active.any():
                        break
                for row, group in zip(collected, prefix.cpu().tolist()):
                    row.extend([item for item in sample if item != self.pad_id] for sample in group)
            result.extend(collected)
        return result

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"n_items": self.n_items, "cfg": asdict(self.cfg), "seed": self.seed,
                    "state_dict": self.model.state_dict()}, path)

    @classmethod
    def load(cls, path: Path, device: str | None = None) -> ARGenRecommender:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        valid = {field.name for field in fields(ARGenConfig)}
        config = ARGenConfig(**{key: value for key, value in checkpoint["cfg"].items() if key in valid})
        rec = cls(int(checkpoint["n_items"]), config, device)
        rec.seed = int(checkpoint["seed"])
        rec.model.load_state_dict(checkpoint["state_dict"])
        rec.model.eval()
        return rec

    def recommend_slate(self, instance: BasketInstance, k: int = 10) -> SlateRecord:
        start = time.perf_counter()
        slates, _ = self.generate_slates_batch(
            [self.user_hist_freq.get(instance.user_id, {})], [instance.observed_items], [instance.candidate_pool], k=k,
        )
        return SlateRecord(
            dataset=instance.dataset, method=self.name, level=self.level, checkpoint=f"ar_gen_seed{self.seed}",
            seed=self.seed, user_id=instance.user_id, order_id=instance.order_id, mask_id=instance.mask_id,
            pool_id=instance.pool_id, k=k, slate=slates[0], latency_ms=(time.perf_counter() - start) * 1000,
            forward_passes=k,
        )
