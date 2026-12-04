"""DMSG-H: continuous joint slate diffusion conditioned on prior baskets and O."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import math
import operator
from pathlib import Path
import time
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from slate_basket.models.base import BasketInstance, SlateRecommender, SlateRecord
from slate_basket.models.l1_independent.bct import BasketContextEncoder, _freq_to_bucket

History = Mapping[int, int]
Items = Sequence[int]
Context = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
HistoryTensors = tuple[torch.Tensor, torch.Tensor]
TuningData = tuple[Sequence[History], Sequence[Items], Sequence[set[int]]]


@dataclass
class _DiffusionConfig:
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


@dataclass
class DMSGConfig(_DiffusionConfig):
    n_slots: int = 20
    t_steps: int = 50
    n_infer_steps: int = 10
    n_catalog_negatives: int = 1024  # 0 = exact full-catalog projection softmax
    projection_temperature: float = 0.1
    projection_weight: float = 1.0


class _DiffusionContext(BasketContextEncoder):
    """Shared BCT context and tied item scoring for the two diffusion models."""

    def __init__(self, n_items: int, cfg: _DiffusionConfig) -> None:
        super().__init__(n_items, cfg.d_model, cfg.n_heads, cfg.n_layers, cfg.dropout)
        self.output_bias = nn.Parameter(torch.zeros(n_items))
        self.hist_logfreq_weight = nn.Parameter(torch.tensor(1.0))
        self.hist_present_weight = nn.Parameter(torch.tensor(0.5))

    def history_bonus(self, counts: torch.Tensor) -> torch.Tensor:
        return self.hist_logfreq_weight * counts.log1p() + self.hist_present_weight * (counts > 0)

    def add_catalog_history(
        self, logits: torch.Tensor, history: HistoryTensors,
    ) -> torch.Tensor:
        ids, counts = history  # PAD has count 0 and contributes nothing.
        return logits.scatter_add_(1, ids.clamp(max=self.n_items - 1), self.history_bonus(counts))


def _pad_rows(rows: Sequence[Items], pad: int, min_width: int = 0) -> np.ndarray:
    width = max(min_width, max(map(len, rows), default=0))
    out = np.full((len(rows), width), pad, dtype=np.int64)
    for i, row in enumerate(rows):
        out[i, :len(row)] = row
    return out


def _block(n_columns: int, pad_ids: torch.Tensor, *other_ids: torch.Tensor) -> torch.Tensor:
    """Scatter into a scratch PAD column; truncated context tokens still get blocked."""
    mask = pad_ids.new_zeros((pad_ids.size(0), n_columns + 1), dtype=torch.bool)
    mask.scatter_(1, pad_ids, True)
    for ids in other_ids:
        mask.scatter_(1, ids, True)
    return mask[:, :n_columns]


class _DiffusionRecommender(SlateRecommender):
    """Shared fit, Recall@10 tuning, checkpointing and constrained pool packing."""

    level = "L4"

    def __init__(self, n_items: int, cfg: _DiffusionConfig, device: str | None) -> None:
        if n_items < 1:
            raise ValueError("n_items must be positive")
        if min(cfg.batch_size, cfg.epochs, cfg.patience) < 1:
            raise ValueError("batch_size, epochs and patience must be positive")
        if min(cfg.max_hist, cfg.max_obs, cfg.max_hist_res) < 0:
            raise ValueError("context and history limits must be nonnegative")
        self.n_items = self.pad_id = n_items
        self.cfg = cfg
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.model = self._make_model().to(self.device)
        self.seed = 13
        self.user_hist_freq: Mapping[str, History] = {}

    def _amp(self) -> torch.amp.autocast:
        return torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self._use_bf16)

    def _items(self, items: Items) -> list[int]:
        ids = list(dict.fromkeys(map(operator.index, items)))
        if any(not 0 <= item < self.n_items for item in ids):
            raise ValueError("basket and pool items must be in the item catalog")
        return ids

    def _prepare_history(self, history: History, n_observed: int) -> np.ndarray:
        ordered = sorted(
            ((i, c) for i, c in history.items() if 0 <= i < self.n_items and c > 0),
            key=lambda pair: (-pair[1], pair[0]),
        )
        limit = max(self.cfg.max_hist + n_observed, self.cfg.max_hist_res)
        return np.asarray(ordered[:limit], dtype=np.int32).reshape(-1, 2)

    def _context(self, history: Sequence[np.ndarray], observed: Sequence[Items]) -> Context:
        tokens, types, buckets = [], [], []
        for h, o in zip(history, observed):
            excluded = set(o)
            # Need at most max_hist + len(O) rows to select max_hist non-observed items.
            top = [(i, c) for i, c in h[:self.cfg.max_hist + len(o)].tolist() if i not in excluded]
            top = top[:self.cfg.max_hist]
            obs = list(o[:self.cfg.max_obs])
            tokens.append([i for i, _ in top] + obs)
            types.append([1] * len(top) + [2] * len(obs))
            buckets.append([_freq_to_bucket(c) for _, c in top] + [0] * len(obs))
        return self._tensor_rows(tokens, self.pad_id, 1), self._tensor_rows(types, 0, 1), self._tensor_rows(buckets, 0, 1)

    def _tensor_rows(self, rows: Sequence[Items], pad: int, min_width: int = 0) -> torch.Tensor:
        return torch.from_numpy(_pad_rows(rows, pad, min_width)).to(self.device, non_blocking=True)

    def _history_tensors(self, history: Sequence[np.ndarray]) -> HistoryTensors:
        width = min(self.cfg.max_hist_res, max(map(len, history)))
        ids = np.full((len(history), width), self.pad_id, dtype=np.int64)
        counts = np.zeros((len(history), width), dtype=np.float32)
        for i, h in enumerate(history):
            h = h[:width]
            ids[i, :len(h)] = h[:, 0]
            counts[i, :len(h)] = h[:, 1]
        return (torch.from_numpy(ids).to(self.device, non_blocking=True),
                torch.from_numpy(counts).to(self.device, non_blocking=True))

    def _generator(self, seed: int) -> torch.Generator | None:
        return None  # Only DMSG samples initial noise.

    @torch.inference_mode()
    def _tuning_recall(self, history: Sequence[np.ndarray], observed: Sequence[Items], targets: Sequence[set[int]]) -> float:
        self.model.eval()
        generator = self._generator(self.seed)
        # Bound the temporary full-catalog DMSG slot matrix, even for large catalogs.
        batch = min(self.cfg.batch_size, max(1, 8_000_000 // (self.n_items * self._catalog_score_rows)))
        total = 0.0
        for start in range(0, len(targets), batch):
            sub = slice(start, start + batch)
            h, o = history[sub], observed[sub]
            block = _block(self.n_items, self._tensor_rows(o, self.pad_id))
            k = min(10, self._horizon, self.n_items)
            ids = self._decode(self._context(h, o), self._history_tensors(h), k, block, generator=generator)
            # If fewer than ten items are legal, the remaining positions are PAD, not hits.
            total += sum(len(t.intersection(s)) / len(t) for t, s in zip(targets[sub], ids.cpu().tolist()))
        return total / len(targets)

    def fit(
        self, train_data: Sequence[tuple[History, Items]], val_data: TuningData | None = None,
        seed: int = 13, *, val_role: str | None = None,
    ) -> None:
        """Fit on caller-supplied chronological train-only (prior H, basket) examples.

        Validation triples have no user/split metadata: callers must prefilter
        them to tuning users and explicitly declare ``val_role='tuning'``.
        They are read only for Recall@10 checkpoint selection, never for gradients.
        """
        val = None
        if val_data is not None:
            if val_role != "tuning":
                raise ValueError("early stopping requires val_role == 'tuning'")
            histories, observed, targets = val_data
            if not len(observed) or not len(histories) == len(observed) == len(targets):
                raise ValueError("tuning inputs must be aligned and nonempty")
            o = [self._items(row) for row in observed]
            t = [set(self._items(row)) for row in targets]
            if any(not target or not target.isdisjoint(obs) for obs, target in zip(o, t)):
                raise ValueError("tuning targets must be nonempty and disjoint from observed items")
            val = [self._prepare_history(h, len(obs)) for h, obs in zip(histories, o)], o, t

        histories, baskets = [], []
        for h, basket in train_data:
            items = self._items(basket)
            if items:
                histories.append(self._prepare_history(h, len(items)))
                baskets.append(np.asarray(items, dtype=np.int64))
        if not baskets:
            raise ValueError("at least one nonempty training basket is required")

        self.seed = seed
        torch.manual_seed(seed)
        self.model = self._make_model().to(self.device)
        rng = np.random.default_rng(seed)
        n, batch = len(baskets), self.cfg.batch_size
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay,
                                fused=True if self.device.type == "cuda" else None)
        lr_schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=math.ceil(n / batch) * self.cfg.epochs, eta_min=0.05 * self.cfg.lr,
        )
        best, stale, best_state = -math.inf, 0, None
        for epoch in range(self.cfg.epochs):
            order = rng.permutation(n)
            self.model.train()
            total = torch.zeros((), device=self.device)
            for start in range(0, n, batch):
                h, o, t = [], [], []
                for i in order[start:start + batch]:
                    basket = rng.permutation(baskets[i]).tolist()
                    cut = int(rng.integers(1, len(basket))) if len(basket) > 1 else 1
                    h.append(histories[i])
                    t.append(basket[:cut])
                    o.append(basket[cut:])
                opt.zero_grad(set_to_none=True)
                loss = self._training_loss(h, o, t, rng)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                lr_schedule.step()
                total += loss.detach() * len(o)

            msg = f"  [{self.name} seed={seed}] epoch {epoch + 1}/{self.cfg.epochs} | loss={total.item() / n:.4f}"
            if val is not None:
                recall = self._tuning_recall(*val)
                msg += f" | val_tuning_Recall@10={recall:.4f}"
                if recall > best:
                    best, stale = recall, 0
                    best_state = {k: v.detach().to("cpu", copy=True) for k, v in self.model.state_dict().items()}
                else:
                    stale += 1
            print(msg, flush=True)
            if stale >= self.cfg.patience:
                break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()

    @torch.inference_mode()
    def generate_slates_batch(
        self, hist_freqs: Sequence[History], obs_lists: Sequence[Items], candidate_pools: Sequence[Items],
        k: int = 10, batch_size: int = 512, *, seed: int | None = None,
    ) -> list[list[int]]:
        """Return one ordered slate per row; the seed fixes the ordered DMSG noise stream."""
        if not len(hist_freqs) == len(obs_lists) == len(candidate_pools) or batch_size < 1:
            raise ValueError("inputs must have equal lengths and batch_size must be positive")
        if not 0 <= k <= self._horizon:
            raise ValueError(f"k must be in [0, {self._horizon}]")
        if k == 0:
            return [[] for _ in obs_lists]
        self.model.eval()
        generator = self._generator(self.seed if seed is None else seed)
        slates: list[list[int]] = []
        for start in range(0, len(obs_lists), batch_size):
            sub = slice(start, start + batch_size)
            observed = [self._items(o) for o in obs_lists[sub]]
            h = [self._prepare_history(hist, len(o)) for hist, o in zip(hist_freqs[sub], observed)]
            pools, counts = [], []
            for obs, pool, hist in zip(observed, candidate_pools[sub], h):
                seen = set(obs)
                legal = [item for item in self._items(pool) if item not in seen]
                if len(legal) < k:
                    raise ValueError("candidate pool has fewer than k distinct unobserved items")
                pools.append(legal)
                prior = dict(hist[:self.cfg.max_hist_res].tolist())
                counts.append([prior.get(item, 0) for item in legal])
            ids = self._tensor_rows(pools, self.pad_id)
            freq = torch.from_numpy(_pad_rows(counts, 0)).to(device=self.device, dtype=torch.float32, non_blocking=True)
            bias = self.model.output_bias[ids.clamp(max=self.n_items - 1)] + self.model.history_bonus(freq)
            slate = self._decode(self._context(h, observed), None, k, ids == self.pad_id, ids, bias, generator)
            slates.extend(slate.cpu().tolist())
        return slates

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"method": self.name, "n_items": self.n_items, "cfg": asdict(self.cfg),
                    "seed": self.seed, "state_dict": self.model.state_dict()}, path)

    @classmethod
    def load(cls, path: Path, device: str | None = None):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["method"] != cls.name:
            raise ValueError(f"checkpoint is for {state['method']}, not {cls.name}")
        rec = cls(state["n_items"], cls._config_type(**state["cfg"]), device)
        rec.seed = state["seed"]
        rec.model.load_state_dict(state["state_dict"])
        rec.model.eval()
        return rec

    def recommend_slate(self, instance: BasketInstance, k: int = 10) -> SlateRecord:
        start = time.perf_counter()
        if instance.user_id in self.user_hist_freq:
            history = self.user_hist_freq[instance.user_id]
        else:
            history = Counter(instance.history_items)
        slate, = self.generate_slates_batch([history], [instance.observed_items], [instance.candidate_pool], k)
        return SlateRecord(
            dataset=instance.dataset, method=self.name, level=self.level, checkpoint=f"{self.name}_seed{self.seed}",
            seed=self.seed, user_id=instance.user_id, order_id=instance.order_id, mask_id=instance.mask_id,
            pool_id=instance.pool_id, k=k, slate=slate, latency_ms=(time.perf_counter() - start) * 1000,
            forward_passes=self._forward_passes(k),
        )


class DMSGModule(_DiffusionContext):
    """Two-layer joint x₀ predictor plus a tied, normalized catalog projection."""

    def __init__(self, n_items: int, cfg: DMSGConfig) -> None:
        if cfg.n_slots < 1 or not 1 <= cfg.n_infer_steps <= cfg.t_steps:
            raise ValueError("n_slots must be positive and n_infer_steps must be in [1, t_steps]")
        if cfg.n_catalog_negatives < 0 or not cfg.projection_temperature > 0 or not cfg.projection_weight >= 0:
            raise ValueError("invalid catalog projection configuration")
        super().__init__(n_items, cfg)
        self.cfg = cfg
        self.noise_scale = cfg.d_model ** -0.5
        # x₀ has unit norm; use isotropic noise with unit expected squared norm too.
        t = torch.arange(cfg.t_steps + 1, dtype=torch.float64) / cfg.t_steps
        alpha = torch.cos((t + 0.008) / 1.008 * (math.pi / 2)).square()
        alpha = (alpha / alpha[0]).clamp_min(1e-5).float()
        self.register_buffer("sqrt_alpha", alpha.sqrt())
        self.register_buffer("sqrt_noise", (1 - alpha).sqrt())
        steps = torch.linspace(cfg.t_steps, 0, cfg.n_infer_steps + 1).round().long()
        x_coeff = self.sqrt_noise[steps[1:]] / self.sqrt_noise[steps[:-1]]
        clean_coeff = self.sqrt_alpha[steps[1:]] - x_coeff * self.sqrt_alpha[steps[:-1]]
        self.register_buffer("ddim_steps", steps[:-1], persistent=False)
        self.register_buffer("ddim_clean_coeff", clean_coeff[:, None, None], persistent=False)
        self.register_buffer("ddim_x_coeff", x_coeff[:, None, None], persistent=False)

        self.slot_emb = nn.Parameter(torch.empty(cfg.n_slots, cfg.d_model))
        nn.init.normal_(self.slot_emb, std=0.02)
        self.time_emb = nn.Embedding(cfg.t_steps + 1, cfg.d_model)
        self.condition = nn.Sequential(nn.Linear(cfg.d_model, cfg.d_model), nn.SiLU())
        self.in_proj = nn.Linear(cfg.d_model, cfg.d_model)
        layer = nn.TransformerEncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_model * 2, cfg.dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.denoiser = nn.TransformerEncoder(layer, 2, norm=nn.LayerNorm(cfg.d_model), enable_nested_tensor=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model)

    def forward(self, x_t: torch.Tensor, step: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        z = self.in_proj(x_t / self.noise_scale)
        cond = self.condition(ctx + self.time_emb(step))
        z = z + self.slot_emb.to(z.dtype) + cond[:, None, :]
        return self.out_proj(self.denoiser(z)).float() * self.noise_scale

    def sample(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        # eta=0, in x₀-prediction form; the final update at t=0 returns x₀ itself.
        for t, a, b in zip(self.ddim_steps, self.ddim_clean_coeff, self.ddim_x_coeff):
            clean = self(x, t.expand(x.shape[0]), ctx)
            x = a * clean + b * x
        return x

    def projection_loss(
        self, clean: torch.Tensor, target: torch.Tensor, obs: torch.Tensor,
        history: HistoryTensors, valid: torch.Tensor,
    ) -> torch.Tensor:
        """Cross-entropy on the true item vs shared uniform catalog negatives."""
        n_neg = self.cfg.n_catalog_negatives
        if 0 < n_neg < self.n_items:
            bank = torch.randperm(self.n_items, device=clean.device)[:n_neg].sort().values

            def columns(ids: torch.Tensor) -> torch.Tensor:
                col = torch.searchsorted(bank, ids.contiguous())
                return torch.where(bank[col.clamp(max=n_neg - 1)] == ids, col, n_neg)
        else:
            bank = torch.arange(self.n_items, device=clean.device)

            def columns(ids: torch.Tensor) -> torch.Tensor:
                return ids

        x = F.normalize(clean, dim=-1) / self.cfg.projection_temperature
        neg = F.linear(x, F.normalize(self.item_emb(bank), dim=-1), self.output_bias[bank]).float()
        ids, counts = history
        bonus = neg.new_zeros((x.size(0), bank.numel() + 1))
        bonus.scatter_add_(1, columns(ids), self.history_bonus(counts))
        neg = neg + bonus[:, None, :-1]
        neg.masked_fill_(_block(bank.numel(), columns(obs))[:, None, :], -torch.inf)
        # Include the true item exactly once, even when it is in the shared bank.
        # Catch misses in a scratch column rather than masking a random negative.
        neg = F.pad(neg, (0, 1), value=-torch.inf).scatter_(2, columns(target).unsqueeze(-1), -torch.inf)
        count = torch.where(target[:, :, None] == ids[:, None, :], counts[:, None, :], 0.0).sum(-1)
        pos = (x * F.normalize(self.item_emb(target), dim=-1)).sum(-1)
        pos = pos + self.output_bias[target] + self.history_bonus(count)
        logits = torch.cat((pos.unsqueeze(-1), neg[..., :-1]), dim=-1)
        return ((logits.logsumexp(dim=-1) - pos) * valid).sum() / valid.sum()


class DMSGRecommender(_DiffusionRecommender):
    name = "DMSG-H"
    _config_type = DMSGConfig

    def __init__(self, n_items: int, config: DMSGConfig | None = None, device: str | None = None) -> None:
        cfg = config or DMSGConfig()
        self._horizon = cfg.n_slots
        self._catalog_score_rows = min(10, cfg.n_slots)
        super().__init__(n_items, cfg, device)

    def _make_model(self) -> DMSGModule:
        return DMSGModule(self.n_items, self.cfg)

    def _generator(self, seed: int) -> torch.Generator:
        return torch.Generator(device="cpu").manual_seed(seed)

    def _training_loss(
        self, history: Sequence[np.ndarray], observed: Sequence[Items], targets: Sequence[Items],
        _rng: np.random.Generator,
    ) -> torch.Tensor:
        slots = np.arange(self.cfg.n_slots)
        # Fill inactive slots by cycling through the clean items; only real
        # targets up to the slot budget contribute loss. The split shuffled T.
        ids = np.stack([np.asarray(t)[slots % len(t)] for t in targets])
        mask = slots[None, :] < np.asarray(list(map(len, targets)))[:, None]
        slot_ids = torch.from_numpy(ids).to(self.device, non_blocking=True)
        valid = torch.from_numpy(mask).to(self.device, non_blocking=True)
        base = self._context(history, observed)
        h = self._history_tensors(history)
        obs = self._tensor_rows(observed, self.pad_id)
        with self._amp():
            ctx = self.model.encode_context(*base)
            x0 = F.normalize(self.model.item_emb(slot_ids).detach(), dim=-1)
            t = torch.randint(1, self.cfg.t_steps + 1, (len(targets),), device=self.device)
            eps = torch.randn_like(x0) * self.model.noise_scale
            x_t = self.model.sqrt_alpha[t, None, None] * x0 + self.model.sqrt_noise[t, None, None] * eps
            clean = self.model(x_t, t, ctx)
            loss = ((clean - x0).square().sum(-1) * valid).sum() / valid.sum()
            if self.cfg.projection_weight:
                loss = loss + self.cfg.projection_weight * self.model.projection_loss(clean, slot_ids, obs, h, valid)
        return loss

    def _decode(
        self, base: Context, history: HistoryTensors | None, k: int, blocked: torch.Tensor,
        pool: torch.Tensor | None = None, bias: torch.Tensor | None = None, generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        b = blocked.shape[0]
        # Always denoise the same M slots. Denoising only K would change self-attention
        # and break prefixes. Align CPU RNG draws so internal batch boundaries do not
        # change the Gaussian stream (including for tiny test dimensions).
        width = self.cfg.n_slots * self.cfg.d_model
        noise = torch.randn((b, (width + 15) // 16 * 16), generator=generator, device="cpu")[:, :width]
        noise = noise.reshape(b, self.cfg.n_slots, self.cfg.d_model).to(self.device, non_blocking=True)
        vectors = F.normalize(self.model.item_emb.weight, dim=-1)
        if self._use_bf16:
            vectors = vectors.to(torch.bfloat16)
        with self._amp():
            ctx = self.model.encode_context(*base)
            clean = self.model.sample(noise * self.model.noise_scale, ctx)
            # Fix the projection shape too: GEMM kernel selection must not depend on K.
            x = F.normalize(clean[:, :k] if pool is None else clean, dim=-1) / self.cfg.projection_temperature
            if pool is None:
                logits = F.linear(x, vectors[:self.n_items], self.model.output_bias).float()
                bias = self.model.add_catalog_history(logits.new_zeros((b, self.n_items)), history)
            else:
                logits = torch.bmm(x, vectors[pool].transpose(1, 2))[:, :k].float()
        logits += bias[:, None, :]
        selected = []
        for slot in logits.unbind(dim=1):
            col = slot.masked_fill(blocked, -torch.inf).argmax(dim=1, keepdim=True)
            item = col if pool is None else pool.gather(1, col)
            selected.append(item.masked_fill(blocked.gather(1, col), self.pad_id))
            blocked.scatter_(1, col, True)
        return torch.cat(selected, dim=1)

    def _forward_passes(self, k: int) -> int:
        return 1 + self.cfg.n_infer_steps if k else 0
