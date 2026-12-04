"""Atomic next-item HSTU with fixed-width, causal pointwise aggregation."""

from dataclasses import asdict, dataclass
from itertools import groupby
from math import isfinite, log, sqrt
from operator import index

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from slate_basket.models.base import PredictionRequest
from slate_basket.models.l4_generative.etegrec import _atomic_torch_save
from slate_basket.models.l4_generative.tiger import _next_item_batches, _prepare_sequences


@dataclass(frozen=True)
class HSTUConfig:
    max_len: int = 50
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.1
    position_buckets: int = 32
    time_buckets: int = 32
    epochs: int = 20
    batch_size: int = 256
    lr: float = 1e-3
    num_negatives: int = 128
    negative_sampling: str = "uniform"
    use_full_softmax: bool = False

    def __post_init__(self):
        if (min(self.max_len, self.d_model, self.n_heads, self.n_layers, self.position_buckets,
                self.time_buckets, self.epochs, self.batch_size, self.num_negatives) < 1
                or self.d_model % self.n_heads or not 0 <= self.dropout < 1
                or not 0 < self.lr < float("inf") or self.negative_sampling not in {"uniform", "in_batch"}):
            raise ValueError("Invalid HSTU configuration")


class HSTUBlock(nn.Module):
    def __init__(self, config: HSTUConfig):
        super().__init__()
        self.config = config
        self.d_head = config.d_model // config.n_heads
        self.input_norm = nn.LayerNorm(config.d_model)
        self.uvqk = nn.Linear(config.d_model, 4 * config.d_model)
        self.position_bias = nn.Embedding(config.position_buckets, config.n_heads)
        self.time_bias = nn.Embedding(config.time_buckets, config.n_heads)
        nn.init.zeros_(self.position_bias.weight)
        nn.init.zeros_(self.time_bias.weight)
        self.out_norm = nn.LayerNorm(config.d_model)
        self.out = nn.Linear(config.d_model, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, non_pad, timestamps=None, time_known=None, *, return_attention=False):
        b, length, d = x.shape
        u, v, q, k = (F.silu(self.uvqk(self.input_norm(x)))
                      .view(b, length, 4, self.config.n_heads, self.d_head)
                      .permute(2, 0, 3, 1, 4).unbind(0))
        positions = torch.arange(length, device=x.device)
        lag = positions[:, None] - positions[None, :]
        rab = self.position_bias(lag.clamp(0, self.config.position_buckets - 1)).permute(2, 0, 1)
        logits = q @ k.transpose(-1, -2) / sqrt(self.d_head) + rab
        if timestamps is not None:
            gap = (timestamps[:, :, None] - timestamps[:, None, :]).clamp_min(0)
            bucket = torch.log2(1 + gap).clamp_max(self.config.time_buckets - 1).long()
            relative_time = self.time_bias(bucket).permute(0, 3, 1, 2)
            logits = logits + (relative_time if time_known is None else
                               relative_time * time_known[:, None, None, None])
        allowed = (lag >= 0)[None, None] & non_pad[:, None, None, :]
        # A fixed denominator preserves causality even when future items are appended.
        weights = (F.silu(logits) / self.config.max_len).masked_fill(~allowed, 0)
        gated = self.out_norm((weights @ v).transpose(1, 2).reshape(b, length, d))
        gated = gated * u.transpose(1, 2).reshape(b, length, d)
        output = (x + self.dropout(self.out(gated))).masked_fill(~non_pad.unsqueeze(-1), 0)
        return (output, weights) if return_attention else output


class HSTUModule(nn.Module):
    def __init__(self, n_items: int, config: HSTUConfig):
        super().__init__()
        if n_items < 2:
            raise ValueError("HSTU needs at least two items")
        self.pad_id = self.n_items = n_items
        self.config = config
        self.item_emb = nn.Embedding(n_items + 1, config.d_model, padding_idx=n_items)
        self.pos_emb = nn.Embedding(config.max_len, config.d_model)
        self.blocks = nn.ModuleList(HSTUBlock(config) for _ in range(config.n_layers))
        self.out_norm = nn.LayerNorm(config.d_model)

    def forward(self, item_ids, timestamps=None, time_known=None):
        if item_ids.ndim != 2 or item_ids.shape[1] != self.config.max_len:
            raise ValueError("HSTU expects histories left-padded to max_len")
        if timestamps is not None and timestamps.shape != item_ids.shape:
            raise ValueError("Timestamp tensor must align with the padded history")
        positions = torch.arange(self.config.max_len, device=item_ids.device)
        mask = item_ids.ne(self.pad_id)
        states = self.item_emb(item_ids) + self.pos_emb(positions)
        for block in self.blocks:
            states = block(states, mask, timestamps, time_known)
        return self.out_norm(states)

    def score_all_catalog(self, states):
        return states @ self.item_emb.weight[:self.n_items].T


class HSTUNextItemRecommender:
    model_id = "hstu_atomic_next"

    def __init__(self, n_items: int, config: HSTUConfig | None = None, *, device="cpu"):
        self.n_items = index(n_items)
        self.config = config or HSTUConfig()
        self.device = torch.device(device)
        self.model = HSTUModule(self.n_items, self.config).to(self.device)
        self.time_bias_mode = "pos_only"
        self._is_fitted = False

    @staticmethod
    def _validated_times(history, values):
        times = tuple(map(float, values))
        if (len(times) != len(history) or not all(map(isfinite, times))
                or any(a > b for a, b in zip(times, times[1:]))):
            raise ValueError("HSTU timestamps must be finite, chronological and aligned to history")
        return times

    def _encode_histories(self, histories, times):
        length = self.config.max_len
        ids = []
        stamps = []
        for history, row_times in zip(histories, times, strict=True):
            tail = history[-length:]
            padding = length - len(tail)
            ids.append([self.n_items] * padding + list(tail))
            stamps.append([0.] * length if row_times is None else [0.] * padding + list(row_times[-length:]))
        ids = torch.tensor(ids, dtype=torch.long, device=self.device)
        known = [t is not None for t in times]
        self.time_bias_mode = "pos_only" if not any(known) else "pos_time" if all(known) else "mixed"
        if not any(known):
            return self.model(ids)[:, -1]
        return self.model(ids, torch.tensor(stamps, dtype=torch.float64, device=self.device),
                          torch.tensor(known, device=self.device))[:, -1]

    def _loss(self, states, y):
        c = self.config
        if c.use_full_softmax:
            return F.cross_entropy(self.model.score_all_catalog(states), y)
        embeddings = self.model.item_emb
        positive = (states * embeddings(y)).sum(-1, keepdim=True)
        if c.negative_sampling == "in_batch" and y.unique().numel() > 1:
            # Contrastive sampled softmax over the distinct in-batch labels.
            # Unlike the uniform proposal, this is not a catalog CE estimator.
            proposals = y.unique()
            negative = (states @ embeddings(proposals).T).masked_fill(y[:, None] == proposals, -torch.inf)
        else:
            # Draw uniformly with replacement outside each row's positive.
            # The correction makes the negative partition estimate unbiased.
            proposals = torch.randint(self.n_items - 1, (len(y), c.num_negatives), device=self.device)
            proposals = proposals + (proposals >= y[:, None])
            negative = torch.einsum("bd,bnd->bn", states, embeddings(proposals))
            negative = negative + log((self.n_items - 1) / c.num_negatives)
        logits = torch.cat((positive, negative), dim=1)
        return F.cross_entropy(logits, torch.zeros_like(y))

    def fit_next_item_sequences(self, train_sequences, *, seed=13, train_group_sizes=None, train_timestamps=None):
        c = self.config
        times = {}
        if train_timestamps is not None:
            inferred_groups = dict(train_group_sizes or {})
            for user, history in train_sequences.items():
                row = times[str(user)] = self._validated_times(history, train_timestamps[user])
                sizes = tuple(sum(1 for _ in group) for _, group in groupby(row))
                declared = inferred_groups.get(user)
                if declared is not None and tuple(declared) != sizes:
                    raise ValueError("Declared timestamp groups disagree with training timestamps")
                inferred_groups[user] = sizes
            train_group_sizes = inferred_groups
        seqs = _prepare_sequences(train_sequences, range(self.n_items), train_group_sizes)
        torch.manual_seed(seed)
        self._is_fitted = False
        self.model = HSTUModule(self.n_items, c).to(self.device)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=c.lr)
        rng = np.random.default_rng(seed)
        losses = []
        # Stage C's batch iterator can retain any suffix. To align timestamps
        # without looking up repeated items, batch indices of events instead.
        if times:
            seqs = [(u, tuple(range(len(seq))), ends) for u, seq, ends in seqs]
            items = {str(u): seq for u, seq in train_sequences.items()}
        self.model.train()
        for _ in range(c.epochs):
            total = n = 0
            for users, histories, targets in _next_item_batches(seqs, c.batch_size, c.max_len, rng):
                row_times = [None] * len(users)
                if times:
                    row_times = [[times[u][j] for j in h] for u, h in zip(users, histories, strict=True)]
                    histories = [tuple(items[u][j] for j in h) for u, h in zip(users, histories, strict=True)]
                    targets = [items[u][j] for u, j in zip(users, targets, strict=True)]
                optimizer.zero_grad(set_to_none=True)
                loss = self._loss(self._encode_histories(histories, row_times),
                                  torch.tensor(targets, device=self.device, dtype=torch.long))
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite HSTU next-item loss")
                loss.backward()
                optimizer.step()
                total += loss.item() * len(targets)
                n += len(targets)
            losses.append(total / n)
        self.model.eval()
        self._is_fitted = True
        return losses

    def _require_fit(self):
        if not self._is_fitted:
            raise RuntimeError("Fit HSTU or load a trained checkpoint before inference")

    @torch.inference_mode()
    def score_next_item_requests(self, requests, *, excluded_by_request=None):
        self._require_fit()
        requests = list(requests)
        exclusions = [None] * len(requests) if excluded_by_request is None else list(excluded_by_request)
        if len(exclusions) != len(requests):
            raise ValueError("Exclusion lists must align to requests")
        if not requests:
            return []
        histories, times, pools = [], [], []
        for request in requests:
            if not isinstance(request, PredictionRequest) or request.observed_items or not request.history_items:
                raise ValueError("HSTU inference requires a GT-free next-item request")
            pool = [index(i) for i in request.candidate_pool]
            history = [index(i) for i in request.history_items]
            if len(pool) != len(set(pool)) or any(not 0 <= i < self.n_items for i in (*history, *pool)):
                raise ValueError("Invalid HSTU catalog IDs or duplicate candidates")
            values = request.metadata.get("history_timestamps")  # Never read target/focal times.
            histories.append(history)
            times.append(None if values is None else self._validated_times(history, values))
            pools.append(pool)
        self.model.eval()
        states = self._encode_histories(histories, times)
        results = []
        for state, pool, excluded in zip(states, pools, exclusions, strict=True):
            banned = set() if excluded is None else set(excluded)
            candidates = torch.tensor(pool, device=self.device, dtype=torch.long)
            scores = (self.model.item_emb(candidates) * state).sum(-1).tolist()
            results.append({i: -float("inf") if i in banned else score for i, score in zip(pool, scores, strict=True)})
        return results

    def score_next_item_request(self, request: PredictionRequest, excluded_items=None):
        return self.score_next_item_requests([request], excluded_by_request=[excluded_items])[0]

    def recommend_next_item(self, request: PredictionRequest, k=10, *, excluded_items=None):
        self._require_fit()
        if k < 0:
            raise ValueError("k cannot be negative")
        scores = self.score_next_item_request(request, excluded_items)
        ranked = ((item, score) for item, score in scores.items() if score != -float("inf"))
        return sorted(ranked, key=lambda row: (-row[1], row[0]))[:k]

    recommend_next = recommend_next_item

    def save_checkpoint(self, path):
        self._require_fit()
        _atomic_torch_save({"model_id": self.model_id, "n_items": self.n_items, "config": asdict(self.config),
                            "model_state": self.model.state_dict()}, path)

    @classmethod
    def load_checkpoint(cls, path, *, device="cpu"):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["model_id"] != cls.model_id:
            raise ValueError("Not a trained HSTU checkpoint")
        result = cls(state["n_items"], HSTUConfig(**state["config"]), device=device)
        result.model.load_state_dict(state["model_state"])
        result.model.eval()
        result._is_fitted = True
        return result
