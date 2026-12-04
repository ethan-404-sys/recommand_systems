"""L4 TIGER-Set: autoregressive SID retrieval over a frozen basket candidate pool."""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from heapq import nsmallest
from operator import index
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from slate_basket.models.base import BasketInstance, SlateRecommender, SlateRecord
from slate_basket.models.l1_independent.bct import BasketContextEncoder, _freq_to_bucket
from slate_basket.models.l5_llm.semantic_ids import SID, _validated_mapping
from slate_basket.models.l5_llm.trie_decoder import PackedCandidatePoolTrie

History = Mapping[int, int]
Items = Sequence[int]
Context = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
TuningData = tuple[Sequence[History], Sequence[Items], Sequence[set[int]]]
TrainData = Sequence[tuple[History, Items]]


@dataclass
class TIGERSetConfig:
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    dropout: float = 0.1
    sid_dim: int = 128
    max_hist: int = 48
    max_obs: int = 32
    batch_size: int = 512
    lr: float = 1.5e-3
    weight_decay: float = 1e-4
    epochs: int = 12
    patience: int = 3
    max_train_samples_per_epoch: int = 0  # 0 uses every train basket
    history_loss_weight: float = 1.0
    n_history_negatives: int = 63
    variable_mask_train: bool = False


def _training_target_count(n_items: int, rng: np.random.Generator, variable: bool) -> int:
    if variable:
        return n_items - int(rng.integers(1, n_items))
    return max(1, n_items // 2)


@dataclass
class _SampledHistoryCandidates:
    """Aligned (batch, 1 + n_neg) matrices; column zero is always the positive."""

    ids: np.ndarray
    counts: np.ndarray
    blocked: np.ndarray


class TIGERSetModule(BasketContextEncoder):
    """BCT context backbone with a small causal head over four SID positions."""

    def __init__(self, n_items: int, vocab_sizes: SID, cfg: TIGERSetConfig) -> None:
        super().__init__(
            n_items, cfg.d_model, cfg.n_heads, cfg.n_layers, cfg.dropout, autoregressive=True,
        )
        self.sid_context = nn.Linear(cfg.d_model, cfg.sid_dim)
        self.code_embeddings = nn.ModuleList(
            nn.Embedding(size, cfg.sid_dim) for size in vocab_sizes[:3]
        )
        self.head_0, self.head_1, self.head_2, self.head_3 = (
            nn.Linear(cfg.sid_dim, size) for size in vocab_sizes
        )
        self.hist_logfreq_weight = nn.Parameter(torch.tensor(1.0))
        self.hist_present_weight = nn.Parameter(torch.tensor(0.5))

    @property
    def heads(self) -> tuple[nn.Linear, ...]:
        return self.head_0, self.head_1, self.head_2, self.head_3

    def encode_prefix(self, base: Context, prefix: torch.Tensor) -> torch.Tensor:
        token, segment, freq = base
        return self.encode_context(
            torch.cat((token, prefix), dim=1),
            torch.cat((segment, (prefix != self.pad_id).long() * 3), dim=1),
            torch.cat((freq, torch.zeros_like(prefix)), dim=1),
        )

    def _sid_prefix_states(self, codes: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # Level-specific embeddings and a causal tanh MLP: position l only
        # sees codes 0..l-1. Keeping this additive w.r.t. the context makes
        # the prefix contribution cacheable during frozen-pool decoding.
        e0, e1, e2 = (emb(codes[..., l]) for l, emb in enumerate(self.code_embeddings))
        return e0.tanh(), (e0 + e1).tanh(), (e0 + e1 + e2).tanh()

    def sid_logits(self, ctx: torch.Tensor, codes: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Teacher-forced logits; a level never consumes its own or later codes."""
        return self._projected_sid_logits(self.sid_context(ctx), codes)

    def _projected_sid_logits(self, query: torch.Tensor, codes: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return (self.head_0(query),) + tuple(
            head(query + state) for head, state in zip(self.heads[1:], self._sid_prefix_states(codes))
        )

    def sid_prefix_bias(self, codes: torch.Tensor) -> torch.Tensor:
        """Per-catalog item contribution of the known SID prefix (not H or O)."""
        biases = [self.head_0.bias[codes[:, 0]]]
        for l, (head, state) in enumerate(zip(self.heads[1:], self._sid_prefix_states(codes)), 1):
            code = codes[:, l]
            biases.append((head.weight[code] * state).sum(dim=-1) + head.bias[code])
        return torch.stack(biases, dim=1)

    def sampled_sid_scores(self, query: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        """Sum the raw logits along each candidate's own teacher-forced SID."""
        batch, width, _ = codes.shape
        scores = self.sid_prefix_bias(codes.flatten(0, 1)).reshape(batch, width, 4).sum(dim=-1)
        for l, head in enumerate(self.heads):
            code = codes[..., l]
            if head.out_features <= 512:
                ctx_logits = F.linear(query, head.weight).gather(1, code)
            else:
                # Avoid a second dense projection if the collision vocabulary is wide.
                ctx_logits = torch.bmm(head.weight[code], query.unsqueeze(-1)).squeeze(-1)
            scores = scores + ctx_logits.float()
        return scores

    def history_residual(self, counts: torch.Tensor) -> torch.Tensor:
        counts = counts.clamp_min(0)
        return self.hist_logfreq_weight * counts.log1p() + self.hist_present_weight * (counts > 0)


def _pad(rows: Sequence[Items], value: int, *, min_width: int = 0) -> np.ndarray:
    out = np.full((len(rows), max(min_width, max(map(len, rows), default=0))), value, dtype=np.int64)
    for i, row in enumerate(rows):
        out[i, :len(row)] = row
    return out


class TIGERSetRecommender(SlateRecommender):
    """Item-greedy set decoder over exact, locally normalized SID path scores."""

    name = "TIGER-Set"
    level = "L4"

    def __init__(
        self,
        n_items: int,
        item_to_sid: Mapping[int, SID],
        config: TIGERSetConfig | None = None,
        device: str | None = None,
    ) -> None:
        self.n_items = n_items
        self.cfg = config or TIGERSetConfig()
        if (
            min(n_items, self.cfg.batch_size, self.cfg.epochs, self.cfg.patience,
                self.cfg.sid_dim, self.cfg.n_history_negatives) < 1
            or min(self.cfg.max_hist, self.cfg.max_obs, self.cfg.max_train_samples_per_epoch) < 0
            or not math.isfinite(self.cfg.history_loss_weight) or self.cfg.history_loss_weight < 0
        ):
            raise ValueError("invalid catalog size or TIGER-Set training configuration")
        self.item_to_sid = _validated_mapping(item_to_sid)
        if len(self.item_to_sid) != n_items or max(self.item_to_sid) >= n_items:
            raise ValueError("a unique Semantic ID is required for every item_idx in [0, n_items)")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._use_bf16 = False
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                self._use_bf16 = torch.cuda.is_bf16_supported()
        # The BCT autoregressive encoder reserves n_items + 1 as PAD. Use a
        # well-formed dummy SID there; inactive PAD never participates in a path.
        codes = np.zeros((n_items + 2, 4), dtype=np.int64)
        for item, sid in self.item_to_sid.items():
            codes[item] = sid
        self.vocab_sizes = tuple((codes.max(axis=0) + 1).tolist())
        self._codes = torch.from_numpy(codes).to(self.device)
        self._sort_rank = np.full(n_items + 2, n_items, dtype=np.int64)
        self._sort_rank[np.lexsort(codes[:n_items, ::-1].T)] = np.arange(n_items)
        self.seed = 13
        self.model = self._new_model()
        self.epochs_run_ = 0
        self.best_epoch_: int | None = None
        self.user_hist_freq: Mapping[str, History] = {}

    @property
    def pad_id(self) -> int:
        return self.model.pad_id

    def _new_model(self) -> TIGERSetModule:
        return TIGERSetModule(self.n_items, self.vocab_sizes, self.cfg).to(self.device)

    def _amp(self) -> torch.amp.autocast:
        return torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self._use_bf16)

    def _prepare_history(self, history: History, obs_len: int) -> np.ndarray:
        eligible = ((i, f) for i, f in history.items() if 0 <= i < self.n_items and f > 0)
        ranked = nsmallest(
            self.cfg.max_hist + min(self.cfg.max_obs, obs_len), eligible, key=lambda pair: (-pair[1], pair[0]),
        )
        return np.asarray(ranked, dtype=np.int32).reshape(-1, 2)

    def _context(self, histories: Sequence[np.ndarray], observed: Sequence[Items]) -> Context:
        tokens, segments, frequencies = [], [], []
        for history, o in zip(histories, observed):
            obs = list(o[:self.cfg.max_obs])
            blocked = set(obs)
            top = [(i, f) for i, f in history.tolist() if i not in blocked][:self.cfg.max_hist]
            tokens.append([i for i, _ in top] + obs)
            segments.append([1] * len(top) + [2] * len(obs))
            frequencies.append([_freq_to_bucket(f) for _, f in top] + [0] * len(obs))
        return (
            torch.from_numpy(_pad(tokens, self.pad_id, min_width=1)).to(self.device),
            torch.from_numpy(_pad(segments, 0, min_width=1)).to(self.device),
            torch.from_numpy(_pad(frequencies, 0, min_width=1)).to(self.device),
        )

    def _checked_items(self, row: Items) -> list[int]:
        ids = list(map(index, row))
        if any(not 0 <= item < self.n_items for item in ids):
            raise ValueError("item IDs must belong to the Semantic ID catalog")
        return ids

    def _prefix_loss(
        self,
        histories: Sequence[np.ndarray],
        observed: Sequence[Items],
        prefixes: Sequence[Items],
        positive: Items,
        sampled: _SampledHistoryCandidates | None = None,
    ) -> torch.Tensor:
        base = self._context(histories, observed)
        prefix = torch.from_numpy(_pad(prefixes, self.pad_id)).to(self.device)
        codes = self._codes[torch.as_tensor(positive, device=self.device)]
        with self._amp():
            query = self.model.sid_context(self.model.encode_prefix(base, prefix))
            logits = self.model._projected_sid_logits(query, codes)
            loss = sum(F.cross_entropy(logit, codes[:, l]) for l, logit in enumerate(logits))
            if sampled is not None:
                cand_codes = self._codes[torch.from_numpy(sampled.ids).to(self.device)]
                cand_scores = self.model.sampled_sid_scores(query, cand_codes)
                counts = torch.from_numpy(sampled.counts).to(self.device)
                blocked = torch.from_numpy(sampled.blocked).to(self.device)
                cand_scores = (cand_scores + self.model.history_residual(counts)).masked_fill(blocked, -torch.inf)
                label = cand_codes.new_zeros(len(positive))
                loss = loss + self.cfg.history_loss_weight * F.cross_entropy(cand_scores, label)
        return loss

    @torch.no_grad()
    def _tuning_loss(
        self, histories: Sequence[np.ndarray], observed: Sequence[Items], targets: Sequence[Items],
    ) -> float:
        self.model.eval()
        rng = np.random.default_rng(self.seed)
        total = torch.zeros((), device=self.device)
        for lo in range(0, len(observed), self.cfg.batch_size):
            hi = lo + self.cfg.batch_size
            prefix, positive = [], []
            for target in targets[lo:hi]:
                permutation = rng.permutation(target).tolist()
                j = int(rng.integers(len(permutation)))
                prefix.append(permutation[:j])
                positive.append(permutation[j])
            total += len(positive) * self._prefix_loss(histories[lo:hi], observed[lo:hi], prefix, positive)
        return total.item() / len(observed)

    def fit(
        self,
        train_data: TrainData,
        val_data: TuningData | None = None,
        seed: int = 13,
        *,
        val_role: str = "tuning",
    ) -> None:
        """Train on chronological train baskets; only prefiltered tuning rows may stop training.

        The BCT tuple input carries no split labels. The caller must provide
        strictly prior histories, train-only baskets and disjoint tuning users.
        Each epoch resamples a half-basket mask (or uniform observed size when
        opted in) and one uniformly chosen
        teacher-forced position from a random permutation of its target set.
        """
        if not len(train_data):
            raise ValueError("train_data must contain at least one train basket")
        tuning = None
        if val_data is not None:
            if val_role != "tuning":
                raise ValueError("early stopping requires val_role == 'tuning'")
            h, o, t = val_data
            if not len(o) or len(h) != len(o) or len(t) != len(o):
                raise ValueError("tuning inputs must be aligned and nonempty")
            observed = [self._checked_items(row) for row in o]
            targets = [sorted(set(self._checked_items(row))) for row in t]
            if any(not target or set(target).intersection(obs) for target, obs in zip(targets, observed)):
                raise ValueError("tuning targets must be nonempty and disjoint from observed items")
            tuning = ([self._prepare_history(row, len(obs)) for row, obs in zip(h, observed)], observed, targets)

        baskets = []
        histories = []
        valid_rows = []
        train_items: set[int] = set()
        for row, (history, basket) in enumerate(train_data):
            ids = sorted(set(self._checked_items(basket)))
            if not ids:
                raise ValueError("train baskets must be nonempty")
            if self.cfg.variable_mask_train and len(ids) < 2:
                continue
            obs_len = (len(ids) - 1 if self.cfg.variable_mask_train
                       else len(ids) - max(1, len(ids) // 2))
            histories.append(self._prepare_history(history, obs_len))
            baskets.append(np.asarray(ids, dtype=np.int32))
            valid_rows.append(row)
            train_items.update(ids)
        if not baskets:
            raise ValueError("Variable-mask training requires a train basket with at least two items")
        catalog = np.asarray(sorted(train_items), dtype=np.int64)

        self.seed = seed
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.model = self._new_model()
        self.epochs_run_, self.best_epoch_ = 0, None
        n = len(baskets)
        n_epoch = min(n, self.cfg.max_train_samples_per_epoch or n)
        batch_size = self.cfg.batch_size
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay,
            fused=self.device.type == "cuda",
        )
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=math.ceil(n_epoch / batch_size) * self.cfg.epochs, eta_min=0.05 * self.cfg.lr,
        )
        best_loss, stale, best_state = math.inf, 0, None
        fit_history = self.cfg.history_loss_weight > 0
        for epoch in range(1, self.cfg.epochs + 1):
            self.model.train()
            rows = rng.permutation(n) if n_epoch == n else rng.choice(n, n_epoch, replace=False)
            train_loss = torch.zeros((), device=self.device)
            for start in range(0, n_epoch, batch_size):
                indices = rows[start:start + batch_size]
                batch_h, batch_o, prefix, positive = [], [], [], []
                if fit_history:
                    shape = (len(indices), 1 + self.cfg.n_history_negatives)
                    # Independent uniform catalog draws with replacement, never
                    # history-conditioned. The full basket masks false negatives.
                    candidate_ids = np.empty(shape, dtype=np.int64)
                    candidate_ids[:, 1:] = rng.choice(catalog, size=(shape[0], shape[1] - 1))
                    candidate_counts = np.empty(shape, dtype=np.float32)
                    candidate_blocked = np.zeros(shape, dtype=bool)
                for col, row in enumerate(indices):
                    basket = rng.permutation(baskets[row]).tolist()
                    m = _training_target_count(len(basket), rng, self.cfg.variable_mask_train)
                    j = int(rng.integers(m))
                    pos = basket[j]
                    cached = histories[row]
                    batch_h.append(cached)
                    batch_o.append(basket[m:])
                    prefix.append(basket[:j])
                    positive.append(pos)
                    if fit_history:
                        blocked = set(basket)
                        history = train_data[valid_rows[row]][0]
                        candidate_ids[col, 0] = pos
                        candidates = candidate_ids[col].tolist()
                        candidate_counts[col] = [history.get(item, 0) for item in candidates]
                        candidate_blocked[col, 1:] = [item in blocked for item in candidates[1:]]
                sampled = (
                    _SampledHistoryCandidates(candidate_ids, candidate_counts, candidate_blocked)
                    if fit_history else None
                )
                optimizer.zero_grad(set_to_none=True)
                loss = self._prefix_loss(batch_h, batch_o, prefix, positive, sampled)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                schedule.step()
                train_loss += loss.detach() * len(indices)
            self.epochs_run_ = epoch
            mean_loss = train_loss.item() / n_epoch
            if not math.isfinite(mean_loss):
                raise RuntimeError("non-finite TIGER-Set training loss")
            message = f"  [TIGER-Set seed={seed}] epoch {epoch}/{self.cfg.epochs} | loss={mean_loss:.4f}"
            message += (
                f" | w_logf={self.model.hist_logfreq_weight.item():.3f}"
                f" w_pres={self.model.hist_present_weight.item():.3f}"
            )
            if tuning is not None:
                val_loss = self._tuning_loss(*tuning)
                if not math.isfinite(val_loss):
                    raise RuntimeError("non-finite TIGER-Set tuning loss")
                message += f" | val_tuning_SID_NLL={val_loss:.4f}"
                if val_loss < best_loss - 1e-4:
                    best_loss, stale = val_loss, 0
                    self.best_epoch_ = epoch
                    best_state = {k: v.detach().to("cpu", copy=True) for k, v in self.model.state_dict().items()}
                else:
                    stale += 1
            print(message, flush=True)
            if stale >= self.cfg.patience:
                break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()

    def _pool_arrays(
        self, histories: Sequence[History], observed: Sequence[Items], pools: Sequence[Items], k: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        rows = []
        for obs, pool in zip(observed, pools):
            blocked = set(obs)
            # Deduplicate in the frozen pool and drop O before making trie leaves.
            row = [i for i in dict.fromkeys(self._checked_items(pool)) if i not in blocked]
            if len(row) < k:
                raise ValueError("candidate pool has fewer than k distinct unobserved items")
            rows.append(row)
        ids = _pad(rows, self.pad_id)
        ids = np.take_along_axis(ids, np.argsort(self._sort_rank[ids], axis=1), axis=1)
        counts = np.zeros(ids.shape, dtype=np.float32)
        for j, (row, history) in enumerate(zip(ids, histories)):
            if history:
                counts[j, :len(rows[j])] = [history.get(i, 0) for i in row[:len(rows[j])].tolist()]
        return ids, counts

    @torch.inference_mode()
    def generate_slates_batch(
        self,
        hist_freqs: Sequence[History],
        obs_lists: Sequence[Items],
        candidate_pools: Sequence[Items],
        k: int = 10,
        beam_width: int = 1,
        batch_size: int = 512,
    ) -> tuple[list[list[int]], list[float]]:
        """Return exact-K slates and their history-adjusted conditional log scores.

        One BCT forward per order per slot plus a batched sparse trie score.
        No catalog-wide item logits, per-item forwards, or per-slot host sync.
        Ties are resolved by ascending SID, independent of pool input order.
        """
        if len(hist_freqs) != len(obs_lists) or len(candidate_pools) != len(obs_lists):
            raise ValueError("histories, observations and candidate pools must align")
        if k < 0 or batch_size < 1 or beam_width != 1:
            raise ValueError("k must be nonnegative, batch_size positive, and only beam_width=1 is supported")
        if k == 0:
            return [[] for _ in obs_lists], [0.0] * len(obs_lists)
        if not len(obs_lists):
            return [], []
        self.model.eval()
        catalog_bias = self.model.sid_prefix_bias(self._codes)
        slates: list[list[int]] = []
        scores: list[float] = []
        for lo in range(0, len(obs_lists), batch_size):
            sl = slice(lo, lo + batch_size)
            histories = hist_freqs[sl]
            observed = [self._checked_items(row) for row in obs_lists[sl]]
            ids_np, counts = self._pool_arrays(histories, observed, candidate_pools[sl], k)
            ids = torch.from_numpy(ids_np).to(self.device)
            active = ids != self.pad_id
            base = self._context([self._prepare_history(h, len(o)) for h, o in zip(histories, observed)], observed)
            codes = self._codes[ids]
            # Dummy PAD must sort after all real SIDs, including the all-zero SID.
            trie = PackedCandidatePoolTrie.from_sorted_sids(codes.masked_fill(~active.unsqueeze(-1), -1))
            bias = catalog_bias[ids].transpose(1, 2)
            counts = torch.from_numpy(counts).to(self.device)
            residual = self.model.history_residual(counts)
            # Dense projections are cheap for small codebooks. Gather weights
            # instead for an unusually wide collision level, avoiding B * max_c3.
            gathered = [
                head.weight[codes[..., l]] if head.out_features > 512 else None
                for l, head in enumerate(self.model.heads)
            ]
            prefix = ids.new_empty((len(ids), k))
            score = residual.new_zeros(len(ids))
            for step in range(k):
                with self._amp():
                    ctx = self.model.encode_prefix(base, prefix[:, :step])
                    query = self.model.sid_context(ctx)
                    edge_logits = []
                    for l, (head, weight) in enumerate(zip(self.model.heads, gathered)):
                        if weight is None:
                            edge = F.linear(query, head.weight).gather(1, codes[..., l])
                        else:
                            edge = torch.bmm(weight, query.unsqueeze(-1)).squeeze(-1)
                        edge_logits.append(edge.float())
                sid_log_probs = trie.leaf_log_probs(torch.stack(edge_logits, dim=1) + bias, active)
                logits = sid_log_probs + residual
                choice = logits.argmax(dim=-1, keepdim=True)
                prefix[:, step:step + 1] = ids.gather(1, choice)
                score += (logits.gather(1, choice).squeeze(1) - logits.logsumexp(dim=1))
                active.scatter_(1, choice, False)
            batch_scores = score.cpu().tolist()
            if not all(map(math.isfinite, batch_scores)):
                raise RuntimeError("non-finite TIGER-Set decode scores")
            slates.extend(prefix.cpu().tolist())
            scores.extend(batch_scores)
        return slates, scores

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "n_items": self.n_items, "item_to_sid": self.item_to_sid, "cfg": asdict(self.cfg),
            "seed": self.seed, "state_dict": self.model.state_dict(),
            "epochs_run": self.epochs_run_, "best_epoch": self.best_epoch_,
        }, path)

    @classmethod
    def load(cls, path: Path, device: str | None = None) -> TIGERSetRecommender:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        rec = cls(checkpoint["n_items"], checkpoint["item_to_sid"], TIGERSetConfig(**checkpoint["cfg"]), device)
        rec.seed = checkpoint["seed"]
        rec.epochs_run_, rec.best_epoch_ = checkpoint["epochs_run"], checkpoint["best_epoch"]
        rec.model.load_state_dict(checkpoint["state_dict"])
        rec.model.eval()
        return rec

    def recommend_slate(self, instance: BasketInstance, k: int = 10) -> SlateRecord:
        start = time.perf_counter()
        history = self.user_hist_freq.get(instance.user_id)
        if history is None:
            history = Counter(instance.history_items)
        slates, _ = self.generate_slates_batch([history], [instance.observed_items], [instance.candidate_pool], k=k)
        return SlateRecord(
            dataset=instance.dataset, method=self.name, level=self.level, checkpoint=f"tiger_set_seed{self.seed}",
            seed=self.seed, user_id=instance.user_id, order_id=instance.order_id, mask_id=instance.mask_id,
            pool_id=instance.pool_id, k=k, slate=slates[0], latency_ms=(time.perf_counter() - start) * 1000,
            forward_passes=k,
        )
