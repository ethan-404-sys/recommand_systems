"""Original TIGER next-item pipeline and the atomic sequential SASRec control."""

from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from operator import index

import numpy as np
import torch
from torch.nn import functional as F

from slate_basket.data.amazon_relational import train_group_ends
from slate_basket.models.base import PredictionRequest
from slate_basket.models.l1_independent.sasrec import SASRecConfig, SASRecModule
from slate_basket.models.l4_generative.t5_sid_backbone import T5SIDBackbone, T5SIDConfig
from slate_basket.models.tokenizers.rq_vae import RQKMeansTokenizer, RQVAEConfig, RQVAETokenizer, code_usage


@dataclass(frozen=True)
class NextItemFitConfig:
    epochs: int = 20
    batch_size: int = 256
    lr: float = 1e-3

    def __post_init__(self):
        if min(self.epochs, self.batch_size) < 1 or not 0 < self.lr < float("inf"):
            raise ValueError("Invalid next-item fit budget")


def _prepare_sequences(sequences, catalog_items, train_group_sizes=None):
    seqs = [(str(user), tuple(index(i) for i in seq),
             train_group_ends(seq, train_group_sizes.get(user) if train_group_sizes is not None else None))
            for user, seq in sequences.items() if len(seq)]
    if any(i not in catalog_items for _, seq, _ in seqs for i in seq):
        raise ValueError("Training sequences contain items outside the catalog")
    if not any(len(seq) > (ends[0] if ends else 1) for _, seq, ends in seqs):
        raise ValueError("At least one train sequence must have a next-item transition")
    return seqs


def _next_item_batches(seqs, batch_size, max_history, rng):
    # Index all transitions without retaining a copy of each overlapping prefix.
    cuts = np.cumsum([0, *(len(seq) - (ends[0] if ends else 1) for _, seq, ends in seqs)])
    order = rng.permutation(cuts[-1])
    for offset in range(0, len(order), batch_size):
        edges = order[offset:offset + batch_size]
        source = np.searchsorted(cuts, edges, side="right") - 1
        rows = []
        for j, offset_in_history in zip(source, edges - cuts[source], strict=True):
            user, seq, ends = seqs[j]
            target = offset_in_history + (ends[0] if ends else 1)
            # Every tied target shares the complete strictly earlier prefix.
            stop = ends[bisect_right(ends, target) - 1] if ends else target
            rows.append((user, seq[max(0, stop - max_history):stop], seq[target]))
        yield tuple(zip(*rows))


class OriginalTIGERRecommender:
    model_id = "tiger_next"

    def __init__(self, *, tokenizer_type="rq_vae", tokenizer_config: RQVAEConfig | None = None,
                 backbone_config: T5SIDConfig | None = None, fit_config: NextItemFitConfig | None = None,
                 device="cpu", tokenizer_fit: NextItemFitConfig | None = None):
        if tokenizer_type not in ("rq_vae", "rq_kmeans"):
            raise ValueError("TIGER tokenizer_type must be rq_vae or rq_kmeans")
        self.tokenizer_type = tokenizer_type
        self.tokenizer_config = tokenizer_config
        self.backbone_config = backbone_config or T5SIDConfig()
        self.fit_config = fit_config or NextItemFitConfig()
        self.tokenizer_fit = tokenizer_fit or NextItemFitConfig()
        self.device = torch.device(device)
        self.backbone: T5SIDBackbone | None = None
        self.token_temperature = 1.0

    def _fit_tokenizer(self, features, train_rows, config, seed, **kwargs):
        if kwargs:
            raise TypeError(f"Unexpected TIGER tokenizer arguments: {tuple(kwargs)}")
        if self.tokenizer_type == "rq_kmeans":
            tokenizer = RQKMeansTokenizer(config.n_levels, config.codebook_size, seed=seed)
            tokenizer.fit(features[train_rows])
            return tokenizer, list(tokenizer.training_mse_)
        tokenizer = RQVAETokenizer(config).to(self.device)
        return tokenizer, self._fit_rqvae(tokenizer, features[train_rows], seed)

    def _fit_rqvae(self, tokenizer, features, seed, **kwargs):
        c = self.tokenizer_fit
        tokenizer.initialize_codebooks(features, seed=seed)
        return tokenizer.fit(features, epochs=c.epochs, batch_size=c.batch_size, lr=c.lr, seed=seed, **kwargs)

    def fit_next_item_sequences(self, train_sequences: Mapping[str, Sequence[int]], item_features,
                                *, item_indices=None, seed=13, train_group_sizes=None, **tokenizer_kwargs):
        features = np.asarray(item_features, dtype=np.float32)
        if features.ndim != 2 or not all(features.shape) or not np.isfinite(features).all():
            raise ValueError("TIGER needs a finite item-by-feature matrix")
        ids = list(range(len(features))) if item_indices is None else [index(i) for i in item_indices]
        if len(ids) != len(features) or len(set(ids)) != len(ids):
            raise ValueError("Features must align with unique item indices")
        seqs = _prepare_sequences(train_sequences, set(ids), train_group_sizes)
        train_items = {i for _, seq, _ in seqs for i in seq}
        train_rows = np.flatnonzero(np.isin(ids, sorted(train_items)))
        config = self.tokenizer_config or RQVAEConfig(input_dim=features.shape[1])
        if features.shape[1] != config.input_dim:
            raise ValueError("Tokenization feature dimension mismatch")
        torch.manual_seed(seed)
        self.tokenizer, self.tokenizer_history = self._fit_tokenizer(
            features, train_rows, config, seed, **tokenizer_kwargs)
        self.item_sids = self.tokenizer.item_sids(features, ids)
        self.train_code_usage = code_usage([self.item_sids[ids[j]][:-1] for j in train_rows])
        collision_size = 1 + max(sid[-1] for sid in self.item_sids.values())
        self.backbone = T5SIDBackbone(
            self.item_sids,
            self.backbone_config,
            level_sizes=(*([config.codebook_size] * config.n_levels), collision_size),
        ).to(self.device)
        self.train_losses = self._fit_backbone(seqs, seed)
        return self.train_losses

    def _fit_backbone(self, seqs, seed):
        c = self.fit_config
        opt = torch.optim.AdamW(self.backbone.parameters(), lr=c.lr)
        rng = np.random.default_rng(seed)
        metrics = []
        self.backbone.train()
        for _ in range(c.epochs):
            total, n = 0.0, 0
            for users, histories, targets in _next_item_batches(seqs, c.batch_size, self.backbone_config.max_history, rng):
                opt.zero_grad(set_to_none=True)
                loss = self.backbone.training_loss(users, histories, targets, temperature=self.token_temperature)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite TIGER token CE")
                loss.backward()
                opt.step()
                total += loss.item() * len(targets)
                n += len(targets)
            metrics.append(total / n)
        self.backbone.eval()
        return metrics

    def score_next_item_request(self, request: PredictionRequest, *, excluded_items=None) -> dict[int, float]:
        return dict(self._require_fit().exact_score_candidates(request, excluded_items=excluded_items))

    def recommend_next(self, request: PredictionRequest, k=10, *, beam_width=20, excluded_items=None):
        """Rank one next item's alternatives from a GT-free request."""
        return self._require_fit().constrained_beam_search(
            request, k, beam_width=beam_width, excluded_items=excluded_items)

    def _require_fit(self):
        if self.backbone is None:
            raise RuntimeError("Fit the next-item recommender before inference")
        return self.backbone


class SASRecNextItemAdapter:
    """Train the existing atomic causal backbone on the same chronological prefixes."""

    model_id = "sasrec_next"

    def __init__(self, n_items: int, config: SASRecConfig | None = None, *, device="cpu"):
        self.n_items = n_items
        self.config = config or SASRecConfig()
        self.device = torch.device(device)
        self.model = None

    def _encode_histories(self, histories):
        model = self.model
        length = model.max_len
        padded = np.full((len(histories), length), model.pad_id, dtype=np.int64)
        for j, history in enumerate(histories):
            suffix = history[-length:]
            if not len(suffix):
                raise ValueError("SASRec histories cannot be empty")
            padded[j, -len(suffix):] = suffix
        ids = torch.from_numpy(padded).to(self.device)
        pos = torch.arange(length, device=self.device)
        x = model.emb_drop(model.item_emb(ids) + model.pos_emb(pos))
        pad = ids.eq(model.pad_id)
        blocked = (pos[None, :] > pos[:, None]) | pad[:, None, :]
        # A padding query can attend to itself, keeping even fast-path
        # attention finite. Real queries still cannot attend to padding.
        blocked[:, pos, pos] = False
        mask = blocked.repeat_interleave(self.config.n_heads, dim=0)
        states = model.encoder(x, mask=mask)
        return model.out_norm(states[:, -1, :])

    def fit_next_item_sequences(self, train_sequences, *, seed=13, train_group_sizes=None):
        c = self.config
        if self.n_items < 2 or min(c.epochs, c.batch_size, c.max_len) < 1:
            raise ValueError("Invalid next-item SASRec training dimensions")
        if not c.use_full_softmax:
            raise ValueError("The Stage C SASRec adapter uses atomic full-softmax CE")
        seqs = _prepare_sequences(train_sequences, range(self.n_items), train_group_sizes)
        torch.manual_seed(seed)
        self.model = SASRecModule(self.n_items, c.max_len, c.d_model, c.n_heads, c.n_layers, c.dropout).to(self.device)
        opt = torch.optim.AdamW(self.model.parameters(), lr=c.lr, weight_decay=c.weight_decay)
        rng = np.random.default_rng(seed)
        losses = []
        for _ in range(c.epochs):
            total, n = 0.0, 0
            for _, histories, targets in _next_item_batches(seqs, c.batch_size, c.max_len, rng):
                y = torch.tensor(targets, device=self.device)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(self.model.score_all_catalog(self._encode_histories(histories)), y)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite next-item SASRec loss")
                loss.backward()
                opt.step()
                total += loss.item() * len(targets)
                n += len(targets)
            losses.append(total / n)
        self.model.eval()
        return losses

    def frozen_item_embeddings(self):
        if self.model is None:
            raise RuntimeError("Fit SASRec on training sequences before exporting the LETTER teacher")
        return self.model.item_emb.weight[:self.n_items].detach().clone()

    @torch.inference_mode()
    def score_next_item_request(self, request: PredictionRequest, *, excluded_items=None):
        return self.score_next_item_requests([request], excluded_by_request=[excluded_items])[0]

    @torch.inference_mode()
    def score_next_item_requests(self, requests, *, excluded_by_request=None):
        if self.model is None:
            raise RuntimeError("Fit SASRec before inference")
        requests = list(requests)
        if not requests:
            return []
        exclusions = [None] * len(requests) if excluded_by_request is None else excluded_by_request
        pools = []
        for request, excluded_items in zip(requests, exclusions, strict=True):
            if not isinstance(request, PredictionRequest) or request.observed_items or not request.history_items:
                raise ValueError("SASRec inference requires a GT-free next-item request")
            if any(not 0 <= index(i) < self.n_items for i in (*request.history_items, *request.candidate_pool)):
                raise ValueError("History or candidate items outside SASRec catalog")
            if len(set(request.candidate_pool)) != len(request.candidate_pool):
                raise ValueError("Frozen candidate pools cannot contain duplicate items")
            excluded = set() if excluded_items is None else set(excluded_items)
            pools.append([i for i in request.candidate_pool if i not in excluded])
        self.model.eval()
        contexts = self._encode_histories([r.history_items for r in requests])
        results = []
        for context, pool in zip(contexts, pools, strict=True):
            ids = torch.tensor([pool], dtype=torch.long, device=self.device)
            scores = self.model.score_items(context[None, :], ids)[0].tolist()
            results.append(dict(zip(pool, scores, strict=True)))
        return results
