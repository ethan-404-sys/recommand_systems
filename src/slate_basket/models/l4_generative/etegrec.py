"""Alternating end-to-end generative recommendation with SIA and PSA."""

from contextlib import nullcontext
from dataclasses import asdict, dataclass
from math import isfinite
from operator import index
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from slate_basket.models.base import PredictionRequest
from slate_basket.models.l1_independent.sasrec import SASRecConfig
from slate_basket.models.l4_generative.t5_sid_backbone import SIDVocabulary, T5SIDBackbone, T5SIDConfig
from slate_basket.models.l4_generative.tiger import (
    NextItemFitConfig,
    SASRecNextItemAdapter,
    _next_item_batches,
    _prepare_sequences,
)
from slate_basket.models.tokenizers.rq_vae import RQVAEConfig, RQVAETokenizer


def _stage_d_t5_config():
    return T5SIDConfig(d_model=128, d_ff=512, n_heads=4, d_kv=32, n_encoder_layers=6, n_decoder_layers=6)


def _atomic_torch_save(payload, path):
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as temp:
        staging = Path(temp.name)
    try:
        torch.save(payload, staging)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def _distance_logits(residual, weight):
    # O(batch * codes) memory, without a broadcasted feature dimension.
    return 2 * (residual @ weight.T) - weight.square().sum(-1)


def symmetric_kl_loss(sequence_logits, item_logits):
    """Positive symmetric KL (Jeffreys divergence / 2), minimized by SIA."""
    lp = sequence_logits.float().log_softmax(-1)
    lq = item_logits.float().log_softmax(-1)
    # Equivalent to KL(p || q) + KL(q || p); the monotonicity of exp also
    # prevents negative cancellation and gives exact zero at identity.
    return 0.5 * ((lp.exp() - lq.exp()) * (lp - lq)).sum(-1).mean()


def _preference_semantic_loss(preference, reconstruction, targets, temperature):
    scores = F.normalize(preference.float(), dim=-1) @ F.normalize(reconstruction.float(), dim=-1).T
    scores = scores / temperature
    # Repeated targets in a batch are positives, not accidental negatives.
    positive = scores.masked_fill(targets[:, None].ne(targets), -torch.inf)
    return sum((scores.logsumexp(i) - positive.logsumexp(i)).mean() for i in (0, 1)) / 2


@dataclass(frozen=True)
class ETEGRecConfig:
    alternating_period: int = 3
    lambda_sia: float = 1.0
    lambda_psa: float = 1.0
    psa_temperature: float = 0.1

    def __post_init__(self):
        if (self.alternating_period < 2 or not 0 < self.psa_temperature < float("inf")
                or any(not isfinite(w) or w < 0 for w in (self.lambda_sia, self.lambda_psa))):
            raise ValueError("Invalid ETEGRec alternating configuration")


class _RQNextItemRecommender:
    """Shared 3-level Stage C vocabulary, catalog snapshots and scoring."""

    def __init__(self, *, tokenizer_config=None, backbone_config=None, fit_config=None,
                 tokenizer_fit=None, device="cpu"):
        self.tokenizer_config = tokenizer_config
        self.backbone_config = backbone_config or _stage_d_t5_config()
        self.fit_config = fit_config or NextItemFitConfig()
        self.tokenizer_fit = tokenizer_fit or NextItemFitConfig()
        self.device = torch.device(device)
        self.backbone = None

    def _initialize(self, train_sequences, item_embeddings, *, item_indices, seed, train_group_sizes,
                    pretrained_tokenizer=None):
        features = torch.as_tensor(item_embeddings, dtype=torch.float32).detach().cpu()
        if features.ndim != 2 or not all(features.shape) or not torch.isfinite(features).all():
            raise ValueError("Expected finite, nonempty item embeddings")
        ids = list(range(len(features))) if item_indices is None else list(map(index, item_indices))
        if len(ids) != len(features) or len(set(ids)) != len(ids):
            raise ValueError("Item indices must align to unique feature rows")
        seqs = _prepare_sequences(train_sequences, set(ids), train_group_sizes)
        train_items = sorted({i for _, seq, _ in seqs for i in seq})
        self._item_rows = {item: row for row, item in enumerate(ids)}
        self._features, self._item_indices = features.clone(), ids
        self._train_items = train_items
        c = (self.tokenizer_config or (pretrained_tokenizer.config if pretrained_tokenizer is not None else None)
             or RQVAEConfig(input_dim=features.shape[1], n_levels=3, latent_dim=128))
        if c.n_levels != 3 or c.input_dim != features.shape[1]:
            raise ValueError("Stage D T5 models require three residual levels and aligned item features")
        self.tokenizer_config = c
        torch.manual_seed(seed)
        self.tokenizer = RQVAETokenizer(c).to(self.device)
        self.tokenizer_history = []
        if pretrained_tokenizer is None:
            train_features = self._item_features(train_items).cpu()
            self.tokenizer.initialize_codebooks(train_features, seed=seed)
            budget = self.tokenizer_fit
            self.tokenizer_history = self.tokenizer.fit(
                train_features, epochs=budget.epochs, batch_size=budget.batch_size, lr=budget.lr, seed=seed)
        else:
            if pretrained_tokenizer.config != c:
                raise ValueError("Pretrained RQ-VAE configuration differs from the requested one")
            self.tokenizer.load_state_dict(pretrained_tokenizer.state_dict())
        # Pretraining's last backward must not be mistaken for an alignment gradient.
        self.tokenizer.zero_grad(set_to_none=True)
        self.tokenizer.eval()
        self.backbone = None
        self._collision_capacity = 0
        self.reindex_catalog()
        return seqs

    def _item_features(self, items):
        return self._features[[self._item_rows[i] for i in items]].to(self.device)

    def _tokenizer_versions(self):
        return tuple(p._version for p in self.tokenizer.parameters())

    def _make_backbone(self, item_sids, level_sizes):
        return T5SIDBackbone(item_sids, self.backbone_config, level_sizes=level_sizes).to(self.device)

    def _level_sizes(self, collision_capacity):
        return (*([self.tokenizer_config.codebook_size] * 3), collision_capacity)

    @torch.no_grad()
    def reindex_catalog(self):
        """Build and validate a full bijection before publishing the vocabulary."""
        item_sids = self.tokenizer.item_sids(self._features, self._item_indices)
        needed = 1 + max(sid[-1] for sid in item_sids.values())
        return self._publish_catalog(item_sids, needed)

    def _publish_catalog(self, item_sids, needed):
        capacity = max(self._collision_capacity, 1 << (needed - 1).bit_length())
        sizes = self._level_sizes(capacity)
        resized = False
        if self.backbone is None:
            self.backbone = self._make_backbone(item_sids, sizes)
        else:
            vocab = SIDVocabulary(item_sids, self.backbone_config.user_buckets, sizes)
            if vocab.size > self.backbone.vocab.size:
                # Only the final token range grows, so all earlier IDs keep their rows.
                self.backbone.model.resize_token_embeddings(vocab.size, mean_resizing=False)
                resized = True
            self.backbone.vocab = vocab
        self.item_sids = item_sids
        self._collision_capacity = capacity
        return resized

    def _require_fit(self):
        if self.backbone is None:
            raise RuntimeError("Fit or load the next-item model before inference")
        return self.backbone

    def score_next_item_request(self, request: PredictionRequest, excluded_items=None):
        return dict(self._require_fit().exact_score_candidates(request, excluded_items=excluded_items))

    def constrained_beam_search(self, request: PredictionRequest, k=10, *, beam_width=20, excluded_items=None):
        return self._require_fit().constrained_beam_search(request, k, beam_width=beam_width,
                                                            excluded_items=excluded_items)

    def recommend_next_item(self, request: PredictionRequest, k=10, *, beam_width=20, excluded_items=None):
        return self.constrained_beam_search(request, k, beam_width=beam_width, excluded_items=excluded_items)

    recommend_next = recommend_next_item


class ETEGRecRecommender(_RQNextItemRecommender):
    model_id = "etegrec_next"

    def __init__(self, *, config: ETEGRecConfig | None = None, **kwargs):
        super().__init__(**kwargs)
        self.config = config or ETEGRecConfig()
        self.sid_version = 0
        self.recommender_sid_version = None
        self._catalog_dirty = False

    def _make_backbone(self, item_sids, level_sizes):
        backbone = super()._make_backbone(item_sids, level_sizes)
        # The trainable projection belongs to the recommender side of the freeze boundary.
        d_model, d_item = self.backbone_config.d_model, self.tokenizer_config.input_dim
        backbone.sequence_projection = nn.Linear(d_model, self.tokenizer_config.latent_dim, bias=False).to(self.device)
        backbone.preference_projection = (nn.Identity() if d_model == d_item else
                                          nn.Linear(d_model, d_item, bias=False).to(self.device))
        return backbone

    def initialize(self, train_sequences, item_embeddings=None, *, item_indices=None, seed=13,
                   train_group_sizes=None, sasrec_config=None, pretrained_tokenizer=None):
        self.sid_version = 0
        self.recommender_sid_version = None
        if item_embeddings is None:
            ids = (sorted({i for s in train_sequences.values() for i in s}) if item_indices is None else
                   list(map(index, item_indices)))
            _prepare_sequences(train_sequences, set(ids), train_group_sizes)
            if len(set(ids)) != len(ids):
                raise ValueError("SASRec teacher requires unique catalog item IDs")
            to_dense = {item: row for row, item in enumerate(ids)}
            teacher = SASRecNextItemAdapter(len(ids), sasrec_config or SASRecConfig(), device=self.device)
            teacher.fit_next_item_sequences({u: [to_dense[i] for i in s] for u, s in train_sequences.items()},
                                            seed=seed, train_group_sizes=train_group_sizes)
            item_embeddings, item_indices = teacher.frozen_item_embeddings(), ids
        return self._initialize(train_sequences, item_embeddings, item_indices=item_indices, seed=seed,
                                train_group_sizes=train_group_sizes, pretrained_tokenizer=pretrained_tokenizer)

    def reindex_catalog(self):
        resized = super().reindex_catalog()
        self.sid_version += 1
        self._catalog_dirty = False
        self._indexed_tokenizer_versions = self._tokenizer_versions()
        return resized

    def _needs_reindex(self):
        return self._catalog_dirty or self._indexed_tokenizer_versions != self._tokenizer_versions()

    def _require_budget(self):
        if self.fit_config.epochs < 2:
            raise RuntimeError("ETEGRec needs at least two training epochs to cover both alternating phases")

    def _require_fit(self):
        self._require_budget()
        backbone = super()._require_fit()
        if self._needs_reindex() or self.recommender_sid_version != self.sid_version:
            raise RuntimeError("ETEGRec needs a recommender epoch on the final frozen SID version before inference or saving")
        return backbone

    def _shared_quantization(self, latent):
        residual = latent
        logits, selections, residual_inputs = [], [], []
        for book in self.tokenizer.codebooks:
            distance = _distance_logits(residual, book.weight)
            vector = book(distance.argmax(-1))
            logits.append(distance)
            selections.append(vector)
            residual_inputs.append(residual)
            residual = residual - vector.detach()
        return torch.stack(logits, dim=1), selections, residual_inputs

    def _item_alignment(self, x):
        tok = self.tokenizer
        z = tok.encoder(x)
        logits, selections, residuals = self._shared_quantization(z)
        losses = [F.mse_loss(vector, residual.detach()) + tok.config.beta * F.mse_loss(residual, vector.detach())
                  for vector, residual in zip(selections, residuals, strict=True)]
        quantized = torch.stack(selections).sum(0)
        reconstruction = tok.decoder(quantized.detach() + (z - z.detach()))
        return logits, reconstruction, F.mse_loss(reconstruction, x) + torch.stack(losses).mean()

    def _sequence_states(self, users, histories, targets):
        b = self.backbone
        encoder = b._padded([b.vocab.encoder_tokens(u, h, b.config.max_history)
                             for u, h in zip(users, histories, strict=True)], b.vocab.pad)
        labels = b._padded([b.vocab.target_tokens(i) for i in targets], -100)
        decoder = b._shift(labels)
        mask = encoder.ne(b.vocab.pad)
        output = b.model(input_ids=encoder, attention_mask=mask, decoder_input_ids=decoder,
                         output_hidden_states=True, use_cache=False)
        # Pool history-code states, not the user bucket or EOS.
        history_mask = mask & encoder.ne(b.vocab.eos)
        history_mask[:, 0] = False
        pooled = ((output.encoder_last_hidden_state * history_mask.unsqueeze(-1)).sum(1)
                  / history_mask.sum(1, keepdim=True).clamp_min(1))
        preference = b.preference_projection(output.decoder_hidden_states[-1][:, 0])
        rec = F.cross_entropy(output.logits.float().flatten(0, 1), labels.flatten(), ignore_index=-100)
        return b.sequence_projection(pooled), preference, rec

    def _sequence_alignment(self, users, histories, targets, *, freeze_backbone=False):
        with torch.no_grad() if freeze_backbone else nullcontext():
            latent, preference, rec = self._sequence_states(users, histories, targets)
        # Shared codebooks remain live during tokenizer optimization, even
        # though the projected T5 hidden states are frozen in that phase.
        logits, _, _ = self._shared_quantization(latent)
        return logits, preference, rec

    def optimization_step(self, users, histories, targets, optimizer, *, phase):
        """Optimize exactly one side. Call reindex_catalog after a tokenizer epoch."""
        if phase not in {"tokenizer", "recommender"}:
            raise ValueError("Unknown ETEGRec optimization phase")
        tokenize = phase == "tokenizer"
        if not tokenize and self._needs_reindex():
            raise RuntimeError("Re-index ETEGRec SIDs before a frozen recommender update")
        for module, active in ((self.tokenizer, tokenize), (self.backbone, not tokenize)):
            module.train(active).requires_grad_(active)
            module.zero_grad(set_to_none=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(tokenize):
            item_logits, reconstruction, quantizer_loss = self._item_alignment(self._item_features(targets))
        seq_logits, preference, rec = self._sequence_alignment(users, histories, targets, freeze_backbone=tokenize)
        sia = symmetric_kl_loss(seq_logits, item_logits)
        psa = _preference_semantic_loss(preference, reconstruction, torch.tensor(targets, device=self.device),
                                        self.config.psa_temperature)
        loss = (quantizer_loss if tokenize else rec) + self.config.lambda_sia * sia + self.config.lambda_psa * psa
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite ETEGRec joint alignment loss")
        loss.backward()
        optimizer.step()
        if tokenize:
            self._catalog_dirty = True
        return {"loss": loss.item(), "sia": sia.item(), "psa": psa.item()}

    def optimization_epoch(self, batches, optimizer, *, phase):
        """Only a complete recommender epoch certifies a published SID version."""
        version = self.sid_version
        total = n = 0
        for u, h, t in batches:
            stats = self.optimization_step(u, h, t, optimizer, phase=phase)
            total += stats["loss"] * len(t)
            n += len(t)
        if not n:
            raise ValueError("ETEGRec optimization epoch requires at least one transition")
        if phase == "recommender":
            if self.sid_version != version or self._needs_reindex():
                raise RuntimeError("ETEGRec SID catalog changed during a frozen recommender epoch")
            self.recommender_sid_version = version
        return total / n

    def fit_next_item_sequences(self, train_sequences, item_embeddings=None, **kwargs):
        self._require_budget()
        seqs = self.initialize(train_sequences, item_embeddings, **kwargs)
        budget = self.fit_config
        rng = np.random.default_rng(kwargs.get("seed", 13))
        tok_opt = torch.optim.AdamW(self.tokenizer.parameters(), lr=self.tokenizer_fit.lr)
        rec_opt = torch.optim.AdamW(self.backbone.parameters(), lr=budget.lr)
        self.train_losses = []
        for epoch in range(budget.epochs):
            # Do not start a new tokenizer cycle if the budget cannot also
            # train the recommender on its newly published SIDs.
            tokenizer_epoch = epoch % self.config.alternating_period == 0 and epoch + 1 < budget.epochs
            phase, optimizer = ("tokenizer", tok_opt) if tokenizer_epoch else ("recommender", rec_opt)
            batches = _next_item_batches(seqs, budget.batch_size, self.backbone_config.max_history, rng)
            self.train_losses.append(self.optimization_epoch(batches, optimizer, phase=phase))
            if tokenizer_epoch and self.reindex_catalog():
                # A shape-changing vocabulary growth invalidates the old Adam moments.
                rec_opt = torch.optim.AdamW(self.backbone.parameters(), lr=budget.lr)
        self._require_fit()
        self.backbone.eval()
        self.tokenizer.eval()
        return self.train_losses

    def save_checkpoint(self, path):
        b = self._require_fit()
        _atomic_torch_save({"model_id": self.model_id, "item_sids": self.item_sids,
                            "sid_version": self.sid_version, "recommender_sid_version": self.recommender_sid_version,
                            "tokenizer_state": self.tokenizer.state_dict(), "backbone_state": b.state_dict(),
                            "config": {"alignment": asdict(self.config), "tokenizer": asdict(self.tokenizer_config),
                                       "backbone": asdict(self.backbone_config),
                                       "tokenizer_fit": asdict(self.tokenizer_fit), "fit": asdict(self.fit_config),
                                       "collision_capacity": self._collision_capacity}}, path)

    @classmethod
    def load_checkpoint(cls, path, *, device="cpu"):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["model_id"] != cls.model_id:
            raise ValueError("Not an ETEGRec checkpoint")
        version = state.get("sid_version")
        if type(version) is not int or version < 1 or state.get("recommender_sid_version") != version:
            raise RuntimeError("ETEGRec checkpoint does not certify training on its final SID version")
        c = state["config"]
        result = cls(config=ETEGRecConfig(**c["alignment"]), tokenizer_config=RQVAEConfig(**c["tokenizer"]),
                     backbone_config=T5SIDConfig(**c["backbone"]), tokenizer_fit=NextItemFitConfig(**c["tokenizer_fit"]),
                     fit_config=NextItemFitConfig(**c["fit"]), device=device)
        result.item_sids = state["item_sids"]
        result._collision_capacity = c["collision_capacity"]
        result.tokenizer = RQVAETokenizer(result.tokenizer_config).to(device)
        result.backbone = result._make_backbone(result.item_sids, result._level_sizes(result._collision_capacity))
        result.tokenizer.load_state_dict(state["tokenizer_state"])
        result.backbone.load_state_dict(state["backbone_state"])
        result.sid_version = result.recommender_sid_version = version
        result._indexed_tokenizer_versions = result._tokenizer_versions()
        result._require_fit()
        result.tokenizer.eval()
        result.backbone.eval()
        return result
