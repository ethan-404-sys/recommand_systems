"""DIGER with cached hard SIDs and hotspot-gated soft assignment gradients."""

from collections import Counter
from dataclasses import dataclass
from math import isfinite

import numpy as np
import torch
from torch.nn import functional as F

from slate_basket.models.l4_generative.etegrec import _RQNextItemRecommender, _distance_logits
from slate_basket.models.l4_generative.tiger import _next_item_batches


@dataclass(frozen=True)
class DIGERConfig:
    lambda_vq: float = 1.0
    lambda_recon: float = 1.0
    temperature: float = 1.0
    noise_scale: float = 1.0
    frequency_power: float = 0.5
    decay_steps: float = 1000.0

    def __post_init__(self):
        if (any(not isfinite(v) or v < 0 for v in (self.lambda_vq, self.lambda_recon, self.noise_scale))
                or any(not 0 < v < float("inf") for v in (self.temperature, self.frequency_power, self.decay_steps))):
            raise ValueError("Invalid DIGER joint training configuration")


def frqud_noise_scale(frequencies, step, config: DIGERConfig):
    """Gate uncertainty to above-uniform-usage hotspots and decay it over time."""
    counts = frequencies.float()
    hotspot = counts > counts.mean(dim=-1, keepdim=True)
    relative_usage = counts / counts.amax(dim=-1, keepdim=True).clamp_min(1)
    return (config.noise_scale / (1 + step / config.decay_steps)
            * relative_usage.pow(config.frequency_power)).masked_fill(~hotspot, 0)


class DIGERRecommender(_RQNextItemRecommender):
    model_id = "diger_frqud_fixed_next"

    def __init__(self, *, config: DIGERConfig | None = None, **kwargs):
        super().__init__(**kwargs)
        self.config = config or DIGERConfig()
        self.training_step = 0

    def initialize(self, train_sequences, item_embeddings, *, item_indices=None, seed=13,
                   train_group_sizes=None, pretrained_tokenizer=None):
        self._train_counts = Counter(i for seq in train_sequences.values() for i in seq)
        self.training_step = 0
        return self._initialize(train_sequences, item_embeddings, item_indices=item_indices, seed=seed,
                                train_group_sizes=train_group_sizes, pretrained_tokenizer=pretrained_tokenizer)

    def reindex_catalog(self):
        resized = super().reindex_catalog()
        counts = torch.zeros((3, self.tokenizer_config.codebook_size), device=self.device)
        codes = torch.tensor([self.item_sids[item][:3] for item in self._train_items], device=self.device)
        events = torch.tensor([self._train_counts[item] for item in self._train_items],
                              dtype=counts.dtype, device=self.device)
        counts.scatter_add_(1, codes.T, events.expand(3, -1))
        self.code_frequencies = counts
        self._indexed_versions = self._tokenizer_versions()
        return resized

    def _require_fit(self):
        backbone = super()._require_fit()
        # A caller may have performed its own optimizer step since the last snapshot.
        if self._indexed_versions != self._tokenizer_versions():
            self.reindex_catalog()
        return backbone

    def _assign(self, features, hard_codes):
        """Use the published hard codes; perturb only hotspot rows of the soft branch."""
        tok = self.tokenizer
        residual = tok.encoder(features)
        weights, vectors, vq = [], [], []
        for level, book in enumerate(tok.codebooks):
            hard = hard_codes[:, level]
            soft_logits = _distance_logits(residual, book.weight)
            if tok.training and self.config.noise_scale:
                scale = frqud_noise_scale(self.code_frequencies[level], self.training_step, self.config)[hard]
                hot = scale > 0
                if hot.any():
                    eps = torch.finfo(soft_logits.dtype).eps
                    uniform = torch.rand_like(soft_logits[hot]).clamp(min=eps, max=1 - eps)
                    gumbel = -(-uniform.log()).log()
                    noise = torch.zeros_like(soft_logits)
                    noise[hot] = gumbel * scale[hot, None].to(soft_logits.dtype)
                    soft_logits = soft_logits + noise
            soft = (soft_logits / self.config.temperature).softmax(-1)
            w_st = F.one_hot(hard, book.num_embeddings).to(soft.dtype) + (soft - soft.detach())
            vector = w_st @ book.weight
            hard_vector = book(hard)
            if self.config.lambda_vq:
                vq.append(F.mse_loss(hard_vector, residual.detach())
                          + tok.config.beta * F.mse_loss(residual, hard_vector.detach()))
            residual = residual - vector
            weights.append(w_st)
            vectors.append(vector)
        return weights, vectors, vq

    def recommendation_loss(self, users, histories, targets):
        """Joint training loss. Setting both auxiliary weights to zero leaves only CE."""
        b, c = self.backbone, self.config
        histories = [h[-b.config.max_history:] for h in histories]
        items = sorted({*targets, *(i for h in histories for i in h)})
        features = self._item_features(items)
        hard_codes = torch.tensor([self.item_sids[i][:3] for i in items], device=self.device)
        weights, vectors, vq = self._assign(features, hard_codes)
        offsets = b.vocab.offsets
        rows = {i: j for j, i in enumerate(items)}
        encoder, row_indices = [], []
        for user, history in zip(users, histories, strict=True):
            encoder.append(b.vocab.encoder_tokens(user, history, b.config.max_history))
            row_indices.append([rows[i] for i in history])
        ids = b._padded(encoder, b.vocab.pad)
        embed = b.model.get_input_embeddings()
        inputs = embed(ids)
        # Use the same hard IDs in the forward pass; these zero-valued
        # corrections route CE into the soft assignments on the backward pass.
        history_rows = torch.tensor([r for h in row_indices for r in h], dtype=torch.long, device=self.device)
        batch_rows = torch.tensor([i for i, h in enumerate(histories) for _ in h],
                                  dtype=torch.long, device=self.device)
        positions = torch.tensor([1 + 4 * j for h in histories for j in range(len(h))],
                                 dtype=torch.long, device=self.device)
        correction = torch.zeros_like(inputs)
        size = self.tokenizer_config.codebook_size
        for level, (start, assignment) in enumerate(zip(offsets, weights)):
            delta = (assignment - assignment.detach()) @ embed.weight[start:start + size]
            correction[batch_rows, positions + level] = delta[history_rows]
        labels = b._padded([b.vocab.target_tokens(i) for i in targets], -100)
        out = b.model(inputs_embeds=inputs + correction, attention_mask=ids.ne(b.vocab.pad),
                      decoder_input_ids=b._shift(labels), use_cache=False)
        lp = out.logits.float().log_softmax(dim=-1)
        token_nll = -lp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        # The target-side bridge differentiates the full-vocabulary log-prob
        # expectation under the current soft code probabilities, including
        # for items never seen in the encoded history.
        target_rows = [rows[i] for i in targets]
        target_corrections = []
        for level, (start, assignment) in enumerate(zip(offsets, weights)):
            a = assignment[target_rows]
            target_corrections.append(((a - a.detach()) * -lp[:, level, start:start + size]).sum(-1))
        recommendation = (token_nll.sum(-1) + torch.stack(target_corrections).sum(0)).mean() / labels.shape[1]
        total = recommendation
        if c.lambda_vq:
            total = total + c.lambda_vq * torch.stack(vq).mean()
        if c.lambda_recon:
            reconstruction = self.tokenizer.decoder(torch.stack(vectors).sum(0))
            total = total + c.lambda_recon * F.mse_loss(reconstruction, features)
        return {"loss": total, "recommendation_loss": recommendation}

    def fit_next_item_sequences(self, train_sequences, item_embeddings, **kwargs):
        seqs = self.initialize(train_sequences, item_embeddings, **kwargs)
        rng = np.random.default_rng(kwargs.get("seed", 13))
        budget = self.fit_config
        tok_opt = torch.optim.AdamW(self.tokenizer.parameters(), lr=self.tokenizer_fit.lr)
        rec_opt = torch.optim.AdamW(self.backbone.parameters(), lr=budget.lr)
        self.train_losses = []
        for _ in range(budget.epochs):
            self.backbone.train()
            self.tokenizer.train()
            total = n = 0
            for u, h, t in _next_item_batches(seqs, budget.batch_size, self.backbone_config.max_history, rng):
                tok_opt.zero_grad(set_to_none=True)
                rec_opt.zero_grad(set_to_none=True)
                loss = self.recommendation_loss(u, h, t)["loss"]
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite DIGER recommendation loss")
                loss.backward()
                tok_opt.step()
                rec_opt.step()
                self.training_step += 1
                total += loss.item() * len(t)
                n += len(t)
            if self.reindex_catalog():
                rec_opt = torch.optim.AdamW(self.backbone.parameters(), lr=budget.lr)
            self.train_losses.append(total / n)
        self.backbone.eval()
        self.tokenizer.eval()
        return self.train_losses
