"""LETTER: residual tokenization with collaborative and codebook contrastive losses."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from slate_basket.models.tokenizers.rq_vae import RQVAEConfig, RQVAETokenizer


def _minimum_cost_slot_assignment(cost):
    """Square Hungarian assignment, using NumPy reduced-cost augmenting paths."""
    n = len(cost)
    u, v = np.zeros(n + 1), np.zeros(n + 1)
    match, path = np.zeros(n + 1, dtype=int), np.zeros(n + 1, dtype=int)
    for row in range(1, n + 1):
        match[0] = row
        col = 0
        unused = np.ones(n + 1, dtype=bool)
        best = np.full(n + 1, np.inf)
        while True:
            unused[col] = False
            available = np.flatnonzero(unused)
            reduced = cost[match[col] - 1, available - 1] - u[match[col]] - v[available]
            improves = reduced < best[available]
            best[available[improves]] = reduced[improves]
            path[available[improves]] = col
            next_col = available[np.argmin(best[available])]
            delta = best[next_col]
            u[match[~unused]] += delta
            v[~unused] -= delta
            best[available] -= delta
            col = next_col
            if not match[col]:
                break
        while col:
            prev = path[col]
            match[col] = match[prev]
            col = prev
    assignment = np.empty(n, dtype=int)
    assignment[match[1:] - 1] = np.arange(n)
    return assignment


def balanced_kmeans(vectors, n_clusters: int, *, seed: int = 13, max_iter: int = 15) -> np.ndarray:
    """Lloyd iterations with exact balanced assignment to expanded cluster slots."""
    x = np.asarray(vectors, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all() or not 2 <= n_clusters <= len(x) // 2 or max_iter < 1:
        raise ValueError("Balanced clustering needs at least two clusters and two codes per cluster")
    centers = x[np.random.default_rng(seed).choice(len(x), n_clusters, replace=False)]
    sizes = np.full(n_clusters, len(x) // n_clusters)
    sizes[:len(x) % n_clusters] += 1
    slots = np.repeat(np.arange(n_clusters), sizes)
    previous = None
    for _ in range(max_iter):
        dist = np.square(x[:, None, :] - centers[None, :, :]).sum(axis=2)
        assignments = slots[_minimum_cost_slot_assignment(dist[:, slots])]
        if np.array_equal(previous, assignments):
            break
        previous = assignments
        centers = np.stack([x[assignments == j].mean(axis=0) for j in range(n_clusters)])
    return assignments


@dataclass(frozen=True)
class LETTERConfig(RQVAEConfig):
    n_levels: int = 4
    teacher_dim: int = 32
    n_clusters: int = 10
    cf_temperature: float = 0.1
    div_temperature: float = 0.1
    cf_weight: float = 1.0
    div_weight: float = 1.0
    cluster_seed: int = 13

    def __post_init__(self):
        super().__post_init__()
        params = (self.cf_temperature, self.div_temperature, self.cf_weight, self.div_weight)
        if (self.n_levels != 4 or self.teacher_dim < 1 or not 2 <= self.n_clusters <= self.codebook_size // 2
                or not np.isfinite(params).all() or min(params[:2]) <= 0 or min(params[2:]) < 0):
            raise ValueError("Invalid LETTER configuration (requires four learnable levels and balanced clusters)")


class LETTERTokenizer(RQVAETokenizer):
    def __init__(self, config: LETTERConfig):
        super().__init__(config)
        self.cf_projection = (nn.Identity() if config.latent_dim == config.teacher_dim
                              else nn.Linear(config.latent_dim, config.teacher_dim, bias=False))

    def cluster_codebooks(self) -> tuple[torch.Tensor, ...]:
        return tuple(torch.as_tensor(
            balanced_kmeans(book.weight.detach().cpu().numpy(), self.config.n_clusters,
                            seed=self.config.cluster_seed + i), device=book.weight.device
        ) for i, book in enumerate(self.codebooks))

    def _validate_teacher(self, teacher, n_rows):
        if (not isinstance(teacher, torch.Tensor) or teacher.requires_grad
                or teacher.shape != (n_rows, self.config.teacher_dim)):
            raise ValueError("LETTER expects row-aligned, frozen (requires_grad=False) SASRec item embeddings")
        if n_rows < 2 or not torch.isfinite(teacher).all():
            raise ValueError("InfoNCE requires at least two finite aligned items")

    def collaborative_loss(self, z, q, teacher_embeddings):
        self._validate_teacher(teacher_embeddings, len(z))
        # The forward value is q, while CF gradients reach both the active codes
        # and the encoder through the straight-through assignment surrogate.
        student = F.normalize(self.cf_projection(q + (z - z.detach())), dim=-1)
        teacher = F.normalize(teacher_embeddings.to(student), dim=-1)
        logits = student @ teacher.T / self.config.cf_temperature
        return F.cross_entropy(logits, torch.arange(len(z), device=z.device))

    def diversity_loss(self, codes, assignments=None, *, generator=None):
        """Each observed quantizer code anchors one sampled cluster contrast."""
        assignments = self.cluster_codebooks() if assignments is None else assignments
        if codes.ndim != 2 or codes.shape[1] != len(self.codebooks) or not len(codes):
            raise ValueError("LETTER diversity requires the nonempty batch's selected codes")
        losses = []
        for book, labels, anchors in zip(self.codebooks, assignments, codes.T, strict=True):
            v = F.normalize(book.weight, dim=-1)
            idx = torch.arange(len(v), device=v.device)
            same_cluster = labels[anchors, None].eq(labels[None, :])
            positive = same_cluster & anchors[:, None].ne(idx)
            if not positive.any(dim=1).all() or same_cluster.all(dim=1).any():
                raise ValueError("Each LETTER code requires positives and negatives")
            # One uniform same-cluster draw per actual sample and level.
            sampled = torch.multinomial(positive.float(), 1, generator=generator).squeeze(1)
            allowed = ~same_cluster | idx.eq(sampled[:, None])
            logits = v[anchors] @ v.T / self.config.div_temperature
            losses.append(F.cross_entropy(logits.masked_fill(~allowed, -torch.inf), sampled))
        return torch.stack(losses).mean()

    def forward(self, x, teacher_embeddings, *, assignments=None, generator=None):
        out = super().forward(x)
        cf = self.collaborative_loss(out["z"], out["quantized"], teacher_embeddings)
        div = self.diversity_loss(out["codes"], assignments, generator=generator)
        return {**out, "cf_loss": cf, "diversity_loss": div,
                "loss": out["loss"] + self.config.cf_weight * cf + self.config.div_weight * div}

    def fit(self, x, *, teacher_embeddings, batch_size=256, seed=13, **kwargs):
        self._validate_teacher(teacher_embeddings, len(x))
        if batch_size < 2:
            raise ValueError("LETTER requires at least two items per training batch")
        generator = torch.Generator(device=next(self.parameters()).device).manual_seed(seed)
        return super().fit(x, batch_size=batch_size, seed=seed, teacher_embeddings=teacher_embeddings,
                           generator=generator, **kwargs)

    def _epoch_context(self, *, teacher_embeddings, generator):
        return teacher_embeddings, self.cluster_codebooks(), generator

    def _batch_loss(self, batch, indices, context):
        teacher, assignments, generator = context
        if len(batch) == 1:
            # A singleton has no contrastive negatives, but still trains
            # reconstruction, quantization and the codebook-only objective.
            out = super().forward(batch)
            return out["loss"] + self.config.div_weight * self.diversity_loss(
                out["codes"], assignments, generator=generator)
        return self(batch, teacher[indices.to(teacher.device)], assignments=assignments, generator=generator)["loss"]
