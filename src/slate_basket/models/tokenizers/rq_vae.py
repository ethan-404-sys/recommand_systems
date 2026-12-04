"""Residual vector quantization for Stage C, with deterministic SID collisions."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from operator import index

import numpy as np
import torch
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F


def disambiguate_codes(codes, item_indices) -> dict[int, tuple[int, ...]]:
    """Append the within-code rank (zero for singletons), independent of row order."""
    items = [index(item) for item in item_indices]
    if len(codes) != len(items) or len(set(items)) != len(items):
        raise ValueError("Codes must align to unique item indices")
    counts = defaultdict(int)
    result = {}
    for pos in sorted(range(len(items)), key=items.__getitem__):
        prefix = tuple(index(c) for c in codes[pos])
        result[items[pos]] = (*prefix, counts[prefix])
        counts[prefix] += 1
    return result


def code_usage(codes) -> list[int]:
    return [len(Counter(level)) for level in np.asarray(codes).T.tolist()]


@dataclass(frozen=True)
class RQVAEConfig:
    input_dim: int
    n_levels: int = 3
    codebook_size: int = 256
    latent_dim: int = 32
    hidden_dims: tuple[int, ...] = (256, 128)
    beta: float = 0.25

    def __post_init__(self):
        if (not 1 <= self.n_levels <= 4
                or min(self.input_dim, self.codebook_size, self.latent_dim, *self.hidden_dims) < 1
                or not np.isfinite(self.beta) or self.beta < 0):
            raise ValueError("Invalid residual quantizer configuration")


def _mlp(dims):
    layers = []
    for i, (a, b) in enumerate(zip(dims, dims[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(dims) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def _nearest(residual, weight):
    # Squared Euclidean argmin without materializing batch x codebook x dimension.
    return (weight.square().sum(dim=-1) - 2 * residual @ weight.T).argmin(dim=-1)


class RQVAETokenizer(nn.Module):
    def __init__(self, config: RQVAEConfig):
        super().__init__()
        self.config = config
        self.encoder = _mlp((config.input_dim, *config.hidden_dims, config.latent_dim))
        self.decoder = _mlp((config.latent_dim, *reversed(config.hidden_dims), config.input_dim))
        self.codebooks = nn.ModuleList(
            nn.Embedding(config.codebook_size, config.latent_dim) for _ in range(config.n_levels)
        )
        for book in self.codebooks:
            nn.init.uniform_(book.weight, -1 / config.codebook_size, 1 / config.codebook_size)

    def quantize(self, z):
        residual, quantized = z, torch.zeros_like(z)
        indices, losses = [], []
        for book in self.codebooks:
            idx = _nearest(residual.detach(), book.weight.detach())
            vector = book(idx)
            losses.append(F.mse_loss(vector, residual.detach())
                          + self.config.beta * F.mse_loss(residual, vector.detach()))
            indices.append(idx)
            quantized = quantized + vector
            residual = residual - vector.detach()
        return quantized, torch.stack(indices, dim=-1), torch.stack(losses).mean()

    def forward(self, x):
        z = self.encoder(x)
        q, codes, vq_loss = self.quantize(z)
        rec = self.decoder(q.detach() + (z - z.detach()))
        recon_loss = F.mse_loss(rec, x)
        return {"loss": recon_loss + vq_loss, "reconstruction_loss": recon_loss,
                "quantization_loss": vq_loss, "reconstruction": rec, "codes": codes,
                "z": z, "quantized": q}

    @torch.no_grad()
    def _encode_codes(self, x, batch_size):
        device = next(self.parameters()).device
        for batch in torch.as_tensor(x, dtype=torch.float32).split(batch_size):
            z = self.encoder(batch.to(device))
            yield self.quantize(z)[:2]

    def reconstruct(self, x, *, batch_size: int = 1024):
        """Return continuous input-space reconstructions (tensor on the model device)."""
        with torch.no_grad():
            return torch.cat([self.decoder(q) for q, _ in self._encode_codes(x, batch_size)])

    def encode(self, x, *, batch_size: int = 1024) -> np.ndarray:
        return torch.cat([codes.cpu() for _, codes in self._encode_codes(x, batch_size)]).numpy()

    def item_sids(self, x, item_indices) -> dict[int, tuple[int, ...]]:
        return disambiguate_codes(self.encode(x), item_indices)

    @torch.no_grad()
    def initialize_codebooks(self, x, *, seed: int = 13, max_items: int = 20_000):
        """Initialize learned residual codebooks on train features via nested K-means."""
        data = torch.as_tensor(x, dtype=torch.float32)
        if min(len(data), max_items) < self.config.codebook_size:
            raise ValueError("K-means initialization needs at least codebook_size training items")
        if len(data) > max_items:
            ids = np.random.default_rng(seed).choice(len(data), max_items, replace=False)
            data = data[ids]
        device = next(self.parameters()).device
        residual = torch.cat([self.encoder(part.to(device)).cpu() for part in data.split(1024)])
        with threadpool_limits(limits=1):
            for level, book in enumerate(self.codebooks):
                fitted = KMeans(n_clusters=self.config.codebook_size, n_init=3, random_state=seed + level)
                assignments = fitted.fit_predict(residual.numpy())
                centers = torch.as_tensor(fitted.cluster_centers_, dtype=residual.dtype)
                book.weight.copy_(centers)
                residual -= centers[assignments]

    def fit(self, x, *, epochs: int = 20, lr: float = 1e-3, batch_size: int = 256,
            seed: int = 13, **loss_kwargs) -> list[float]:
        features = torch.as_tensor(x, dtype=torch.float32).detach().cpu()
        if (epochs < 1 or batch_size < 1 or features.ndim != 2 or not len(features)
                or features.shape[1] != self.config.input_dim or not torch.isfinite(features).all()):
            raise ValueError("RQ-VAE requires finite, nonempty item features and positive training budget")
        device = next(self.parameters()).device
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        rng = torch.Generator().manual_seed(seed)
        history = []
        self.train()
        for _ in range(epochs):
            context = self._epoch_context(**loss_kwargs)
            total = 0.0
            for idx in torch.randperm(len(features), generator=rng).split(batch_size):
                opt.zero_grad(set_to_none=True)
                batch = features[idx].to(device)
                loss = self._batch_loss(batch, idx, context)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite RQ-VAE training loss")
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            history.append(total / len(features))
        self.eval()
        return history

    def _epoch_context(self, **kwargs):
        if kwargs:
            raise TypeError(f"Unexpected RQ-VAE training parameters: {tuple(kwargs)}")
        return None

    def _batch_loss(self, batch, indices, context):
        return self(batch)["loss"]


class RQKMeansTokenizer:
    """Greedy nested residual K-means; zero is a reserved no-correction centroid.

    Including zero ensures that adding a level can never increase the residual
    error. The remaining codebook slots are fitted with sklearn KMeans.
    """

    def __init__(self, n_levels: int = 3, codebook_size: int = 256, *, seed: int = 13):
        if not 1 <= n_levels <= 4 or codebook_size < 2:
            raise ValueError("RQ-KMeans requires 1–4 levels and at least two code slots")
        self.n_levels, self.codebook_size, self.seed = n_levels, codebook_size, seed
        self.codebooks_: list[np.ndarray] = []
        self.training_mse_: list[float] = []

    @staticmethod
    def _matrix(x):
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or not all(arr.shape) or not np.isfinite(arr).all():
            raise ValueError("RQ-KMeans requires a finite nonempty feature matrix")
        return arr

    @staticmethod
    def _step(residual, book, *, batch_size=4096):
        # Select the offset minimizing ||r-c||²-||r||². Zero is index 0
        # (and wins exact ties), so there is always a non-increasing option.
        norm = np.square(book).sum(axis=1)
        codes = np.concatenate([
            (norm - 2 * residual[i:i + batch_size] @ book.T).argmin(axis=1)
            for i in range(0, len(residual), batch_size)
        ])
        updated = residual - book[codes]
        # Resolve cancellation at exact/near ties using actual residual error.
        worse = np.square(updated).sum(axis=1) > np.square(residual).sum(axis=1)
        updated[worse], codes[worse] = residual[worse], 0
        return codes, updated

    def fit(self, x):
        residual = self._matrix(x).copy()
        if len(residual) < self.codebook_size - 1:
            raise ValueError("Fewer training items than requested learned RQ-KMeans centroids")
        books, history = [], []
        with threadpool_limits(limits=1):
            for level in range(self.n_levels):
                km = KMeans(n_clusters=self.codebook_size - 1, n_init=3, random_state=self.seed + level)
                km.fit(residual)
                book = np.vstack([np.zeros(residual.shape[1]), km.cluster_centers_])
                _, residual = self._step(residual, book)
                books.append(book)
                history.append(float(np.square(residual).mean()))
        self.codebooks_, self.training_mse_ = books, history
        return self

    def transform(self, x, *, n_levels: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        data = self._matrix(x)
        levels = self.n_levels if n_levels is None else n_levels
        if not 1 <= levels <= len(self.codebooks_) or data.shape[1] != self.codebooks_[0].shape[1]:
            raise ValueError("Use a fitted compatible residual codebook and a valid level count")
        residual, codes = data, []
        with threadpool_limits(limits=1):
            for book in self.codebooks_[:levels]:
                c, residual = self._step(residual, book)
                codes.append(c)
        return np.stack(codes, axis=1), data - residual

    def encode(self, x):
        return self.transform(x)[0]

    def reconstruct(self, x, *, n_levels=None):
        return self.transform(x, n_levels=n_levels)[1]

    def item_sids(self, x, item_indices):
        return disambiguate_codes(self.encode(x), item_indices)
