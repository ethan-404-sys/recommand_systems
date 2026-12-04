"""User-clustered paired bootstrap (2,000 resamples), Spearman rank CI, Holm correction (Sec. 4.5)."""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def paired_user_bootstrap_ci(
    values_a: np.ndarray,
    values_b: np.ndarray | None = None,
    n_resamples: int = 2000,
    seed: int = 202602,
    ci_level: float = 0.95,
) -> dict[str, float]:
    """Paired bootstrap CI over users (each element corresponds to one user's score or difference)."""
    a = np.asarray(values_a, dtype=np.float64)
    diff = a if values_b is None else (a - np.asarray(values_b, dtype=np.float64))
    n = len(diff)
    if n == 0:
        return {"mean": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0}

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_resamples, dtype=np.float64)
    chunk = 100
    for start in range(0, n_resamples, chunk):
        end = min(n_resamples, start + chunk)
        boot_means[start:end] = diff[rng.integers(0, n, size=(end - start, n))].mean(axis=1)
    alpha = (1.0 - ci_level) / 2.0
    lo, hi = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return {
        "mean": float(diff.mean()),
        "se": float(boot_means.std(ddof=1)),
        "ci_low": float(lo),
        "ci_high": float(hi),
    }


def spearman_rank_bootstrap_ci(
    recall_matrix: np.ndarray,
    catcov_matrix: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 202602,
    ci_level: float = 0.95,
) -> dict[str, float]:
    """Bootstrap 95% CI for Spearman rho between method rankings on Recall vs. CatCov.

    Args:
        recall_matrix: shape (n_users, n_methods)
        catcov_matrix: shape (n_users, n_methods)
    """
    n_users, n_methods = recall_matrix.shape
    point_rho = float(spearmanr(recall_matrix.mean(axis=0), catcov_matrix.mean(axis=0)).statistic)

    rng = np.random.default_rng(seed)
    rhos = np.empty(n_resamples, dtype=np.float64)
    # Vectorized chunked bootstrap to keep memory tiny even for 100k+ users
    chunk = 100
    for start in range(0, n_resamples, chunk):
        end = min(n_resamples, start + chunk)
        for b in range(start, end):
            idx = rng.integers(0, n_users, size=n_users)
            r_bar = recall_matrix[idx].mean(axis=0)
            c_bar = catcov_matrix[idx].mean(axis=0)
            rhos[b] = float(spearmanr(r_bar, c_bar).statistic)

    alpha = (1.0 - ci_level) / 2.0
    lo, hi = np.quantile(rhos, [alpha, 1.0 - alpha])
    return {
        "spearman_rho": point_rho,
        "se": float(np.std(rhos, ddof=1)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_methods": int(n_methods),
        "n_users": int(n_users),
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Adjust within the full preregistered family, retaining missing p-values."""
    values = np.asarray(p_values, dtype=np.float64)
    if np.any((values < 0) | (values > 1)):
        raise ValueError("Holm requires p-values in [0, 1] or NaN")
    finite = np.flatnonzero(~np.isnan(values))
    m = len(values)
    order = finite[np.argsort(values[finite])]
    adj = np.full(m, np.nan)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * values[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj.tolist()
