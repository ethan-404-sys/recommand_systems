"""Study 3 shared-predictor selectors over samples of the in-pool missing set."""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np

Categories = Sequence[int] | Mapping[int, int]


def _sample_hits(
    candidate_pool: Sequence[int], samples: Sequence[Iterable[int]], k: int,
) -> tuple[list[int], np.ndarray]:
    pool = [int(item) for item in candidate_pool]
    positions = {item: i for i, item in enumerate(pool)}
    if len(positions) != len(pool) or not 0 <= k <= len(pool):
        raise ValueError("candidate_pool must be unique and contain at least k items (k >= 0)")
    # Boolean incidence counts each item at most once per sample; out-of-pool
    # items cannot contribute, and empty draws count in the denominator.
    hits = np.zeros((len(pool), len(samples)), dtype=bool)
    for j, sample in enumerate(samples):
        for item in sample:
            i = positions.get(item)
            if i is not None:
                hits[i, j] = True
    return pool, hits


def _category_indices(pool: list[int], categories: Categories) -> np.ndarray:
    cats = [categories[item] for item in pool] if isinstance(categories, Mapping) else categories
    if len(cats) != len(pool):
        raise ValueError("candidate_categories must align with candidate_pool")
    return np.unique(cats, return_inverse=True)[1]


def ar_marginal_topk_select(
    candidate_pool: Sequence[int], samples: Sequence[Iterable[int]], k: int = 10,
) -> list[int]:
    """Select by empirical hit frequency, breaking ties by candidate-pool order."""
    pool, hits = _sample_hits(candidate_pool, samples, k)
    order = np.argsort(-hits.sum(axis=1), kind="stable")
    return [pool[i] for i in order[:k]]


def ar_marginal_coverage_select(
    candidate_pool: Sequence[int], candidate_categories: Categories,
    samples: Sequence[Iterable[int]], k: int = 10,
) -> list[int]:
    """Use sample marginals in Proposition 2's independence coverage objective."""
    pool, hits = _sample_hits(candidate_pool, samples, k)
    cats = _category_indices(pool, candidate_categories)
    probs = hits.sum(axis=1) / max(1, hits.shape[1])
    uncovered = np.ones(len(pool), dtype=np.float64)
    available = np.ones(len(pool), dtype=bool)
    selected: list[int] = []
    for _ in range(k):
        best = int(np.argmax(np.where(available, probs * uncovered[cats], -1.0)))
        selected.append(pool[best])
        available[best] = False
        uncovered[cats[best]] *= 1.0 - probs[best]
    return selected


def ar_joint_coverage_select(
    candidate_pool: Sequence[int], candidate_categories: Categories,
    samples: Sequence[Iterable[int]], k: int = 10, max_swap_passes: int = 2,
) -> list[int]:
    """Greedily maximize empirical covered-category count, then improve by 1-for-1 swaps.

    `covered[c, j]` counts selected hits in category c for draw j. We use
    unnormalized integer gains because every slate has the same sample denominator.
    """
    if max_swap_passes < 0:
        raise ValueError("max_swap_passes must be nonnegative")
    pool, hits = _sample_hits(candidate_pool, samples, k)
    cats = _category_indices(pool, candidate_categories)
    if not k:
        return []
    covered = np.zeros((int(cats.max()) + 1, hits.shape[1]), dtype=np.int32)
    available = np.ones(len(pool), dtype=bool)
    selected: list[int] = []

    def gains() -> np.ndarray:
        return np.count_nonzero(hits & (covered[cats] == 0), axis=1)

    for _ in range(k):
        best = int(np.argmax(np.where(available, gains(), -1)))
        selected.append(best)
        covered[cats[best]] += hits[best]
        available[best] = False

    for _ in range(max_swap_passes):
        improved = False
        for pos, old in enumerate(selected):
            covered[cats[old]] -= hits[old]
            loss = np.count_nonzero(hits[old] & (covered[cats[old]] == 0))
            replacements = np.where(available, gains(), -1)
            best = int(np.argmax(replacements))
            if replacements[best] > loss:
                selected[pos] = best
                available[old] = True
                available[best] = False
                improved = True
            else:
                best = old
            covered[cats[best]] += hits[best]
        if not improved:
            break
    return [pool[i] for i in selected]
