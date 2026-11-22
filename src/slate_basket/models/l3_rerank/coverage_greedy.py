"""L3 Coverage-Greedy: exact greedy maximization of F(S) under conditional independence (Proposition 2)."""

from __future__ import annotations

import numpy as np


def coverage_greedy_select(
    candidate_pool: np.ndarray,
    hit_probs: np.ndarray,
    candidate_categories: np.ndarray,
    k: int = 10,
    forced_items: list[int] | None = None,
    forced_probs: np.ndarray | None = None,
    forced_categories: np.ndarray | None = None,
) -> list[int]:
    r"""Greedy selection for F(S) = E|C(S ∩ T)| under Proposition 2 conditional independence.

    At each step selects argmax_{i in A \ S} p_i * prod_{j in S, c(j) == c(i)} (1 - p_j).
    Supports optional pre-selected forced promotional items (Section 8).
    """
    n = len(candidate_pool)
    k = min(k, n)

    p = np.clip(np.asarray(hit_probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    cats = np.asarray(candidate_categories, dtype=np.int64)

    # Track P(category c still uncovered by selected slate S) = prod_{j in S, c(j)=c} (1 - p_j)
    uncovered_prob: dict[int, float] = {}
    if forced_items and forced_probs is not None and forced_categories is not None:
        for fp, fc in zip(forced_probs.tolist(), forced_categories.tolist()):
            fc_int = int(fc)
            uncovered_prob[fc_int] = uncovered_prob.get(fc_int, 1.0) * (1.0 - float(np.clip(fp, 1e-7, 1.0 - 1e-7)))

    selected_idx: list[int] = []
    available = np.ones(n, dtype=bool)
    if forced_items:
        forced_set = set(forced_items)
        for idx, it in enumerate(candidate_pool.tolist()):
            if it in forced_set:
                available[idx] = False

    n_to_pick = k - (len(forced_items) if forced_items else 0)
    n_to_pick = max(0, min(n_to_pick, int(available.sum())))

    # Vectorized per-candidate uncovered probability multiplier
    cat_mult = np.array([uncovered_prob.get(int(c), 1.0) for c in cats], dtype=np.float64)

    for _ in range(n_to_pick):
        gains = np.where(available, p * cat_mult, -1.0)
        best = int(np.argmax(gains))
        selected_idx.append(best)
        available[best] = False

        chosen_cat = cats[best]
        shrink = 1.0 - p[best]
        cat_mult[cats == chosen_cat] *= shrink

    picked = [int(candidate_pool[idx]) for idx in selected_idx]
    if forced_items:
        return list(forced_items) + picked
    return picked
