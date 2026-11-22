"""L3 Pairwise-Greedy: heuristic relational set rule multiplying p_i by clipped lift^gamma (Appendix B)."""

from __future__ import annotations

import numpy as np

from slate_basket.data.statistics import TrainingStatistics


def pairwise_greedy_select(
    candidate_pool: np.ndarray,
    hit_probs: np.ndarray,
    candidate_categories: np.ndarray,
    stats: TrainingStatistics,
    k: int = 10,
    gamma: float = 0.25,
    clip_low: float = 0.5,
    clip_high: float = 4.0,
) -> list[int]:
    """Pairwise-Greedy (Table 3 & Appendix B).

    Starts from Coverage-Greedy marginal gain p_i * P(c(i) uncovered) and multiplies by
    prod_{j in S} clip(lift(i, j), [0.5, 4.0])^gamma using training-period co-purchase statistics.
    """
    n = len(candidate_pool)
    k = min(k, n)
    pool = np.asarray(candidate_pool, dtype=np.int32)
    p = np.clip(np.asarray(hit_probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    cats = np.asarray(candidate_categories, dtype=np.int64)

    # Extract dense N x N submatrix of co-occurrence counts for this candidate pool (N=200 -> tiny!)
    sub_cooc = stats.cooc_matrix[pool][:, pool].toarray().astype(np.float64)
    counts = np.maximum(stats.item_order_counts[pool].astype(np.float64), 1.0)
    denom = counts[:, None] * counts[None, :]
    lift_mat = (sub_cooc * float(stats.n_train_orders)) / denom
    # Missing co-occurrence defaults to clip_low; clip to [0.5, 4.0]
    lift_mat = np.clip(lift_mat, clip_low, clip_high)
    log_lift_mat = np.log(lift_mat)

    selected_idx: list[int] = []
    available = np.ones(n, dtype=bool)
    cat_mult = np.ones(n, dtype=np.float64)
    cum_log_lift = np.zeros(n, dtype=np.float64)

    for _ in range(k):
        # Average log-lift across selected items keeps exponent bounded as |S| grows
        n_sel = len(selected_idx)
        rel_mult = np.exp(gamma * (cum_log_lift / max(1, n_sel))) if n_sel > 0 else 1.0
        gains = np.where(available, p * cat_mult * rel_mult, -1.0)
        best = int(np.argmax(gains))
        selected_idx.append(best)
        available[best] = False

        chosen_cat = cats[best]
        cat_mult[cats == chosen_cat] *= (1.0 - p[best])
        cum_log_lift += log_lift_mat[:, best]

    return [int(pool[idx]) for idx in selected_idx]
