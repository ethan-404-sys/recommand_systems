"""Frozen shared candidate pool A (N=200/500) blending personal freq, co-purchase, and optional BCT scores."""

from __future__ import annotations

from typing import Mapping, Sequence
import numpy as np
from scipy import sparse

from slate_basket.data.statistics import TrainingStatistics


def _normalize_scores(scores: np.ndarray) -> np.ndarray:
    """Min-max normalize positive scores into [0, 1] for scale-free blending."""
    if scores.size == 0:
        return scores
    mx = float(scores.max())
    if mx <= 0.0:
        return np.zeros_like(scores, dtype=np.float32)
    return (scores / mx).astype(np.float32)


def build_candidate_pool_for_order(
    user_hist_freq: Mapping[int, int],
    observed_items: Sequence[int],
    stats: TrainingStatistics,
    top_popular_items: np.ndarray,
    pool_size: int = 200,
    bct_top_items: np.ndarray | None = None,
    bct_top_scores: np.ndarray | None = None,
    weights: tuple[float, float, float] = (0.45, 0.30, 0.25),
) -> list[int]:
    """Propose a shared candidate pool A of size `pool_size`, strictly excluding observed items O.

    Blends:
      1) Personal frequency from user history H (log1p-scaled)
      2) Training-period item-to-item co-purchase with observed basket O (sum of normalized PMI/counts)
      3) Optional BCT top-catalog scores (omitted in no-BCT sensitivity pool)
    Backfills with globally popular training items if fewer than `pool_size` candidates have positive scores.
    """
    obs_set = set(int(x) for x in observed_items)
    w_freq, w_cooc, w_bct = weights
    if bct_top_items is None:
        # Re-normalize remaining two weights when BCT is excluded
        denom = w_freq + w_cooc
        w_freq, w_cooc, w_bct = w_freq / denom, w_cooc / denom, 0.0

    cand_scores: dict[int, float] = {}

    # 1. Personal frequency component
    if user_hist_freq:
        max_f = max(user_hist_freq.values())
        denom_f = float(np.log1p(max_f)) if max_f > 0 else 1.0
        for it, cnt in user_hist_freq.items():
            if it in obs_set:
                continue
            cand_scores[it] = cand_scores.get(it, 0.0) + w_freq * (float(np.log1p(cnt)) / denom_f)

    # 2. Item-to-item co-purchase component from frozen train_cooc matrix
    valid_obs = [int(x) for x in observed_items if 0 <= int(x) < stats.n_items]
    if valid_obs and w_cooc > 0.0:
        # Sum sparse rows for observed items -> fast C-level sparse op
        cooc_row = stats.cooc_matrix[valid_obs].sum(axis=0)
        # Convert 1 x V matrix to nonzero indices & values
        if sparse.issparse(cooc_row):
            coo = cooc_row.tocoo()
            idxs = coo.col
            vals = coo.data.astype(np.float32)
        else:
            arr = np.asarray(cooc_row).ravel().astype(np.float32)
            idxs = np.flatnonzero(arr > 0)
            vals = arr[idxs]

        if len(idxs) > 0:
            # Normalize by sqrt(item_count) to dampen pure popularity bias in co-occurrence
            item_cnts = np.maximum(stats.item_order_counts[idxs], 1).astype(np.float32)
            adj = vals / np.sqrt(item_cnts)
            # Keep top 4 * pool_size co-purchase candidates for speed
            limit = min(len(idxs), pool_size * 4)
            if len(idxs) > limit:
                top_local = np.argpartition(adj, -limit)[-limit:]
                idxs = idxs[top_local]
                adj = adj[top_local]
            norm_adj = _normalize_scores(adj)
            for it, sc in zip(idxs.tolist(), norm_adj.tolist()):
                if it in obs_set:
                    continue
                cand_scores[it] = cand_scores.get(it, 0.0) + w_cooc * sc

    # 3. Optional BCT score component
    if bct_top_items is not None and bct_top_scores is not None and w_bct > 0.0:
        # Shift logits to positive [0, 1] range over top candidates
        s_min = float(bct_top_scores.min())
        shifted = bct_top_scores - s_min
        norm_bct = _normalize_scores(shifted)
        for it, sc in zip(bct_top_items.tolist(), norm_bct.tolist()):
            if it in obs_set:
                continue
            cand_scores[it] = cand_scores.get(it, 0.0) + w_bct * sc

    # Rank candidates by blended score, break ties deterministically by global training popularity then item_idx
    ranked = sorted(
        cand_scores.items(),
        key=lambda kv: (-kv[1], -int(stats.item_order_counts[kv[0]]), kv[0]),
    )
    pool = [it for it, _ in ranked[:pool_size]]

    # Backfill with globally popular training items (excluding O and already selected)
    if len(pool) < pool_size:
        pool_set = set(pool)
        for pop_it in top_popular_items.tolist():
            if pop_it in obs_set or pop_it in pool_set:
                continue
            pool.append(int(pop_it))
            pool_set.add(int(pop_it))
            if len(pool) >= pool_size:
                break

    return pool[:pool_size]
