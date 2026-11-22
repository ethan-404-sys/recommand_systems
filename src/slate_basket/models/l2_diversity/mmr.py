"""L2 MMR (Carbonell & Goldstein 1998): generic diversity re-ranking of BCT scores."""

from __future__ import annotations

import numpy as np


def mmr_select(
    candidate_pool: np.ndarray,
    bct_scores: np.ndarray,
    norm_item_embeddings: np.ndarray,
    k: int = 10,
    lam: float = 0.7,
) -> list[int]:
    """Select k items via Maximal Marginal Relevance using BCT scores & L2-normalized item embeddings."""
    n = len(candidate_pool)
    k = min(k, n)
    # Min-max normalize BCT scores within pool to [0, 1] so lambda is scale-consistent
    s_min = float(bct_scores.min())
    s_max = float(bct_scores.max())
    if s_max > s_min:
        rel = (bct_scores - s_min) / (s_max - s_min)
    else:
        rel = np.ones(n, dtype=np.float32)

    emb = norm_item_embeddings[candidate_pool]               # (N, d)
    sim_mat = emb @ emb.T                                    # (N, N) cosine similarity in [-1, 1]

    selected_idx: list[int] = []
    available = np.ones(n, dtype=bool)
    max_sim = np.full(n, -1.0, dtype=np.float32)

    # First item maximizes relevance
    first = int(np.argmax(rel))
    selected_idx.append(first)
    available[first] = False
    max_sim = np.maximum(max_sim, sim_mat[:, first])

    for _ in range(1, k):
        mmr_val = lam * rel - (1.0 - lam) * max_sim
        mmr_val[~available] = -1e9
        nxt = int(np.argmax(mmr_val))
        selected_idx.append(nxt)
        available[nxt] = False
        max_sim = np.maximum(max_sim, sim_mat[:, nxt])

    return [int(candidate_pool[idx]) for idx in selected_idx]
