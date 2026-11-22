"""L2 DPP greedy MAP (Chen et al. 2018): fast incremental Cholesky DPP with BCT quality + embedding kernel."""

from __future__ import annotations

import numpy as np


def dpp_greedy_map_select(
    candidate_pool: np.ndarray,
    bct_scores: np.ndarray,
    norm_item_embeddings: np.ndarray,
    k: int = 10,
    theta: float = 0.7,
    eps: float = 1e-10,
) -> list[int]:
    """Fast greedy MAP inference for Determinantal Point Processes (Chen et al., NeurIPS 2018).

    Kernel L_ij = q_i * q_j * <v_i, v_j>, where q_i = exp(alpha * rel_i),
    with trade-off parameter theta in (0, 1): alpha = theta / (2 * (1 - theta)).
    """
    n = len(candidate_pool)
    k = min(k, n)

    s_min = float(bct_scores.min())
    s_max = float(bct_scores.max())
    if s_max > s_min:
        rel = (bct_scores - s_min) / (s_max - s_min)
    else:
        rel = np.ones(n, dtype=np.float64)

    alpha = theta / max(2.0 * (1.0 - theta), 1e-3)
    quality = np.exp(np.clip(alpha * rel, -20.0, 20.0)).astype(np.float64)

    emb = norm_item_embeddings[candidate_pool].astype(np.float64)
    # Gram matrix L = diag(q) * (V V^T) * diag(q)
    sim = emb @ emb.T
    kernel = (quality[:, None] * sim) * quality[None, :]

    di2s = np.copy(np.diag(kernel))
    cis = np.zeros((k, n), dtype=np.float64)
    selected: list[int] = []
    available = np.ones(n, dtype=bool)

    for step in range(k):
        scores = np.where(available, di2s, -np.inf)
        j = int(np.argmax(scores))
        if di2s[j] <= eps:
            # Degenerate numerical residual: fall back to remaining highest BCT quality
            rem = np.where(available, rel, -np.inf)
            j = int(np.argmax(rem))
            selected.append(j)
            available[j] = False
            continue

        selected.append(j)
        available[j] = False
        if step == k - 1:
            break

        dj = np.sqrt(di2s[j])
        if step == 0:
            eis = kernel[j, :] / dj
        else:
            eis = (kernel[j, :] - cis[:step, j] @ cis[:step, :]) / dj
        cis[step, :] = eis
        di2s = di2s - eis * eis

    return [int(candidate_pool[idx]) for idx in selected]
