"""L0 TIFU-KNN (Hu et al. 2020): time-decayed personalized frequency + KNN with O appended."""

from __future__ import annotations

import time
from typing import Sequence
import numpy as np
import pandas as pd
from scipy import sparse

from slate_basket.data.statistics import TrainingStatistics
from slate_basket.models.base import BasketInstance, SlateRecommender, SlateRecord


class TIFUKNNRecommender(SlateRecommender):
    """TIFU-KNN adapted to the shared-pool basket-completion protocol (Table 3).

    Computes time-decayed group-aggregated user vectors P_u on historical orders,
    appends observed items O as the most recent basket signal before cosine neighbor search,
    and combines personal vector with k-nearest-neighbor mean vector: alpha * P_u + (1 - alpha) * N_u.
    """

    name = "TIFU-KNN"
    level = "L0"
    prefix_consistent = True

    def __init__(
        self,
        stats: TrainingStatistics,
        n_items: int,
        group_size: int = 7,
        within_decay: float = 0.9,
        group_decay: float = 0.7,
        alpha: float = 0.7,
        k_neighbors: int = 100,
        obs_weight: float = 1.0,
    ) -> None:
        self.stats = stats
        self.n_items = n_items
        self.group_size = group_size
        self.within_decay = within_decay
        self.group_decay = group_decay
        self.alpha = alpha
        self.k_neighbors = k_neighbors
        self.obs_weight = obs_weight

        self.user_to_row: dict[str, int] = {}
        self.user_matrix_raw: sparse.csr_matrix | None = None
        self.user_matrix_norm: sparse.csr_matrix | None = None

    def _compute_user_vec(self, baskets: Sequence[Sequence[int]]) -> dict[int, float]:
        """Time-decayed group aggregation following Hu et al. (2020)."""
        n_b = len(baskets)
        if n_b == 0:
            return {}
        # Partition chronological baskets into groups of size `group_size` from most recent backward
        m_groups = max(1, int(np.ceil(n_b / self.group_size)))
        vec: dict[int, float] = {}
        for g_idx in range(m_groups):
            # g_idx = 0 is the most recent group
            end = n_b - g_idx * self.group_size
            start = max(0, end - self.group_size)
            group_baskets = baskets[start:end]
            g_len = len(group_baskets)
            g_weight = (self.group_decay ** g_idx) / max(1, g_len)
            for pos_in_group, basket in enumerate(group_baskets):
                # Most recent basket in group has largest weight
                dist_from_end = (g_len - 1) - pos_in_group
                b_weight = g_weight * (self.within_decay ** dist_from_end)
                for it in basket:
                    vec[it] = vec.get(it, 0.0) + b_weight
        return vec

    def fit(self, train_data: pd.DataFrame, val_data=None, seed: int = 13) -> None:
        """Build user representation matrix strictly from allowed history orders."""
        # Expect train_data sorted by (user_id, order_seq) with column 'items'
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        self.user_to_row = {}

        u_idx = 0
        for user_id, grp in train_data.groupby("user_id", sort=False):
            baskets = grp["items"].tolist()
            vec = self._compute_user_vec(baskets)
            self.user_to_row[str(user_id)] = u_idx
            for it, w in vec.items():
                rows.append(u_idx)
                cols.append(int(it))
                vals.append(float(w))
            u_idx += 1

        mat = sparse.csr_matrix((vals, (rows, cols)), shape=(u_idx, self.n_items), dtype=np.float32)
        self.user_matrix_raw = mat

        # Row-L2 normalize for cosine similarity neighbor search
        norms = np.sqrt(np.asarray(mat.multiply(mat).sum(axis=1)).ravel())
        norms[norms == 0.0] = 1.0
        inv_norms = sparse.diags(1.0 / norms)
        self.user_matrix_norm = (inv_norms @ mat).tocsr()

    def recommend_slate(self, instance: BasketInstance, k: int = 10) -> SlateRecord:
        t0 = time.perf_counter()
        assert self.user_matrix_raw is not None and self.user_matrix_norm is not None

        pool = np.asarray(instance.candidate_pool, dtype=np.int32)
        u_row = self.user_to_row.get(instance.user_id)

        # Build query vector: P_u + obs_weight * indicator(O)
        if u_row is not None:
            base_row = self.user_matrix_raw.getrow(u_row)
            q_dict = dict(zip(base_row.indices.tolist(), base_row.data.tolist()))
        else:
            q_dict = {}

        for it in instance.observed_items:
            q_dict[it] = q_dict.get(it, 0.0) + self.obs_weight

        q_cols = np.fromiter(q_dict.keys(), dtype=np.int32)
        q_vals = np.fromiter(q_dict.values(), dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vals))
        if q_norm > 0.0:
            q_vec_norm = sparse.csr_matrix(
                (q_vals / q_norm, (np.zeros_like(q_cols), q_cols)),
                shape=(1, self.n_items),
                dtype=np.float32,
            )
            sims = (self.user_matrix_norm @ q_vec_norm.T).toarray().ravel()
            if u_row is not None:
                sims[u_row] = -1.0  # exclude self
            k_nn = min(self.k_neighbors, len(sims) - 1)
            if k_nn > 0:
                nn_idx = np.argpartition(sims, -k_nn)[-k_nn:]
                nn_weights = np.maximum(sims[nn_idx], 0.0)
                w_sum = float(nn_weights.sum())
                if w_sum > 0.0:
                    # Gather neighbor scores ONLY on the candidate pool columns (fast!)
                    nn_pool = self.user_matrix_raw[nn_idx][:, pool].toarray()
                    nbr_scores = (nn_weights @ nn_pool) / w_sum
                else:
                    nbr_scores = np.zeros(len(pool), dtype=np.float32)
            else:
                nbr_scores = np.zeros(len(pool), dtype=np.float32)
        else:
            nbr_scores = np.zeros(len(pool), dtype=np.float32)

        personal_scores = np.array([q_dict.get(int(it), 0.0) for it in pool], dtype=np.float32)
        blended = self.alpha * personal_scores + (1.0 - self.alpha) * nbr_scores

        # Tie-break by global training popularity
        pop_tie = self.stats.item_order_counts[pool]
        order = np.lexsort((pool, -pop_tie, -blended))
        slate = [int(pool[idx]) for idx in order[:k]]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return SlateRecord(
            dataset=instance.dataset,
            method=self.name,
            level=self.level,
            checkpoint="tifu_knn",
            seed=0,
            user_id=instance.user_id,
            order_id=instance.order_id,
            mask_id=instance.mask_id,
            pool_id=instance.pool_id,
            k=k,
            slate=slate,
            latency_ms=dt_ms,
            forward_passes=1,
        )
