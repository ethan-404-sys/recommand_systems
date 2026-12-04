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
        self.user_matrix_norm_T = self.user_matrix_norm.T.tocsr()

    def recommend_slates_batch(
        self,
        user_ids: Sequence[str],
        obs_lists: Sequence[Sequence[int]],
        pool_lists: Sequence[Sequence[int]],
        k: int = 10,
        batch_size: int = 256,
    ) -> tuple[list[list[int]], list[float]]:
        """Vectorized batched TIFU-KNN slate generation (exact match to recommend_slate, ~50x faster on Instacart)."""
        assert self.user_matrix_raw is not None and self.user_matrix_norm is not None
        n_orders = len(user_ids)
        slates_out: list[list[int]] = []
        lat_out: list[float] = []
        u_raw = self.user_matrix_raw
        u_norm_T = self.user_matrix_norm_T
        n_users_mat = u_raw.shape[0]
        pop_counts = self.stats.item_order_counts

        for start in range(0, n_orders, batch_size):
            t0 = time.perf_counter()
            end = min(n_orders, start + batch_size)
            bsz = end - start

            q_rows: list[int] = []
            q_cols: list[int] = []
            q_vals: list[float] = []
            q_dicts: list[dict[int, float]] = []
            u_row_idxs: list[int | None] = []
            has_query = np.zeros(bsz, dtype=bool)

            for i in range(bsz):
                uid = user_ids[start + i]
                u_row = self.user_to_row.get(uid)
                u_row_idxs.append(u_row)
                if u_row is not None:
                    s_ptr = u_raw.indptr[u_row]
                    e_ptr = u_raw.indptr[u_row + 1]
                    q_dict = dict(
                        zip(
                            u_raw.indices[s_ptr:e_ptr].tolist(),
                            u_raw.data[s_ptr:e_ptr].tolist(),
                        )
                    )
                else:
                    q_dict = {}
                for it in obs_lists[start + i]:
                    ii = int(it)
                    q_dict[ii] = q_dict.get(ii, 0.0) + self.obs_weight
                q_dicts.append(q_dict)
                if q_dict:
                    vals_arr = np.fromiter(q_dict.values(), dtype=np.float32, count=len(q_dict))
                    norm = float(np.linalg.norm(vals_arr))
                    if norm > 0.0:
                        has_query[i] = True
                        inv_n = 1.0 / norm
                        q_rows.extend([i] * len(q_dict))
                        q_cols.extend(q_dict.keys())
                        q_vals.extend((vals_arr * inv_n).tolist())

            if q_rows:
                q_mat = sparse.csr_matrix(
                    (np.asarray(q_vals, dtype=np.float32), (np.asarray(q_rows, dtype=np.int32), np.asarray(q_cols, dtype=np.int32))),
                    shape=(bsz, self.n_items),
                    dtype=np.float32,
                )
                sims_mat = (q_mat @ u_norm_T).toarray()
            else:
                sims_mat = None

            k_nn = min(self.k_neighbors, n_users_mat - 1)
            batch_slates: list[list[int]] = []
            for i in range(bsz):
                pool = np.asarray(pool_lists[start + i], dtype=np.int32)
                q_dict = q_dicts[i]
                if sims_mat is not None and has_query[i] and k_nn > 0:
                    sims = sims_mat[i]
                    u_row = u_row_idxs[i]
                    if u_row is not None:
                        sims[u_row] = -1.0
                    nn_idx = np.argpartition(sims, -k_nn)[-k_nn:]
                    nn_weights = np.maximum(sims[nn_idx], 0.0)
                    w_sum = float(nn_weights.sum())
                    if w_sum > 0.0:
                        nn_pool = u_raw[nn_idx][:, pool].toarray()
                        nbr_scores = (nn_weights @ nn_pool) / w_sum
                    else:
                        nbr_scores = np.zeros(len(pool), dtype=np.float32)
                else:
                    nbr_scores = np.zeros(len(pool), dtype=np.float32)

                personal_scores = np.fromiter(
                    (q_dict.get(int(it), 0.0) for it in pool), dtype=np.float32, count=len(pool)
                )
                blended = self.alpha * personal_scores + (1.0 - self.alpha) * nbr_scores
                pop_tie = pop_counts[pool]
                order = np.lexsort((pool, -pop_tie, -blended))
                batch_slates.append([int(pool[idx]) for idx in order[:k]])

            per_order_ms = (time.perf_counter() - t0) * 1000.0 / max(1, bsz)
            slates_out.extend(batch_slates)
            lat_out.extend([per_order_ms] * bsz)
        return slates_out, lat_out

    def score_pools_batch(
        self,
        user_ids: Sequence[str],
        obs_lists: Sequence[Sequence[int]],
        pool_lists: Sequence[Sequence[int]],
        batch_size: int = 256,
    ) -> tuple[list[np.ndarray], list[float]]:
        """Return raw blended scores in input pool order, plus per-order milliseconds.

        Ranking these values uses the batch recommender's lexicographic keys:
        descending raw score, descending training popularity, ascending item ID.
        Keep tie keys separate so calibration sees the exact, unperturbed scores.
        """
        if not (len(user_ids) == len(obs_lists) == len(pool_lists)) or batch_size < 1:
            raise ValueError("Expected aligned batch inputs and a positive batch size")
        assert self.user_matrix_raw is not None and self.user_matrix_norm is not None
        n_orders = len(user_ids)
        scores_out: list[np.ndarray] = []
        lat_out: list[float] = []
        u_raw = self.user_matrix_raw
        u_norm_T = self.user_matrix_norm_T
        n_users_mat = u_raw.shape[0]

        for start in range(0, n_orders, batch_size):
            t0 = time.perf_counter()
            end = min(n_orders, start + batch_size)
            bsz = end - start

            q_rows: list[int] = []
            q_cols: list[int] = []
            q_vals: list[float] = []
            q_dicts: list[dict[int, float]] = []
            u_row_idxs: list[int | None] = []
            has_query = np.zeros(bsz, dtype=bool)

            for i in range(bsz):
                uid = user_ids[start + i]
                u_row = self.user_to_row.get(uid)
                u_row_idxs.append(u_row)
                if u_row is not None:
                    s_ptr = u_raw.indptr[u_row]
                    e_ptr = u_raw.indptr[u_row + 1]
                    q_dict = dict(
                        zip(
                            u_raw.indices[s_ptr:e_ptr].tolist(),
                            u_raw.data[s_ptr:e_ptr].tolist(),
                        )
                    )
                else:
                    q_dict = {}
                for it in obs_lists[start + i]:
                    ii = int(it)
                    q_dict[ii] = q_dict.get(ii, 0.0) + self.obs_weight
                q_dicts.append(q_dict)
                if q_dict:
                    vals_arr = np.fromiter(q_dict.values(), dtype=np.float32, count=len(q_dict))
                    norm = float(np.linalg.norm(vals_arr))
                    if norm > 0.0:
                        has_query[i] = True
                        inv_n = 1.0 / norm
                        q_rows.extend([i] * len(q_dict))
                        q_cols.extend(q_dict.keys())
                        q_vals.extend((vals_arr * inv_n).tolist())

            if q_rows:
                q_mat = sparse.csr_matrix(
                    (np.asarray(q_vals, dtype=np.float32), (np.asarray(q_rows, dtype=np.int32), np.asarray(q_cols, dtype=np.int32))),
                    shape=(bsz, self.n_items),
                    dtype=np.float32,
                )
                sims_mat = (q_mat @ u_norm_T).toarray()
            else:
                sims_mat = None

            k_nn = min(self.k_neighbors, n_users_mat - 1)
            for i in range(bsz):
                pool = np.asarray(pool_lists[start + i], dtype=np.int32)
                q_dict = q_dicts[i]
                if sims_mat is not None and has_query[i] and k_nn > 0:
                    sims = sims_mat[i]
                    u_row = u_row_idxs[i]
                    if u_row is not None:
                        sims[u_row] = -1.0
                    nn_idx = np.argpartition(sims, -k_nn)[-k_nn:]
                    nn_weights = np.maximum(sims[nn_idx], 0.0)
                    w_sum = float(nn_weights.sum())
                    if w_sum > 0.0:
                        nn_pool = u_raw[nn_idx][:, pool].toarray()
                        nbr_scores = (nn_weights @ nn_pool) / w_sum
                    else:
                        nbr_scores = np.zeros(len(pool), dtype=np.float32)
                else:
                    nbr_scores = np.zeros(len(pool), dtype=np.float32)

                personal_scores = np.fromiter(
                    (q_dict.get(int(it), 0.0) for it in pool), dtype=np.float32, count=len(pool)
                )
                scores_out.append(self.alpha * personal_scores + (1.0 - self.alpha) * nbr_scores)

            per_order_ms = (time.perf_counter() - t0) * 1000.0 / max(1, bsz)
            lat_out.extend([per_order_ms] * bsz)
        return scores_out, lat_out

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
