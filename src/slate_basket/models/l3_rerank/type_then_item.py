"""L3 Type-then-Item (after Hao et al. 2020 P-Companion): predicts needed aisles then fills items with BCT."""

from __future__ import annotations

from typing import Mapping, Sequence
import numpy as np
import pandas as pd
from scipy import sparse


class TypeThenItemScorer:
    """Two-stage complementary-type recommender (Table 3).

    Stage 1 (Type prediction): Scores candidate categories c using a blend of:
      - User historical category affinity from H
      - Category-to-category co-occurrence with observed basket categories C(O) (training-only)
      - Aggregated BCT probability mass in category c: P(c covered by pool) = 1 - prod_{i in A cap c}(1 - p_i)
    Stage 2 (Item filling): Allocates K slots across top predicted categories (round-robin with
      diminishing return if fewer than K categories exist in pool) and fills each slot with the
      highest-scoring unused BCT item in that category.
    """

    def __init__(self, n_categories: int, cat_weight_cooc: float = 0.35, cat_weight_hist: float = 0.25) -> None:
        self.n_categories = n_categories
        self.cat_weight_cooc = cat_weight_cooc
        self.cat_weight_hist = cat_weight_hist
        self.cat_cooc_norm: sparse.csr_matrix | None = None
        self.cat_id_to_idx: dict[int, int] = {}

    def fit(self, train_orders: pd.DataFrame, item_to_category: Mapping[int, int]) -> None:
        """Fit training-only category co-occurrence transitions (zero val/test leakage)."""
        all_cats = sorted(set(int(c) for c in item_to_category.values()))
        self.cat_id_to_idx = {c: i for i, c in enumerate(all_cats)}
        n_c = len(all_cats)

        rows: list[int] = []
        cols: list[int] = []
        for o_idx, item_list in enumerate(train_orders["items"]):
            cats = {self.cat_id_to_idx[item_to_category[it]] for it in item_list if it in item_to_category}
            for c in cats:
                rows.append(o_idx)
                cols.append(c)

        data = np.ones(len(rows), dtype=np.float32)
        X = sparse.csr_matrix((data, (rows, cols)), shape=(len(train_orders), n_c), dtype=np.float32)
        C = (X.T @ X).tocsr()
        cat_counts = np.maximum(np.asarray(X.sum(axis=0)).ravel().astype(np.float32), 1.0)
        # Row-normalize conditional co-purchase P(c_target | c_obs)
        inv_diag = sparse.diags(1.0 / cat_counts)
        self.cat_cooc_norm = (inv_diag @ C).tocsr()

    def select_slate(
        self,
        candidate_pool: np.ndarray,
        bct_hit_probs: np.ndarray,
        candidate_categories: np.ndarray,
        observed_categories: Sequence[int],
        user_hist_freq: Mapping[int, int],
        item_to_category: Mapping[int, int],
        k: int = 10,
    ) -> list[int]:
        assert self.cat_cooc_norm is not None
        pool = np.asarray(candidate_pool, dtype=np.int32)
        probs = np.clip(np.asarray(bct_hit_probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
        cats = np.asarray(candidate_categories, dtype=np.int64)

        # Group pool indices by category, sorted descending by BCT hit prob
        cat_to_items: dict[int, list[int]] = {}
        for idx in np.argsort(-probs, kind="mergesort"):
            c = int(cats[idx])
            cat_to_items.setdefault(c, []).append(int(idx))

        # 1) BCT category need score: 1 - prod(1 - p_i)
        cat_bct_need: dict[int, float] = {}
        for c, idxs in cat_to_items.items():
            miss = 1.0
            for idx in idxs:
                miss *= (1.0 - probs[idx])
            cat_bct_need[c] = 1.0 - miss

        # 2) Observed-to-target category co-purchase transition score
        obs_c_idxs = [self.cat_id_to_idx[int(c)] for c in observed_categories if int(c) in self.cat_id_to_idx]
        if obs_c_idxs:
            cooc_vec = np.asarray(self.cat_cooc_norm[obs_c_idxs].mean(axis=0)).ravel()
            max_cooc = float(cooc_vec.max()) if cooc_vec.size > 0 else 1.0
            if max_cooc > 0.0:
                cooc_vec = cooc_vec / max_cooc
        else:
            cooc_vec = None

        # 3) User historical category frequency affinity
        hist_cat_cnt: dict[int, float] = {}
        for it, cnt in user_hist_freq.items():
            c = item_to_category.get(it)
            if c is not None:
                hist_cat_cnt[c] = hist_cat_cnt.get(c, 0.0) + float(cnt)
        max_h = max(hist_cat_cnt.values()) if hist_cat_cnt else 1.0

        w_bct = max(0.0, 1.0 - self.cat_weight_cooc - self.cat_weight_hist)
        cat_scores: list[tuple[float, int]] = []
        for c in cat_to_items:
            s_bct = cat_bct_need[c]
            s_cooc = float(cooc_vec[self.cat_id_to_idx[c]]) if (cooc_vec is not None and c in self.cat_id_to_idx) else 0.0
            s_hist = (hist_cat_cnt.get(c, 0.0) / max_h) if max_h > 0.0 else 0.0
            score = w_bct * s_bct + self.cat_weight_cooc * s_cooc + self.cat_weight_hist * s_hist
            cat_scores.append((score, c))

        cat_scores.sort(key=lambda x: (-x[0], x[1]))

        # Stage 2: Allocate slots to top predicted categories, filling each with top BCT item
        slate: list[int] = []
        cat_ptr: dict[int, int] = {c: 0 for _, c in cat_scores}
        while len(slate) < min(k, len(pool)):
            progressed = False
            for _, c in cat_scores:
                ptr = cat_ptr[c]
                items_in_c = cat_to_items[c]
                if ptr < len(items_in_c):
                    slate.append(int(pool[items_in_c[ptr]]))
                    cat_ptr[c] = ptr + 1
                    progressed = True
                    if len(slate) >= min(k, len(pool)):
                        break
            if not progressed:
                break
        return slate
