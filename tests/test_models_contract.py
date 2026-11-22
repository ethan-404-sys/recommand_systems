"""Unit tests verifying L2/L3 slate selectors satisfy pool membership, uniqueness, and Proposition 2."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from slate_basket.data.statistics import TrainingStatistics
from slate_basket.models.l2_diversity.dpp import dpp_greedy_map_select
from slate_basket.models.l2_diversity.mmr import mmr_select
from slate_basket.models.l3_rerank.coverage_greedy import coverage_greedy_select
from slate_basket.models.l3_rerank.pairwise_greedy import pairwise_greedy_select


def test_coverage_greedy_diversifies_across_categories() -> None:
    """When anchor category has 3 items (p=0.50) and 2 other categories have items (p=0.35),
    top-3 picks all anchor items (F = 0.875), whereas Coverage-Greedy picks 1 from each category (F = 1.20)."""
    pool = np.array([0, 1, 2, 3, 4], dtype=np.int32)
    probs = np.array([0.50, 0.50, 0.50, 0.35, 0.35], dtype=np.float64)
    cats = np.array([10, 10, 10, 20, 30], dtype=np.int64)

    slate = coverage_greedy_select(pool, probs, cats, k=3)
    assert len(slate) == 3 and len(set(slate)) == 3
    picked_cats = {cats[list(pool).index(it)] for it in slate}
    assert picked_cats == {10, 20, 30}


def test_mmr_dpp_pairwise_return_valid_distinct_slates() -> None:
    rng = np.random.default_rng(7)
    pool = np.arange(20, dtype=np.int32)
    scores = rng.normal(0.0, 1.0, size=20).astype(np.float32)
    emb = rng.normal(0.0, 1.0, size=(20, 16)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    probs = np.linspace(0.05, 0.45, 20)
    cats = np.arange(20, dtype=np.int64) % 5

    sl_mmr = mmr_select(pool, scores, emb, k=5, lam=0.7)
    sl_dpp = dpp_greedy_map_select(pool, scores, emb, k=5, theta=0.7)

    cooc = sparse.csr_matrix(np.ones((20, 20), dtype=np.float32))
    stats = TrainingStatistics(
        n_train_orders=100,
        n_items=20,
        item_order_counts=np.full(20, 10, dtype=np.int64),
        item_prob=np.full(20, 0.1, dtype=np.float64),
        high_pop_mask=np.ones(20, dtype=bool),
        cooc_matrix=cooc,
    )
    sl_pw = pairwise_greedy_select(pool, probs, cats, stats, k=5, gamma=0.25)

    for sl in (sl_mmr, sl_dpp, sl_pw):
        assert len(sl) == 5
        assert len(set(sl)) == 5
        assert set(sl).issubset(set(pool.tolist()))
