"""Pre-analysis implementation checks (Section 4.5 & Appendix C.1)."""

from __future__ import annotations

import math

from slate_basket.evaluation.metrics import (
    catcov_at_k,
    complete_at_k,
    covered_categories_at_k,
    hits_at_k,
    recall_at_k,
    revcov_at_k,
)


def test_recall_hr_identity() -> None:
    """Appendix C.1: E_j[1{j in S}] over j in T must equal Recall@K = |S ∩ T| / |T| exactly."""
    slate = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    targets = {20, 40, 99, 100, 101}
    k = 10

    expected_recall = recall_at_k(slate, targets, k)
    weighted_hr = sum((1.0 if j in slate[:k] else 0.0) / len(targets) for j in targets)
    assert math.isclose(expected_recall, weighted_hr, rel_tol=0.0, abs_tol=1e-12)


def test_prefix_monotonicity() -> None:
    """Section 4.5: For prefix-consistent methods, Hits@K and Recall@K are non-decreasing in K."""
    slate = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    targets = {2, 5, 9, 15}
    ks = [1, 3, 5, 10]

    hits = [hits_at_k(slate, targets, k) for k in ks]
    recalls = [recall_at_k(slate, targets, k) for k in ks]
    assert hits == sorted(hits)
    assert recalls == sorted(recalls)


def test_catcov_equals_recall_when_targets_in_unique_categories() -> None:
    """Section 6 boundary: When every target lies in its own category, CatCov == Recall for any slate."""
    slate = [10, 20, 30, 40, 50]
    targets = {10, 30, 99}
    # Distinct category per target item
    item_to_cat = {10: 1, 20: 1, 30: 2, 40: 2, 50: 3, 99: 4}

    assert math.isclose(
        catcov_at_k(slate, targets, item_to_cat, k=5),
        recall_at_k(slate, targets, k=5),
        abs_tol=1e-12,
    )
    assert covered_categories_at_k(slate, targets, item_to_cat, k=5) == 2
    assert complete_at_k(slate, targets, k=5) == 0


def test_revcov_weights_by_price() -> None:
    """Section 8: RevCov@K weights covered targets by sales value."""
    slate = [1, 2]
    targets = {1, 3}
    prices = {1: 8.0, 2: 1.0, 3: 2.0}
    assert math.isclose(revcov_at_k(slate, targets, prices, k=2), 0.8, abs_tol=1e-12)
