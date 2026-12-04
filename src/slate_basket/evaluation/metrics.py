"""Unified offline evaluation metrics computed strictly from stored slates (Section 4.4, Table 4)."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Mapping, Sequence


def hits_at_k(slate: Sequence[int], targets: set[int], k: int) -> int:
    """Hits@K = |S_K ∩ T|."""
    return sum(1 for item in slate[:k] if item in targets)


def recall_at_k(slate: Sequence[int], targets: set[int], k: int) -> float:
    """Recall@K = |S_K ∩ T| / |T|."""
    if not targets:
        return 0.0
    return hits_at_k(slate, targets, k) / len(targets)


@lru_cache(maxsize=128)
def _dcg_discounts(k: int) -> tuple[float, ...]:
    return tuple(1.0 / math.log2(rank + 1) for rank in range(1, k + 1))


def ndcg_at_k(slate: Sequence[int], targets: set[int], k: int) -> float:
    """Binary NDCG in stored rank order, with an ideal over all hidden targets."""
    if k <= 0 or not targets:
        return 0.0
    seen = set()
    discounts = _dcg_discounts(k)
    gains = []
    for item, discount in zip(slate[:k], discounts):
        if item in targets and item not in seen:
            gains.append(discount)
            seen.add(item)
    ideal = sum(discounts[:len(targets)])
    return sum(gains) / ideal


def covered_categories_at_k(
    slate: Sequence[int],
    targets: set[int],
    item_to_category: Mapping[int, int],
    k: int,
) -> int:
    """CoveredCategories@K = |C(S_K ∩ T)| (the empirical counterpart of F(S))."""
    hit_cats = {item_to_category[i] for i in slate[:k] if i in targets and i in item_to_category}
    return len(hit_cats)


def catcov_at_k(
    slate: Sequence[int],
    targets: set[int],
    item_to_category: Mapping[int, int],
    k: int,
) -> float:
    """CatCov@K = |C(S_K ∩ T)| / |C(T)| (primary basket-level metric)."""
    target_cats = {item_to_category[t] for t in targets if t in item_to_category}
    if not target_cats:
        return 0.0
    return covered_categories_at_k(slate, targets, item_to_category, k) / len(target_cats)


def complete_at_k(slate: Sequence[int], targets: set[int], k: int) -> int:
    """Complete@K = 1{T ⊆ S_K}."""
    if not targets:
        return 0
    return int(targets.issubset(set(slate[:k])))


def revcov_at_k(
    slate: Sequence[int],
    targets: set[int],
    item_prices: Mapping[int, float],
    k: int,
) -> float:
    """RevCov@K = sales value of covered targets / sales value of all targets (Section 8)."""
    total_val = sum(item_prices.get(t, 0.0) for t in targets)
    if total_val <= 0.0:
        return 0.0
    hit_val = sum(item_prices.get(i, 0.0) for i in slate[:k] if i in targets)
    return min(1.0, max(0.0, hit_val / total_val))


def hr_and_ndcg_single_item(slate: Sequence[int], target_item: int, k: int) -> tuple[float, float]:
    """Single-item Panel B legacy metrics (HR@K, nDCG@K) in fixed generation/selection order."""
    top = slate[:k]
    for rank, item in enumerate(top, start=1):
        if item == target_item:
            return 1.0, 1.0 / math.log2(rank + 1)
    return 0.0, 0.0
