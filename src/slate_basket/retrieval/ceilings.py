"""Per-order candidate pool reachability and attainable ceilings (Section 4.2)."""

from __future__ import annotations

from typing import Mapping, Sequence


def compute_pool_ceilings(
    target_items: Sequence[int],
    candidate_pool: Sequence[int],
    item_to_category: Mapping[int, int],
    k: int = 10,
) -> dict[str, float]:
    """Compute pool reachability and attainable ceilings for one masked order."""
    targets = set(target_items)
    if not targets:
        return {
            "target_in_pool_rate": 0.0,
            "attainable_hits": 0.0,
            "attainable_recall": 0.0,
            "attainable_covered_categories": 0.0,
            "attainable_catcov": 0.0,
        }
    pool_set = set(candidate_pool)
    in_pool = targets & pool_set
    target_cats = {item_to_category[t] for t in targets if t in item_to_category}
    in_pool_cats = {item_to_category[t] for t in in_pool if t in item_to_category}

    att_hits = min(k, len(in_pool))
    att_cov_cats = min(k, len(in_pool_cats))
    return {
        "target_in_pool_rate": len(in_pool) / len(targets),
        "attainable_hits": float(att_hits),
        "attainable_recall": att_hits / len(targets),
        "attainable_covered_categories": float(att_cov_cats),
        "attainable_catcov": (att_cov_cats / len(target_cats)) if target_cats else 0.0,
    }
