"""L0 Pop: ranks candidate pool A by training-period item popularity."""

from __future__ import annotations

import time
import numpy as np

from slate_basket.data.statistics import TrainingStatistics
from slate_basket.models.base import BasketInstance, SlateRecommender, SlateRecord


class PopRecommender(SlateRecommender):
    name = "Pop"
    level = "L0"
    prefix_consistent = True

    def __init__(self, stats: TrainingStatistics) -> None:
        self.stats = stats

    def fit(self, train_data=None, val_data=None, seed: int = 13) -> None:
        return None

    def recommend_slate(self, instance: BasketInstance, k: int = 10) -> SlateRecord:
        t0 = time.perf_counter()
        counts = self.stats.item_order_counts
        scored = sorted(
            instance.candidate_pool,
            key=lambda it: (-int(counts[it]), it),
        )
        slate = scored[:k]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return SlateRecord(
            dataset=instance.dataset,
            method=self.name,
            level=self.level,
            checkpoint="train_stats",
            seed=0,
            user_id=instance.user_id,
            order_id=instance.order_id,
            mask_id=instance.mask_id,
            pool_id=instance.pool_id,
            k=k,
            slate=slate,
            latency_ms=dt_ms,
            forward_passes=0,
        )
