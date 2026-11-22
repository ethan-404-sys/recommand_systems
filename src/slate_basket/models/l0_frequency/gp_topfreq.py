"""L0 GP-TopFreq (Li et al. 2023): personal purchase frequency with training popularity backfill."""

from __future__ import annotations

import time
from typing import Mapping

from slate_basket.data.statistics import TrainingStatistics
from slate_basket.models.base import BasketInstance, SlateRecommender, SlateRecord


class GPTopFreqRecommender(SlateRecommender):
    name = "GP-TopFreq"
    level = "L0"
    prefix_consistent = True

    def __init__(self, stats: TrainingStatistics, user_hist_freq: Mapping[str, Mapping[int, int]]) -> None:
        self.stats = stats
        self.user_hist_freq = user_hist_freq

    def fit(self, train_data=None, val_data=None, seed: int = 13) -> None:
        return None

    def recommend_slate(self, instance: BasketInstance, k: int = 10) -> SlateRecord:
        t0 = time.perf_counter()
        u_freq = self.user_hist_freq.get(instance.user_id, {})
        g_counts = self.stats.item_order_counts
        scored = sorted(
            instance.candidate_pool,
            key=lambda it: (-u_freq.get(it, 0), -int(g_counts[it]), it),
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
