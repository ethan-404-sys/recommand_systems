"""Unified Slate Recommender interface and stored-slate logging schema (Section 4.3 & 4.5)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class BasketInstance:
    """Single focal evaluation instance shared identically across all 18 methods."""

    dataset: str
    user_id: str
    order_id: str
    mask_id: str
    history_items: list[int]
    observed_items: list[int]
    target_items: list[int]
    candidate_pool: list[int]
    pool_id: str
    target_categories: dict[int, int] = field(default_factory=dict)
    candidate_categories: dict[int, int] = field(default_factory=dict)
    item_prices: dict[int, float] = field(default_factory=dict)
    forced_promo_items: list[int] = field(default_factory=list)


@dataclass
class SlateRecord:
    """Per-order stored slate record (Section 4.5 single source of truth for evaluation)."""

    dataset: str
    method: str
    level: str
    checkpoint: str
    seed: int
    user_id: str
    order_id: str
    mask_id: str
    pool_id: str
    k: int
    slate: list[int]
    candidate_scores: dict[int, float] | None = None
    latency_ms: float = 0.0
    forward_passes: int = 1
    invalid_or_dup_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


class SlateRecommender(ABC):
    """Base contract for all L0-L5 recommenders in the shared-pool protocol."""

    name: str
    level: str
    prefix_consistent: bool = True

    @abstractmethod
    def fit(self, train_data: Any, val_data: Any | None = None, seed: int = 13) -> None:
        """Fit model using training orders (and optionally tuning-only validation split)."""

    @abstractmethod
    def recommend_slate(self, instance: BasketInstance, k: int = 10) -> SlateRecord:
        """Produce one ordered slate S of length k from instance.candidate_pool (excluding O)."""
