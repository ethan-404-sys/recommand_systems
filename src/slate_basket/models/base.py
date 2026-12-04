"""Unified Slate Recommender interface and stored-slate logging schema (Section 4.3 & 4.5)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PredictionRequest:
    """Inference-only view of one prediction, separate from evaluation labels."""

    dataset: str
    user_id: str
    order_id: str
    mask_id: str
    history_items: list[int]
    observed_items: list[int]
    candidate_pool: list[int]
    pool_id: str
    candidate_categories: dict[int, int] = field(default_factory=dict)
    item_prices: dict[int, float] = field(default_factory=dict)
    forced_promo_items: list[int] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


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

    def to_prediction_request(self) -> PredictionRequest:
        return PredictionRequest(
            self.dataset, self.user_id, self.order_id, self.mask_id,
            list(self.history_items), list(self.observed_items), list(self.candidate_pool), self.pool_id,
            dict(self.candidate_categories), dict(self.item_prices), list(self.forced_promo_items),
        )


@dataclass
class BatchSlateResult:
    slates: list[list[int]]
    audits: list[dict[str, Any]] | None = None
    scores: list[dict[int, float]] | None = None


def normalize_batch_slates(raw_result, *, expected_len: int | None = None) -> BatchSlateResult:
    """Normalize slates with optional per-order audits and per-item score maps.

    AR-Gen and TIGER-Set return scalar sequence log-probabilities, not per-item
    score maps. Callers needing those scalars must keep their original contract;
    callers needing just slates can explicitly pass the slate list.
    """
    if isinstance(raw_result, BatchSlateResult):
        result = raw_result
    elif isinstance(raw_result, list):
        result = BatchSlateResult(raw_result)
    elif isinstance(raw_result, tuple) and len(raw_result) == 2:
        result = BatchSlateResult(raw_result[0], audits=raw_result[1])
    elif isinstance(raw_result, tuple) and len(raw_result) == 3:
        result = BatchSlateResult(raw_result[0], scores=raw_result[1], audits=raw_result[2])
    else:
        raise TypeError("Expected slates, (slates, audits), (slates, scores, audits), or BatchSlateResult")
    if not isinstance(result.slates, list) or not all(isinstance(slate, list) for slate in result.slates):
        raise TypeError("Batch slates must be a list of slate lists")
    n_slates = len(result.slates)
    if expected_len is not None and n_slates != expected_len:
        raise ValueError(f"Expected {expected_len} slates, got {n_slates}")
    for name, rows in (("audits", result.audits), ("scores", result.scores)):
        if rows is not None:
            if not isinstance(rows, list):
                raise TypeError(f"Batch {name} must be a list")
            if len(rows) != n_slates:
                raise ValueError(f"Batch {name} length must match the number of slates")
            if not all(isinstance(row, dict) for row in rows):
                raise TypeError(f"Batch {name} must contain dictionaries, not scalar sequence scores")
    return result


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
