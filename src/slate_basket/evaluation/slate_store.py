"""Stored-slate serialization and loading contract (Section 4.5 single source of truth)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


REQUIRED_SLATE_COLUMNS = [
    "dataset",
    "split",
    "method",
    "level",
    "checkpoint",
    "seed",
    "user_id",
    "order_id",
    "mask_id",
    "pool_id",
    "k",
    "slate",
    "latency_ms",
    "forward_passes",
]


def save_slates(df: pd.DataFrame, path: Path) -> None:
    """Validate required Section 4.5 logging columns and persist slates to Parquet."""
    missing = [c for c in REQUIRED_SLATE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Slate dataframe missing required columns: {missing}")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def load_slates(path: Path) -> pd.DataFrame:
    """Load stored slates from Parquet."""
    return pd.read_parquet(path)
