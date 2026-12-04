"""Stored-slate serialization and loading contract (Section 4.5 single source of truth)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from slate_basket.io import atomic_write_parquet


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


def save_slates(df: pd.DataFrame, path: Path, *, exclusive: bool = False) -> None:
    """Validate required Section 4.5 logging columns and persist slates to Parquet."""
    missing = [c for c in REQUIRED_SLATE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Slate dataframe missing required columns: {missing}")
    atomic_write_parquet(path, df, exclusive=exclusive)


def load_slates(path: Path) -> pd.DataFrame:
    """Load stored slates from Parquet."""
    return pd.read_parquet(path)
