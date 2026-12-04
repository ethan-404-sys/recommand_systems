"""Atomic JSON receipt I/O and run-identity validation."""

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any

from slate_basket.io import atomic_write_json


def _reject_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON value: {value}")


def read_receipt(path: str | Path) -> dict[str, Any]:
    """Read an object receipt, rejecting nonstandard JSON constants."""
    path = Path(path)
    receipt = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    if not isinstance(receipt, dict):
        raise ValueError(f"{path}: expected a JSON receipt object")
    return receipt


def validate_receipt(receipt: Mapping[str, Any], expected: Mapping[str, Any], *,
                     context: str | None = None) -> None:
    """Require matching identity fields; do not require identical payload schemas."""
    for key, value in expected.items():
        if key not in receipt or receipt[key] != value:
            prefix = f"{context}: " if context is not None else ""
            raise ValueError(f"{prefix}invalid receipt {key}")


def write_receipt(path: str | Path, receipt: dict[str, Any], *, overwrite: bool = False) -> None:
    """Publish complete JSON, write-once by default; updates must opt in."""
    atomic_write_json(path, receipt, exclusive=not overwrite, allow_nan=False)
