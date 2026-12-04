"""Deterministic basket masking across holdout regimes: leave-one, leave-multi (m=3), half-basket (50%)."""

from __future__ import annotations

import hashlib
from typing import Sequence
import numpy as np
import pandas as pd


def _deterministic_seed(base_seed: int, user_id: str, order_id: str, mask_id: str) -> int:
    """Stable 64-bit RNG seed independent of Python hash randomization."""
    key = f"{base_seed}|{user_id}|{order_id}|{mask_id}".encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def mask_single_order(
    items: Sequence[int],
    mode: str,
    seed: int,
    m: int | None = None,
    ratio: float = 0.50,
    sequential: bool = False,
    *,
    observed_count: int | None = None,
) -> tuple[list[int], list[int]]:
    """Split distinct basket items B into disjoint observed O and masked target T.

    Args:
        items: Distinct items in order B (in add-to-cart order if available).
        mode: 'fixed_count' / 'fixed_ratio' (target sizes) or 'fixed_observed' (observed size).
        seed: Deterministic per-order RNG seed.
        m: Target count when mode == 'fixed_count'.
        ratio: Target fraction when mode == 'fixed_ratio' (m = max(1, floor(|B| * ratio))).
        sequential: If True, hide the last m items added to the cart instead of random selection.
        observed_count: Exact observed count for 'fixed_observed' (m is also accepted).
    """
    n = len(items)
    if n < 2:
        raise ValueError(f"Basket must have at least 2 distinct items to mask; got {n}")

    if mode == "fixed_observed":
        if observed_count is not None and m is not None:
            raise ValueError("Supply only one of observed_count and m")
        count = _checked_observed_counts((m if observed_count is None else observed_count,))[0]
        if count >= n:
            raise ValueError(f"fixed_observed requires count < basket size {n}; got {count}")
        permutation = items if sequential else np.random.default_rng(seed).permutation(items)
        return _observed_prefix(items, permutation, count)
    if mode == "fixed_count":
        if m is None or m < 1:
            raise ValueError(f"fixed_count requires m >= 1; got {m}")
        # Ensure at least 1 observed item remains
        target_m = min(m, n - 1)
    elif mode == "fixed_ratio":
        target_m = max(1, min(n - 1, int(np.floor(n * ratio))))
    else:
        raise ValueError(f"Unknown masking mode: {mode}")

    if sequential:
        observed = list(items[:-target_m])
        target = list(items[-target_m:])
        return observed, target

    rng = np.random.default_rng(seed)
    target_positions = set(rng.choice(n, size=target_m, replace=False).tolist())
    observed = [int(items[idx]) for idx in range(n) if idx not in target_positions]
    target = [int(items[idx]) for idx in range(n) if idx in target_positions]
    return observed, target


def _checked_observed_counts(counts: Sequence[int]) -> tuple[int, ...]:
    counts = tuple(counts)
    if (not counts or any(isinstance(c, (bool, np.bool_)) or not isinstance(c, (int, np.integer))
                          or c < 1 for c in counts)
            or tuple(sorted(set(counts))) != counts):
        raise ValueError("Observed counts must be positive, distinct, increasing integers")
    return counts


def _observed_prefix(items, permutation, count):
    observed = [int(x) for x in permutation[:count]]
    selected = set(observed)
    return observed, [int(x) for x in items if x not in selected]


def build_nested_observed_masks(
    orders: pd.DataFrame, observed_counts: Sequence[int] = (1, 2, 3), seed: int = 42,
) -> pd.DataFrame:
    """One permutation per eligible order; changing c only reveals its next item."""
    counts = _checked_observed_counts(observed_counts)
    keys = ["split", "user_id", "order_id"]
    if orders[keys].isna().any().any() or orders.duplicated(keys).any():
        raise ValueError("Nested masks require unique, non-null order keys")
    columns = keys + ["mask_id", "observed_items", "target_items", "common_target_items",
                      "n_observed", "n_target"]
    records = []
    for split, user, order, items in orders[keys + ["items"]].itertuples(index=False, name=None):
        if len(items) <= counts[-1]:
            continue
        if len(set(items)) != len(items):
            raise ValueError(f"Nested masks require distinct items in order {order}")
        permutation = np.random.default_rng(_deterministic_seed(
            seed, user, order, "fixed_observed",
        )).permutation(items)
        _, common_target = _observed_prefix(items, permutation, counts[-1])
        for count in counts:
            observed, target = _observed_prefix(items, permutation, count)
            records.append((split, user, order, f"fixed_observed_{count}", observed, target,
                            common_target.copy(), count, len(target)))
    return pd.DataFrame.from_records(records, columns=columns)


def build_masks_table(
    orders: pd.DataFrame,
    has_add_to_cart_order: bool,
    half_ratio: float = 0.50,
    main_seed: int = 42,
    extra_half_seeds: Sequence[int] = (101, 202, 303),
    multi_m: int = 3,
    include_val_masks: bool = True,
) -> pd.DataFrame:
    """Generate deterministic (O, T) masks for all test orders (and val orders with >= 2 items).

    Regimes generated:
    - leave_one: m = 1 (random single-item holdout)
    - leave_multi_m3: m = 3 (fixed multi-item holdout; requires |B| >= 4 for exact m=3)
    - half_basket_main: ratio = 0.50, seed = 42
    - half_basket_extra_{1,2,3}: ratio = 0.50, extra seeds (test split only)
    - half_basket_sequential: hides last floor(|B|*ratio) items added to cart (when cart order exists, test split only)
    """
    splits_to_mask = ["val", "test"] if include_val_masks else ["test"]
    focal = orders[orders["split"].isin(splits_to_mask)].copy()

    records: list[dict] = []
    for row in focal.itertuples(index=False):
        items = row.items
        if len(items) < 2:
            continue
        user_id = row.user_id
        order_id = row.order_id
        split = row.split

        # Core 3 regimes on both val and test
        specs: list[tuple[str, str, int, int | None, float, bool]] = [
            ("leave_one", "fixed_count", main_seed, 1, 0.0, False),
            ("half_basket_main", "fixed_ratio", main_seed, None, half_ratio, False),
        ]
        # Only emit leave_multi_m3 when |B| >= multi_m + 1 so |T| == multi_m strictly and |O| >= 1
        if len(items) >= multi_m + 1:
            specs.append((f"leave_multi_m{multi_m}", "fixed_count", main_seed, multi_m, 0.0, False))

        # Robustness masks on test split
        if split == "test":
            for idx, s in enumerate(extra_half_seeds, start=1):
                specs.append((f"half_basket_extra_{idx}", "fixed_ratio", int(s), None, half_ratio, False))
            if has_add_to_cart_order:
                specs.append(("half_basket_sequential", "fixed_ratio", main_seed, None, half_ratio, True))

        for mask_id, mode, seed_base, m_val, ratio_val, is_seq in specs:
            s = _deterministic_seed(seed_base, user_id, order_id, mask_id)
            obs, tgt = mask_single_order(
                items=items, mode=mode, seed=s, m=m_val, ratio=ratio_val, sequential=is_seq
            )
            records.append(
                {
                    "split": split,
                    "user_id": user_id,
                    "order_id": order_id,
                    "mask_id": mask_id,
                    "observed_items": obs,
                    "target_items": tgt,
                    "n_observed": len(obs),
                    "n_target": len(tgt),
                }
            )

    masks_df = pd.DataFrame.from_records(records)
    return masks_df
