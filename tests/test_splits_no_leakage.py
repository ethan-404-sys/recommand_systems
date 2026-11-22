"""Contract tests enforcing Section 4.2 zero-leakage split & masking guarantees."""

from __future__ import annotations

import pandas as pd

from slate_basket.data.masking import build_masks_table
from slate_basket.data.splits import assign_temporal_splits


def _synthetic_orders() -> pd.DataFrame:
    rows = []
    for u in range(1, 31):
        uid = str(u)
        for seq in range(1, 6):
            rows.append(
                {
                    "user_id": uid,
                    "order_id": f"{uid}_{seq}",
                    "order_seq": seq,
                    "items": [1, 2, 3, 4, 5, 6],
                    "n_items": 6,
                }
            )
    return pd.DataFrame(rows)


def test_validation_subsplits_are_disjoint() -> None:
    """Tuning, calibration, and model-selection validation user subsets must be pairwise disjoint."""
    orders, users = assign_temporal_splits(_synthetic_orders())
    assert len(users) == 30
    assert users["user_id"].is_unique
    roles = users["val_role"].value_counts()
    assert roles["tuning"] == 12
    assert roles["calibration"] == 9
    assert roles["selection"] == 9
    # Verify test/val/train temporal boundaries
    assert (orders.groupby("user_id")["split"].apply(lambda s: (s == "test").sum()) == 1).all()
    assert (orders.groupby("user_id")["split"].apply(lambda s: (s == "val").sum()) == 1).all()


def test_three_holdout_regimes_are_disjoint_and_exact() -> None:
    """Verify leave_one (m=1), leave_multi_m3 (m=3), and half_basket (50%) produce disjoint O & T."""
    orders, _ = assign_temporal_splits(_synthetic_orders())
    masks = build_masks_table(orders, has_add_to_cart_order=True, half_ratio=0.50, multi_m=3)
    test_masks = masks[masks["split"] == "test"]

    assert (test_masks.loc[test_masks["mask_id"] == "leave_one", "n_target"] == 1).all()
    assert (test_masks.loc[test_masks["mask_id"] == "leave_multi_m3", "n_target"] == 3).all()
    assert (test_masks.loc[test_masks["mask_id"] == "half_basket_main", "n_target"] == 3).all()

    for row in test_masks.itertuples(index=False):
        obs = set(row.observed_items)
        tgt = set(row.target_items)
        assert obs.isdisjoint(tgt), "O and T must never overlap"
        assert len(obs) >= 1 and len(tgt) >= 1
        assert obs | tgt == {1, 2, 3, 4, 5, 6}
