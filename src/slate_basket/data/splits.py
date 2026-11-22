"""Leakage-free temporal user splits and disjoint validation sub-splits (Section 4.2)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def assign_temporal_splits(
    orders: pd.DataFrame,
    tuning_frac: float = 0.40,
    calibration_frac: float = 0.30,
    selection_frac: float = 0.30,
    split_seed: int = 202601,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign each user's chronological orders to train / val / test and assign disjoint val roles.

    Rules (Section 4.2):
    - Final labeled order (order_seq == max_seq) -> 'test'
    - Second-to-last labeled order (order_seq == max_seq - 1) -> 'val'
    - All earlier orders -> 'train'
    - Validation users are partitioned into 3 pairwise-disjoint subsets:
      'tuning', 'calibration', 'selection'.
    """
    if not np.isclose(tuning_frac + calibration_frac + selection_frac, 1.0, atol=1e-6):
        raise ValueError("Validation subsplit fractions must sum to 1.0")

    df = orders.copy()
    max_seq = df.groupby("user_id")["order_seq"].transform("max")

    split = np.full(len(df), "train", dtype=object)
    split[df["order_seq"] == max_seq] = "test"
    split[df["order_seq"] == (max_seq - 1)] = "val"
    df["split"] = split

    unique_users = np.sort(df["user_id"].unique())
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(len(unique_users))
    shuffled_users = unique_users[perm]

    n = len(shuffled_users)
    n_tune = int(round(n * tuning_frac))
    n_cal = int(round(n * calibration_frac))

    roles = np.empty(n, dtype=object)
    roles[:n_tune] = "tuning"
    roles[n_tune : n_tune + n_cal] = "calibration"
    roles[n_tune + n_cal :] = "selection"

    users_df = pd.DataFrame({"user_id": shuffled_users, "val_role": roles})

    # Attach history length (number of prior orders before focal test order)
    hist_lens = df[df["split"] != "test"].groupby("user_id")["order_id"].count()
    users_df["history_order_count"] = users_df["user_id"].map(hist_lens).astype(np.int32)

    verify_no_leakage(df, users_df)
    return df, users_df


def verify_no_leakage(orders: pd.DataFrame, users: pd.DataFrame) -> None:
    """Hard contract assertions preventing temporal or validation-role leakage."""
    # 1. Each user has exactly one val order and one test order, and >= 1 train order
    counts = orders.pivot_table(index="user_id", columns="split", values="order_id", aggfunc="count", fill_value=0)
    assert (counts["test"] == 1).all(), "Every eligible user must have exactly 1 test order"
    assert (counts["val"] == 1).all(), "Every eligible user must have exactly 1 val order"
    assert (counts["train"] >= 1).all(), "Every eligible user must have >= 1 train order"

    # 2. Strict temporal ordering: max(train.order_seq) < val.order_seq < test.order_seq
    seq_max_train = orders[orders["split"] == "train"].groupby("user_id")["order_seq"].max().sort_index()
    seq_val = orders[orders["split"] == "val"].set_index("user_id")["order_seq"].sort_index()
    seq_test = orders[orders["split"] == "test"].set_index("user_id")["order_seq"].sort_index()
    assert (seq_max_train < seq_val).all(), "Temporal violation: train order_seq >= val order_seq"
    assert (seq_val < seq_test).all(), "Temporal violation: val order_seq >= test order_seq"

    # 3. Disjoint validation roles covering all users uniquely
    assert users["user_id"].is_unique, "Duplicate user_ids in users table"
    assert set(users["val_role"].unique()) <= {"tuning", "calibration", "selection"}
    assert set(users["user_id"]) == set(counts.index), "User mismatch between orders and users table"
