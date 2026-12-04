"""CPU regressions for native H&M IDs and frozen string-ID inputs."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


train = _load_script("03_train_models")
slates = _load_script("04_generate_slates")
MAIN = "half_basket_main"
JOIN_KEYS = ["split", "user_id", "order_id", "mask_id"]
MASK_COLUMNS = JOIN_KEYS + ["observed_items", "target_items", "n_observed", "n_target"]


def _with_user_dtype(frame, dtype):
    values = frame["user_id"] if dtype == "int64" else frame["user_id"].map(str)
    return frame.assign(user_id=values.astype(dtype))


@pytest.mark.parametrize(
    "orders_dtype,users_dtype,masks_dtype",
    [
        ("int64", "int64", "int64"),
        ("object", "object", "object"),
        ("string", "string", "string"),
        ("int64", "object", "string"),
        ("string", "object", "int64"),
    ],
)
def test_tuning_uses_only_main_val_masks_in_input_order(orders_dtype, users_dtype, masks_dtype):
    orders = pd.DataFrame(
        [
            (2, "val", 3, [90]),
            (10, "train", 2, [4, 5]),
            (2, "train", 2, [7, 8]),
            (2, "test", 4, [91]),
            (10, "train", 1, [3, 4]),
            (2, "train", 1, list(range(100, 150)) + [7]),
        ],
        columns=["user_id", "split", "order_seq", "items"],
    )
    users = pd.DataFrame(
        [(10, "tuning"), (20, "calibration"), (30, "selection"), (2, "tuning")],
        columns=["user_id", "val_role"],
    )
    masks = pd.DataFrame(
        [
            (10, "test", MAIN, [50], [51]),
            (2, "val", MAIN, [60], [61, 62]),
            (20, "val", MAIN, [70], [71]),
            (2, "val", "leave_one", [80], [81]),
            (30, "val", MAIN, [96], [97]),
            (40, "val", MAIN, [98], [99]),
            (10, "val", MAIN, [55], [56]),
        ],
        columns=["user_id", "split", "mask_id", "observed_items", "target_items"],
    )

    bct, sas = train._build_val_tuning_data(
        _with_user_dtype(orders, orders_dtype),
        _with_user_dtype(users, users_dtype),
        _with_user_dtype(masks, masks_dtype),
    )
    obs, targets = [[60], [55]], [{61, 62}, {56}]
    assert bct == ([{7: 2, 8: 1, **dict.fromkeys(range(100, 150), 1)}, {3: 1, 4: 2, 5: 1}], obs, targets)
    assert sas == ([list(range(105, 150)) + [7, 7, 8, 60], [3, 4, 4, 5, 55]], obs, targets)


def test_capped_string_tuning_keeps_legacy_lexical_sampling_and_mask_order():
    user_ids = [str(i) for i in range(1, 38)]
    cap = 9
    users = pd.DataFrame({"user_id": user_ids[::-1], "val_role": "tuning"}, dtype=object)
    orders = pd.DataFrame(
        [(uid, "train", 1, [int(uid)]) for uid in user_ids],
        columns=["user_id", "split", "order_seq", "items"],
    )
    mask_order = user_ids[::2] + user_ids[1::2]
    masks = pd.DataFrame(
        [(uid, "val", MAIN, [100 + int(uid)], [200 + int(uid)]) for uid in mask_order],
        columns=["user_id", "split", "mask_id", "observed_items", "target_items"],
    )

    old_draw = np.random.default_rng(202604).choice(sorted(user_ids), size=cap, replace=False).tolist()
    kept = [int(uid) for uid in mask_order if uid in set(old_draw)]
    assert len(kept) == cap and kept != list(map(int, old_draw))
    obs = [[100 + uid] for uid in kept]
    targets = [{200 + uid} for uid in kept]
    assert train._build_val_tuning_data(orders, users, masks, max_val_users=cap) == (
        ([{uid: 1} for uid in kept], obs, targets),
        ([[uid, 100 + uid] for uid in kept], obs, targets),
    )


def test_incremental_training_keeps_native_integer_user_order():
    orders = pd.DataFrame(
        [(10, 2, [11, 12]), (2, 2, [3, 4]), (10, 1, [10]), (2, 1, [2])],
        columns=["user_id", "order_seq", "items"],
    )
    assert train._build_incremental_train_examples(orders) == (
        [({2: 1}, [3, 4]), ({10: 1}, [11, 12])],
        [([2], [3, 4]), ([10], [11, 12])],
    )


@pytest.fixture
def pools_and_masks():
    pools = pd.DataFrame(
        [("test", 10, 40, MAIN, [8]), ("val", 2, 39, MAIN, [9]), ("val", 10, 38, MAIN, [7])],
        columns=JOIN_KEYS + ["candidate_pool"],
    )
    masks = pd.DataFrame(
        [
            ("val", 10, 38, MAIN, [6], [7], 1, 1),
            ("val", 10, 38, "leave_one", [7], [6], 1, 1),
            ("val", 2, 39, MAIN, [7], [9], 1, 1),
            ("test", 10, 40, MAIN, [5], [8], 1, 1),
        ],
        columns=MASK_COLUMNS,
    )
    return pools, masks


@pytest.mark.parametrize(
    "pool_dtype,mask_dtype,orders_dtype",
    [
        ("int64", "int64", "int64"),
        ("object", "object", "object"),
        ("string", "string", "string"),
        ("int64", "string", "object"),
        ("object", "int64", "int64"),
        ("string", "object", "int64"),
    ],
)
def test_pool_subset_keeps_native_ids_order_and_split_history(pools_and_masks, pool_dtype, mask_dtype, orders_dtype):
    pools, masks = pools_and_masks
    # The old inner join is the reference when the source IDs already agree.
    pools = _with_user_dtype(pools, pool_dtype)
    old = pools.merge(_with_user_dtype(masks, pool_dtype), on=JOIN_KEYS, how="inner").reset_index(drop=True)
    merged = slates._merge_pools_and_masks(pools, _with_user_dtype(masks, mask_dtype))
    pd.testing.assert_frame_equal(merged, old)
    pd.testing.assert_frame_equal(merged[pools.columns], pools)

    orders = pd.DataFrame(
        [(10, "test", 3, [8]), (10, "val", 2, [7]), (2, "train", 1, [9]), (10, "train", 1, [6, 6])],
        columns=["user_id", "split", "order_seq", "items"],
    )
    orders = _with_user_dtype(orders, orders_dtype)
    val_hist = slates._build_user_history(orders, include_val=False)
    test_hist = slates._build_user_history(orders, include_val=True)
    assert [(val_hist if r.split == "val" else test_hist)[str(r.user_id)] for r in merged.itertuples()] == [
        {6: 2, 7: 1}, {9: 1}, {6: 2},
    ]


def test_pool_merge_rejects_missing_mask_without_collapsing_leading_zero():
    pools = pd.DataFrame([("val", "001", 42, MAIN, [8])], columns=JOIN_KEYS + ["candidate_pool"])
    masks = pd.DataFrame([("val", 1, 42, MAIN, [5], [8], 1, 1)], columns=MASK_COLUMNS)
    with pytest.raises(ValueError, match="Missing masks for 1 of 1 pool rows"):
        slates._merge_pools_and_masks(pools, masks)


@pytest.mark.parametrize("side", ["pool", "mask"])
def test_pool_merge_rejects_duplicate_keys(pools_and_masks, side):
    pools, masks = pools_and_masks
    if side == "pool":
        pools = pd.concat([pools, pools.iloc[[0]]], ignore_index=True)
    else:
        masks = pd.concat([masks, masks.iloc[[0]]], ignore_index=True)
    with pytest.raises(pd.errors.MergeError, match="not unique"):
        slates._merge_pools_and_masks(pools, _with_user_dtype(masks, "string"))
