"""Step 1: Clean datasets, build leakage-free temporal splits, 3 holdout mask regimes, and training-only stats."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

from slate_basket.data.datasets import load_complete_journey, load_instacart
from slate_basket.data.masking import build_masks_table
from slate_basket.data.splits import assign_temporal_splits
from slate_basket.data.statistics import (
    build_training_statistics,
    build_user_item_history,
    save_training_statistics,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def summarize_dataset(
    name: str,
    items: pd.DataFrame,
    orders: pd.DataFrame,
    users: pd.DataFrame,
    masks: pd.DataFrame,
    test_hist: dict[str, dict[int, int]],
) -> dict:
    """Compute Section 5.1 descriptive statistics for all three holdout regimes on test split."""
    item_to_cat = dict(zip(items["item_idx"].to_numpy(), items["category_id"].to_numpy()))
    summary: dict = {
        "dataset": name,
        "n_eligible_users": int(len(users)),
        "n_items": int(len(items)),
        "n_categories": int(items["category_id"].nunique()),
        "n_coarse_categories": int(items["coarse_category_id"].nunique()),
        "n_train_orders": int((orders["split"] == "train").sum()),
        "n_val_orders": int((orders["split"] == "val").sum()),
        "n_test_orders": int((orders["split"] == "test").sum()),
        "val_role_counts": users["val_role"].value_counts().to_dict(),
        "test_regimes": {},
    }

    test_masks = masks[masks["split"] == "test"]
    for mask_id in ["leave_one", "leave_multi_m3", "half_basket_main"]:
        sub = test_masks[test_masks["mask_id"] == mask_id]
        if sub.empty:
            continue
        t_lens = sub["n_target"].to_numpy()
        o_lens = sub["n_observed"].to_numpy()
        n_cats_list = []
        mix_repeat_new = 0
        ge3_cats = 0
        repeat_share_sum = 0.0
        for row in sub.itertuples(index=False):
            tgt = row.target_items
            cats = {item_to_cat[i] for i in tgt if i in item_to_cat}
            nc = len(cats)
            n_cats_list.append(nc)
            if nc >= 3:
                ge3_cats += 1
            h_set = test_hist.get(row.user_id, {})
            n_rep = sum(1 for i in tgt if i in h_set)
            n_new = len(tgt) - n_rep
            repeat_share_sum += n_rep / max(1, len(tgt))
            if n_rep > 0 and n_new > 0:
                mix_repeat_new += 1

        n_cats_arr = np.array(n_cats_list, dtype=np.int32)
        summary["test_regimes"][mask_id] = {
            "n_orders": int(len(sub)),
            "median_observed_items": float(np.median(o_lens)),
            "mean_observed_items": float(np.mean(o_lens)),
            "median_target_items": float(np.median(t_lens)),
            "mean_target_items": float(np.mean(t_lens)),
            "median_target_categories": float(np.median(n_cats_arr)),
            "mean_target_categories": float(np.mean(n_cats_arr)),
            "share_ge3_target_categories": float(ge3_cats / len(sub)),
            "share_mixed_repeat_and_new": float(mix_repeat_new / len(sub)),
            "mean_repeat_target_share": float(repeat_share_sum / len(sub)),
            "share_target_le_10": float(np.mean(t_lens <= 10)),
        }
    return summary


def prepare_one_dataset(dataset_name: str, protocol: dict) -> dict:
    raw_dir = PROJECT_ROOT / "data" / "raw" / dataset_name
    out_dir = PROJECT_ROOT / "data" / "processed" / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)

    min_focal = int(protocol["splits"]["min_focal_order_items"])
    print(f"\n=== Preparing dataset: {dataset_name} (min_focal_items={min_focal}) ===", flush=True)

    if dataset_name == "instacart":
        ds = load_instacart(raw_dir, min_focal_items=min_focal)
    elif dataset_name == "complete_journey":
        ds = load_complete_journey(raw_dir, min_focal_items=min_focal)
    else:
        raise ValueError(f"Unsupported dataset in Phase 1: {dataset_name}")

    sub_cfg = protocol["splits"]["validation_subsplits"]
    orders_split, users_df = assign_temporal_splits(
        ds.orders,
        tuning_frac=float(sub_cfg["tuning_frac"]),
        calibration_frac=float(sub_cfg["calibration_frac"]),
        selection_frac=float(sub_cfg["model_selection_frac"]),
        split_seed=int(sub_cfg["split_seed"]),
    )

    m_cfg = protocol["masking"]["regimes"]
    masks_df = build_masks_table(
        orders=orders_split,
        has_add_to_cart_order=ds.has_add_to_cart_order,
        half_ratio=float(m_cfg["half_basket"]["ratio"]),
        main_seed=int(m_cfg["half_basket"]["seed"]),
        extra_half_seeds=tuple(int(s) for s in m_cfg["half_basket"]["extra_seeds"]),
        multi_m=int(m_cfg["leave_multi_m3"]["m"]),
        include_val_masks=True,
    )

    # Training-only global statistics (strictly split == 'train')
    stats = build_training_statistics(orders_split, n_items=len(ds.items), min_cooc_count=2)
    save_training_statistics(stats, out_dir)

    # Save standardized Parquet tables
    ds.items.to_parquet(out_dir / "items.parquet", index=False)
    orders_split.to_parquet(out_dir / "orders.parquet", index=False)
    users_df.to_parquet(out_dir / "users.parquet", index=False)
    masks_df.to_parquet(out_dir / "masks.parquet", index=False)

    # Descriptive summary for Section 5.1
    test_hist = build_user_item_history(orders_split, include_val=True)
    summary = summarize_dataset(dataset_name, ds.items, orders_split, users_df, masks_df, test_hist)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare core datasets for RQ1.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["instacart", "complete_journey"],
        choices=["instacart", "complete_journey"],
    )
    args = parser.parse_args()

    protocol = yaml.safe_load((PROJECT_ROOT / "configs" / "protocol.yaml").read_text(encoding="utf-8"))
    for ds_name in args.datasets:
        prepare_one_dataset(ds_name, protocol)


if __name__ == "__main__":
    main()
