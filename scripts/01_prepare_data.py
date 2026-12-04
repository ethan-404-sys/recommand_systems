"""Step 1: Clean datasets, build leakage-free temporal splits, 3 holdout mask regimes, and training-only stats."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

from slate_basket.data.datasets import (
    _hm_input_pair, _hm_integer_ids, _hm_projected_batches,
    SUPPORTED_DATASETS, load_complete_journey, load_hm_fashion, load_instacart, load_online_retail_ii,
)
from slate_basket.data.masking import build_masks_table
from slate_basket.data.splits import assign_temporal_splits
from slate_basket.data.statistics import (
    build_training_statistics,
    build_user_item_history,
    save_training_statistics,
)
from slate_basket.io import atomic_output_path, atomic_write_json, atomic_write_parquet

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _hm_category_names(raw_dir: Path, items: pd.DataFrame) -> pd.DataFrame:
    # The loader exposes normalized article IDs and category codes, not the
    # raw type name. product_name is composite text and cannot recover it.
    _, articles_path = _hm_input_pair(raw_dir)
    articles = pd.concat(_hm_projected_batches(articles_path, ["article_id", "product_type_name"]), ignore_index=True)
    articles["orig_product_id"] = _hm_integer_ids(articles["article_id"])
    names = items[["orig_product_id", "category_id"]].merge(
        articles[["orig_product_id", "product_type_name"]], on="orig_product_id", validate="one_to_one",
    )
    names["category_name"] = names["product_type_name"].str.replace(r"\s+", " ", regex=True).str.strip()
    named = names.loc[names["category_name"].fillna("").ne("")]
    # Prefer the most common native name among transacted articles, breaking
    # ties lexically for reproducibility when a type has inconsistent labels.
    categories = named.groupby("category_id", sort=True)["category_name"].agg(lambda s: s.mode().iat[0])
    if len(categories) != items["category_id"].nunique():
        raise ValueError("H&M catalog has a category without a native product_type_name")
    return categories.reset_index()


def _verify_hm_test_masks(users: pd.DataFrame, masks: pd.DataFrame, expected_masks: set[str]) -> None:
    if users.empty or "user_id" not in users or users["user_id"].isna().any() or not users["user_id"].is_unique:
        raise ValueError("H&M users must have nonempty, nonnull, unique user_id values")
    if not {"split", "mask_id", "user_id", "order_id"} <= set(masks.columns):
        raise ValueError("H&M masks are missing test key columns")
    test_masks = masks.loc[masks["split"].eq("test"), ["mask_id", "user_id", "order_id"]]
    eligible = pd.Index(users["user_id"])
    for mask_id in sorted(expected_masks | set(masks["mask_id"].dropna())):
        keys = test_masks.loc[test_masks["mask_id"].eq(mask_id), ["user_id", "order_id"]]
        if keys.empty or keys.isna().any().any() or keys.duplicated().any():
            raise ValueError(f"H&M {mask_id} test keys must be nonempty, nonnull and unique (user_id, order_id)")
        test_users = pd.Index(keys["user_id"])
        missing = int((~eligible.isin(test_users)).sum())
        extra = int((~test_users.isin(eligible)).sum())
        if not test_users.is_unique or missing or extra:
            raise ValueError(
                f"H&M {mask_id} must have exactly one test row per eligible user "
                f"({missing} missing, {extra} extra, {len(test_users) - test_users.nunique()} repeated users)"
            )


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


def prepare_one_dataset(
    dataset_name: str,
    protocol: dict,
    *,
    bge_model_dir: Path | None = None,
    n_pseudo_categories: int = 100,
    n_coarse_categories: int = 20,
) -> dict:
    raw_dir = PROJECT_ROOT / "data" / "raw" / dataset_name
    out_dir = PROJECT_ROOT / "data" / "processed" / dataset_name

    min_focal = int(protocol["splits"]["min_focal_order_items"])
    print(f"\n=== Preparing dataset: {dataset_name} (min_focal_items={min_focal}) ===", flush=True)

    if dataset_name == "instacart":
        ds = load_instacart(raw_dir, min_focal_items=min_focal)
    elif dataset_name == "complete_journey":
        ds = load_complete_journey(raw_dir, min_focal_items=min_focal)
    elif dataset_name == "online_retail_ii":
        ds = load_online_retail_ii(
            raw_dir, min_focal_items=min_focal, embedding_model_dir=bge_model_dir,
            n_pseudo_categories=n_pseudo_categories, n_coarse_categories=n_coarse_categories,
        )
    elif dataset_name == "hm_fashion":
        ds = load_hm_fashion(raw_dir, min_focal_items=min_focal)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    if ds.orders.empty:
        raise ValueError(f"No eligible customers with a maskable focal order: {dataset_name}")

    sub_cfg = protocol["splits"]["validation_subsplits"]
    orders_split, users_df = assign_temporal_splits(
        ds.orders,
        tuning_frac=float(sub_cfg["tuning_frac"]),
        calibration_frac=float(sub_cfg["calibration_frac"]),
        selection_frac=float(sub_cfg["model_selection_frac"]),
        split_seed=int(sub_cfg["split_seed"]),
    )

    m_cfg = protocol["masking"]["regimes"]
    extra_seeds = tuple(int(s) for s in m_cfg["half_basket"]["extra_seeds"])
    multi_m = int(m_cfg["leave_multi_m3"]["m"])
    masks_df = build_masks_table(
        orders=orders_split,
        has_add_to_cart_order=ds.has_add_to_cart_order,
        half_ratio=float(m_cfg["half_basket"]["ratio"]),
        main_seed=int(m_cfg["half_basket"]["seed"]),
        extra_half_seeds=extra_seeds,
        multi_m=multi_m,
        include_val_masks=True,
    )

    if dataset_name == "hm_fashion":
        from slate_basket.models.l5_llm.semantic_ids import encode_item_texts

        expected_masks = {"leave_one", f"leave_multi_m{multi_m}", "half_basket_main"}
        expected_masks.update(f"half_basket_extra_{i}" for i in range(1, len(extra_seeds) + 1))
        _verify_hm_test_masks(users_df, masks_df, expected_masks)
        hm_categories = _hm_category_names(raw_dir, ds.items)
        # Finish validation and encoding before writing processed artifacts.
        model_dir = bge_model_dir or PROJECT_ROOT / "data" / "models" / "bge-base-en-v1.5"
        hm_embeddings = encode_item_texts(ds.items[["product_name"]], model_dir, batch_size=256)

    # Training-only global statistics (strictly split == 'train')
    stats = build_training_statistics(orders_split, n_items=len(ds.items), min_cooc_count=2)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_training_statistics(stats, out_dir)

    # Save standardized Parquet tables
    atomic_write_parquet(out_dir / "items.parquet", ds.items)
    atomic_write_parquet(out_dir / "orders.parquet", orders_split)
    atomic_write_parquet(out_dir / "users.parquet", users_df)
    atomic_write_parquet(out_dir / "masks.parquet", masks_df)
    if dataset_name == "hm_fashion":
        atomic_write_parquet(out_dir / "category_names.parquet", hm_categories)
        for mask_id in ("half_basket_main", "leave_one", f"leave_multi_m{multi_m}"):
            atomic_write_parquet(out_dir / f"masks_{mask_id}.parquet", masks_df.loc[masks_df["mask_id"].eq(mask_id)])
        with atomic_output_path(out_dir / "item_embeddings.npy") as staged:
            np.save(staged, hm_embeddings)

    # Descriptive summary for Section 5.1
    test_hist = build_user_item_history(orders_split, include_val=True)
    summary = summarize_dataset(dataset_name, ds.items, orders_split, users_df, masks_df, test_hist)
    atomic_write_json(out_dir / "summary.json", summary, trailing_newline=False)

    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare core datasets for RQ1.")
    dataset_args = parser.add_mutually_exclusive_group()
    dataset_args.add_argument(
        "--datasets",
        nargs="+",
        default=["instacart", "complete_journey"],
        choices=SUPPORTED_DATASETS,
    )
    dataset_args.add_argument("--dataset", choices=SUPPORTED_DATASETS)
    parser.add_argument("--bge-model-dir", type=Path, help="Local BGE weights for Online Retail II or H&M")
    parser.add_argument("--pseudo-categories", type=int, default=100, help="Online Retail II fine cluster count")
    parser.add_argument("--coarse-categories", type=int, default=20, help="Online Retail II coarse cluster count")
    args = parser.parse_args()
    if min(args.pseudo_categories, args.coarse_categories) < 1:
        parser.error("Category counts must be positive")

    protocol = yaml.safe_load((PROJECT_ROOT / "configs" / "protocol.yaml").read_text(encoding="utf-8"))
    for ds_name in ([args.dataset] if args.dataset else args.datasets):
        prepare_one_dataset(
            ds_name, protocol, bge_model_dir=args.bge_model_dir,
            n_pseudo_categories=args.pseudo_categories, n_coarse_categories=args.coarse_categories,
        )


if __name__ == "__main__":
    main()
