"""Step 2: Build frozen shared candidate pools A (N=200/500, with or without BCT) and record ceilings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from slate_basket.data.statistics import build_user_item_history, load_training_statistics
from slate_basket.models.l1_independent.bct import BCTRecommender
from slate_basket.retrieval.ceilings import compute_pool_ceilings
from slate_basket.retrieval.pool_builder import build_candidate_pool_for_order

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _select_eval_users(users_df: pd.DataFrame, max_users: int | None, seed: int = 202603) -> set[str]:
    if max_users is None or max_users >= len(users_df):
        return set(users_df["user_id"].tolist())
    # Stratified sample preserving val_role proportions (tuning / calibration / selection)
    rng = np.random.default_rng(seed)
    chosen: list[str] = []
    for _, grp in users_df.groupby("val_role", sort=True):
        frac = len(grp) / len(users_df)
        n_take = max(1, int(round(max_users * frac)))
        u_arr = np.sort(grp["user_id"].to_numpy())
        pick = rng.choice(u_arr, size=min(n_take, len(u_arr)), replace=False)
        chosen.extend(pick.tolist())
    return set(chosen)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build frozen shared candidate pools and record ceilings.")
    parser.add_argument("--dataset", required=True, choices=["instacart", "complete_journey"])
    parser.add_argument("--pool-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=13, help="BCT checkpoint seed for retriever blend")
    parser.add_argument("--no-bct", action="store_true", help="Exclude BCT component (sensitivity check)")
    parser.add_argument(
        "--masks",
        nargs="+",
        default=["leave_one", "leave_multi_m3", "half_basket_main"],
        help="Mask regimes to build candidate pools for",
    )
    parser.add_argument(
        "--max-users",
        type=int,
        default=None,
        help="Optional stratified user cap for fast local iteration (default: all eligible users)",
    )
    args = parser.parse_args()

    proc_dir = PROJECT_ROOT / "data" / "processed" / args.dataset
    pool_dir = PROJECT_ROOT / "data" / "pools" / args.dataset
    pool_dir.mkdir(parents=True, exist_ok=True)

    items_df = pd.read_parquet(proc_dir / "items.parquet")
    orders_df = pd.read_parquet(proc_dir / "orders.parquet")
    users_df = pd.read_parquet(proc_dir / "users.parquet")
    masks_df = pd.read_parquet(proc_dir / "masks.parquet")
    stats = load_training_statistics(proc_dir)

    item_to_cat = dict(zip(items_df["item_idx"].to_numpy(), items_df["category_id"].to_numpy()))
    top_popular_items = np.argsort(-stats.item_order_counts, kind="mergesort").astype(np.int32)

    eval_users = _select_eval_users(users_df, args.max_users)
    sub_masks = masks_df[
        masks_df["user_id"].isin(eval_users) & masks_df["mask_id"].isin(args.masks)
    ].reset_index(drop=True)

    # Zero-leakage histories: val uses train-only; test uses train+val (Sec. 4.2)
    val_hist = build_user_item_history(orders_df, include_val=False)
    test_hist = build_user_item_history(orders_df, include_val=True)

    bct: BCTRecommender | None = None
    pool_tag = f"nobct_N{args.pool_size}" if args.no_bct else f"main_N{args.pool_size}"
    if not args.no_bct:
        bct_path = PROJECT_ROOT / "outputs" / "checkpoints" / args.dataset / f"bct_seed{args.seed}.pt"
        if not bct_path.exists():
            raise FileNotFoundError(
                f"BCT checkpoint not found at {bct_path}. Run scripts/03_train_models.py first or pass --no-bct."
            )
        bct = BCTRecommender.load(bct_path)

    print(
        f"=== Building shared candidate pool [{pool_tag}] for {args.dataset}: "
        f"{len(eval_users):,} users, {len(sub_masks):,} masked orders ===",
        flush=True,
    )

    # Compute BCT top-catalog candidates in fast batches when enabled
    bct_top_items: np.ndarray | None = None
    bct_top_scores: np.ndarray | None = None
    if bct is not None:
        hist_list = [
            (val_hist.get(r.user_id, {}) if r.split == "val" else test_hist.get(r.user_id, {}))
            for r in sub_masks.itertuples(index=False)
        ]
        obs_list = [list(r.observed_items) for r in sub_masks.itertuples(index=False)]
        bct_top_items, bct_top_scores = bct.topk_catalog_batch(
            hist_list, obs_list, top_n=args.pool_size + 50, batch_size=256
        )

    records: list[dict] = []
    for idx, r in enumerate(sub_masks.itertuples(index=False)):
        u_hist = val_hist.get(r.user_id, {}) if r.split == "val" else test_hist.get(r.user_id, {})
        pool = build_candidate_pool_for_order(
            user_hist_freq=u_hist,
            observed_items=r.observed_items,
            stats=stats,
            top_popular_items=top_popular_items,
            pool_size=args.pool_size,
            bct_top_items=bct_top_items[idx] if bct_top_items is not None else None,
            bct_top_scores=bct_top_scores[idx] if bct_top_scores is not None else None,
        )
        # Hard leakage / exclusion check: pool must never contain observed items O
        obs_set = set(int(x) for x in r.observed_items)
        assert obs_set.isdisjoint(pool), "Candidate pool contains observed items!"
        assert len(pool) == args.pool_size, f"Expected pool size {args.pool_size}, got {len(pool)}"

        ceil = compute_pool_ceilings(r.target_items, pool, item_to_cat, k=10)
        records.append(
            {
                "split": r.split,
                "user_id": r.user_id,
                "order_id": r.order_id,
                "mask_id": r.mask_id,
                "pool_id": pool_tag,
                "candidate_pool": pool,
                **ceil,
            }
        )

    pools_df = pd.DataFrame.from_records(records)
    out_path = pool_dir / f"pools_{pool_tag}.parquet"
    pools_df.to_parquet(out_path, index=False)

    # Print ceiling summary on test split
    summary = {}
    test_p = pools_df[pools_df["split"] == "test"]
    for mid, grp in test_p.groupby("mask_id", sort=True):
        summary[str(mid)] = {
            "n_orders": int(len(grp)),
            "target_in_pool_rate": float(grp["target_in_pool_rate"].mean()),
            "attainable_hits_k10": float(grp["attainable_hits"].mean()),
            "attainable_recall_k10": float(grp["attainable_recall"].mean()),
            "attainable_covered_categories_k10": float(grp["attainable_covered_categories"].mean()),
            "attainable_catcov_k10": float(grp["attainable_catcov"].mean()),
        }
    (pool_dir / f"ceilings_{pool_tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved pools -> {out_path}")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
