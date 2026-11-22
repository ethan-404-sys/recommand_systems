"""Step 6 (Phase 1): Run Study 1 (RQ1 / H1) analysis and render Figures 4 & 5 from stored slates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pandas as pd

from slate_basket.analysis.study1_misalignment import run_study1_analysis, score_stored_slates
from slate_basket.data.statistics import build_user_item_history, load_training_statistics
from slate_basket.evaluation.slate_store import load_slates
from slate_basket.visualization.make_figures import plot_fig4_rank_bump, plot_fig5_equal_hits

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Study 1 (RQ1) analysis and figures from stored slates.")
    parser.add_argument("--dataset", required=True, choices=["instacart", "complete_journey"])
    parser.add_argument("--pool-tag", default="main_N200")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    args = parser.parse_args()

    proc_dir = PROJECT_ROOT / "data" / "processed" / args.dataset
    pool_dir = PROJECT_ROOT / "data" / "pools" / args.dataset
    slate_path = PROJECT_ROOT / "outputs" / "slates" / args.dataset / f"slates_phase1_{args.pool_tag}_seed{args.seed}.parquet"
    table_dir = PROJECT_ROOT / "outputs" / "tables" / args.dataset
    fig_dir = PROJECT_ROOT / "outputs" / "figures" / args.dataset

    items_df = pd.read_parquet(proc_dir / "items.parquet")
    orders_df = pd.read_parquet(proc_dir / "orders.parquet")
    users_df = pd.read_parquet(proc_dir / "users.parquet")
    masks_df = pd.read_parquet(proc_dir / "masks.parquet")
    pools_df = pd.read_parquet(pool_dir / f"pools_{args.pool_tag}.parquet")
    slates_df = load_slates(slate_path)
    stats = load_training_statistics(proc_dir)

    item_to_cat = dict(zip(items_df["item_idx"].to_numpy(), items_df["category_id"].to_numpy()))
    item_to_price = (
        dict(zip(items_df["item_idx"].to_numpy(), items_df["mean_price"].to_numpy()))
        if items_df["mean_price"].notna().any()
        else None
    )

    val_hist = build_user_item_history(orders_df, include_val=False)
    test_hist = build_user_item_history(orders_df, include_val=True)

    val_scored = score_stored_slates(
        slates_df[slates_df["split"] == "val"], masks_df, item_to_cat, val_hist, stats, item_to_price, k=args.k
    )
    test_scored = score_stored_slates(
        slates_df[slates_df["split"] == "test"], masks_df, item_to_cat, test_hist, stats, item_to_price, k=args.k
    )
    per_order_df = pd.concat([val_scored, test_scored], ignore_index=True)

    metrics_path = PROJECT_ROOT / "outputs" / "metrics" / f"per_order_phase1_{args.dataset}_{args.pool_tag}_seed{args.seed}.parquet"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    per_order_df.to_parquet(metrics_path, index=False)

    summary = run_study1_analysis(
        dataset_name=args.dataset,
        per_order_df=per_order_df,
        pools_df=pools_df,
        users_df=users_df,
        out_dir=table_dir,
        k=args.k,
        n_bootstrap=args.n_bootstrap,
    )

    # Render Figures 4 & 5 for multi-item regimes (half_basket_main and leave_multi_m3)
    summary_json = table_dir / f"study1_summary_{args.dataset}.json"
    for mask_id in ["half_basket_main", "leave_multi_m3"]:
        t5 = table_dir / f"table5_{args.dataset}_{mask_id}.csv"
        if t5.exists():
            plot_fig4_rank_bump(
                t5,
                summary_json,
                mask_id=mask_id,
                out_path=fig_dir / f"fig4_rank_bump_{args.dataset}_{mask_id}.png",
                title_prefix=f"[{args.dataset}] ",
            )
            plot_fig5_equal_hits(
                table_dir / f"fig5_equal_hits_{args.dataset}_{mask_id}.csv",
                out_path=fig_dir / f"fig5_equal_hits_{args.dataset}_{mask_id}.png",
                title_prefix=f"[{args.dataset} | {mask_id}] ",
            )

    print(f"\n=== Study 1 (RQ1) Summary: {args.dataset} ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
