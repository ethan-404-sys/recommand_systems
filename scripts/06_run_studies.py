"""Step 6: Study 1 and optional Study 2, Study 3 Panel B, and Section 8."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import pandas as pd

from slate_basket.analysis.study1_misalignment import run_study1_analysis, score_stored_slates
from slate_basket.data.datasets import SUPPORTED_DATASETS
from slate_basket.data.statistics import build_user_item_history, load_training_statistics
from slate_basket.evaluation.diagnostics import run_pre_analysis_checks
from slate_basket.evaluation.inference import paired_user_bootstrap_ci
from slate_basket.evaluation.slate_store import load_slates, save_slates
from slate_basket.models.l4_generative.ar_diagnostics import (
    ar_joint_coverage_select,
    ar_marginal_coverage_select,
    ar_marginal_topk_select,
)
from slate_basket.models.l4_generative.ar_gen import ARGenRecommender
from slate_basket.verify import resolve_slates_path
from slate_basket.visualization.make_figures import plot_fig4_rank_bump, plot_fig5_equal_hits

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRIMARY_K = 10
PANEL_B_SEED = 202605
PANEL_B_CONTRASTS = (
    ("AR-Static", "BCT"),
    ("AR-Gen", "AR-Static"),
    ("AR-Marginal-Coverage", "AR-Marginal-TopK"),
    ("AR-Joint-Coverage", "AR-Marginal-Coverage"),
    ("AR-Gen", "AR-Joint-Coverage"),
)


def _run_ar_panel_b(
    args, ar_gen, masks_df, pools_df, per_order_df, test_hist, item_to_cat, stats,
    slate_dir, slates_tag, table_dir,
) -> None:
    """Compare decision rules on the same sampled orders and predictor draws."""
    order_keys = ["user_id", "order_id"]
    keys = ["split", "mask_id", *order_keys]
    focal = masks_df.loc[
        masks_df["split"].eq("test") & masks_df["mask_id"].eq("half_basket_main"),
        [*keys, "observed_items"],
    ].sort_values(order_keys)
    if focal.empty:
        raise ValueError("Study 3 Panel B needs focal test orders")
    if len(focal) > args.panel_b_orders:
        focal = focal.sample(n=args.panel_b_orders, random_state=PANEL_B_SEED).sort_values(order_keys)
    focal = focal.merge(pools_df[[*keys, "candidate_pool"]], on=keys, how="left", validate="one_to_one")
    if focal["candidate_pool"].isna().any():
        raise ValueError("Study 3 Panel B orders must have matching frozen pools")

    print(f"Study 3 Panel B: sampling {args.panel_b_samples} missing sets for {len(focal):,} test orders.", flush=True)
    started = time.perf_counter()
    samples = ar_gen.sample_missing_sets_batch(
        [test_hist.get(user, {}) for user in focal["user_id"]],
        focal["observed_items"].tolist(), focal["candidate_pool"].tolist(),
        n_samples=args.panel_b_samples, seed=PANEL_B_SEED, batch_size=512,
    )
    sampling_ms = (time.perf_counter() - started) * 1000.0 / len(focal)
    rows = []
    for order, draws in zip(focal.itertuples(index=False), samples, strict=True):
        pool = order.candidate_pool
        for method, selector, inputs in (
            ("AR-Marginal-TopK", ar_marginal_topk_select, (pool, draws)),
            ("AR-Marginal-Coverage", ar_marginal_coverage_select, (pool, item_to_cat, draws)),
            ("AR-Joint-Coverage", ar_joint_coverage_select, (pool, item_to_cat, draws)),
        ):
            started = time.perf_counter()
            slate = selector(*inputs, k=PRIMARY_K)
            rows.append({
                "dataset": args.dataset, "split": order.split, "mask_id": order.mask_id,
                "user_id": order.user_id, "order_id": order.order_id, "method": method, "level": "L4",
                "checkpoint": f"ar_gen_seed{args.seed}", "seed": args.seed, "pool_id": args.pool_tag,
                "k": PRIMARY_K, "slate": slate, "latency_ms": sampling_ms + (time.perf_counter() - started) * 1000.0,
                # One autoregressive step per item and one terminal EOS unless the rollout hit the cap.
                "forward_passes": sum(min(len(draw) + 1, 16) for draw in draws),
            })
    path = slate_dir / f"slates_{slates_tag}_panel_b_{args.pool_tag}_seed{args.seed}.parquet"
    save_slates(pd.DataFrame.from_records(rows), path)
    diagnostic_slates = load_slates(path)
    cohort_masks = masks_df.merge(focal[keys], on=keys, validate="one_to_one")
    checks = run_pre_analysis_checks(diagnostic_slates, cohort_masks, focal, k_check=PRIMARY_K)
    if not all(check["passed"] for check in checks.values()):
        raise ValueError(f"Study 3 Panel B slate diagnostics failed: {checks}")
    scored = score_stored_slates(diagnostic_slates, cohort_masks, item_to_cat, test_hist, stats, k=PRIMARY_K)
    base = per_order_df.loc[per_order_df["method"].isin(["BCT", "AR-Static", "AR-Gen"])].merge(focal[keys], on=keys)
    paired = pd.concat([base, scored], ignore_index=True).pivot(
        index=order_keys, columns="method", values=["recall", "catcov"],
    )
    methods = list(dict.fromkeys(m for contrast in PANEL_B_CONTRASTS for m in contrast))
    if len(paired) != len(focal) or set(paired["recall"].columns) != set(methods) or paired.isna().any().any():
        raise ValueError("Study 3 Panel B needs all six methods on the same test orders")

    users = paired.groupby(level="user_id").mean()
    contrasts = []
    for a, b in PANEL_B_CONTRASTS:
        row = {"method_a": a, "method_b": b, "n_orders": len(focal), "n_users": len(users), "k": PRIMARY_K}
        for metric in ("recall", "catcov"):
            ci = paired_user_bootstrap_ci(users[metric][a], users[metric][b], n_resamples=args.n_bootstrap)
            row.update({f"{metric}_delta_{key}": value for key, value in ci.items()})
        contrasts.append(row)
    csv_path = table_dir / f"table9_panel_b_{args.dataset}.csv"
    pd.DataFrame(contrasts).to_csv(csv_path, index=False)
    summary = {
        "dataset": args.dataset, "pool_tag": args.pool_tag, "seed": args.seed, "slates_tag": slates_tag,
        "mask_id": "half_basket_main", "k": PRIMARY_K, "n_test_orders": len(focal), "n_users": len(users),
        "n_samples_per_order": args.panel_b_samples, "sampling_seed": PANEL_B_SEED, "n_bootstrap": args.n_bootstrap,
        "methods": {m: {metric: float(paired[metric][m].mean()) for metric in ("recall", "catcov")} for m in methods},
        "contrasts": contrasts, "diagnostic_slates": str(path),
    }
    (table_dir / f"study3_panel_b_{args.dataset}.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    print(f"Saved Study 3 Panel B: {csv_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Study 1 and optional Phase 2 analyses from stored slates.")
    parser.add_argument("--dataset", required=True, choices=SUPPORTED_DATASETS)
    parser.add_argument("--pool-tag", default="main_N200")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--slates-tag", help="Default: prefer stored phase2 slates over phase1.")
    parser.add_argument("--k", type=int, default=10, help="Study 2 main budget; Study 1 uses K=10.")
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--run-study2", action="store_true")
    parser.add_argument("--run-sec8", action="store_true")
    parser.add_argument("--run-ar-diagnostics", action="store_true")
    parser.add_argument("--panel-b-orders", type=int, default=5000)
    parser.add_argument("--panel-b-samples", type=int, default=256)
    args = parser.parse_args()
    if args.k < 1 or args.n_bootstrap < 2 or min(args.panel_b_orders, args.panel_b_samples) < 1:
        parser.error("budgets and sample counts must be positive; bootstraps must be at least 2")

    proc_dir = PROJECT_ROOT / "data" / "processed" / args.dataset
    pool_dir = PROJECT_ROOT / "data" / "pools" / args.dataset
    slate_dir = PROJECT_ROOT / "outputs" / "slates" / args.dataset
    slates_tag, slate_path = resolve_slates_path(slate_dir, args.pool_tag, args.seed, args.slates_tag)
    table_dir = PROJECT_ROOT / "outputs" / "tables" / args.dataset
    fig_dir = PROJECT_ROOT / "outputs" / "figures" / args.dataset
    if args.seed != 13:
        table_dir /= f"seed{args.seed}"
        fig_dir /= f"seed{args.seed}"
    ckpt_dir = PROJECT_ROOT / "outputs" / "checkpoints" / args.dataset
    ar_path = ckpt_dir / f"ar_gen_seed{args.seed}.pt"
    if args.run_ar_diagnostics and not ar_path.is_file():
        parser.error(f"--run-ar-diagnostics requires {ar_path}")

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
        slates_df[slates_df["split"] == "val"], masks_df, item_to_cat, val_hist, stats, item_to_price, k=PRIMARY_K
    )
    test_scored = score_stored_slates(
        slates_df[slates_df["split"] == "test"], masks_df, item_to_cat, test_hist, stats, item_to_price, k=PRIMARY_K
    )
    per_order_df = pd.concat([val_scored, test_scored], ignore_index=True)

    metrics_path = PROJECT_ROOT / "outputs" / "metrics" / f"per_order_{slates_tag}_{args.dataset}_{args.pool_tag}_seed{args.seed}.parquet"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    per_order_df.to_parquet(metrics_path, index=False)

    summary = run_study1_analysis(
        dataset_name=args.dataset,
        per_order_df=per_order_df,
        pools_df=pools_df,
        users_df=users_df,
        out_dir=table_dir,
        k=PRIMARY_K,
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

    if args.run_study2:
        from slate_basket.analysis.study2_structure import run_study2_analysis

        study2 = run_study2_analysis(
            dataset_name=args.dataset, slates_df=slates_df, masks_df=masks_df, pools_df=pools_df,
            orders_df=orders_df, item_to_cat=item_to_cat, stats=stats, out_table_dir=table_dir,
            out_fig_dir=fig_dir, k=args.k, max_k=20, n_bootstrap=args.n_bootstrap,
        )
        print(f"Study 2: {study2['n_test_orders']:,} orders; Fig 7 budgets {study2['slot_budgets']}.", flush=True)

    run_sec8 = args.run_sec8 and args.dataset == "complete_journey"
    ar_gen = ARGenRecommender.load(ar_path) if (args.run_ar_diagnostics or run_sec8) and ar_path.is_file() else None
    if args.run_ar_diagnostics:
        _run_ar_panel_b(args, ar_gen, masks_df, pools_df, per_order_df, test_hist, item_to_cat, stats,
                        slate_dir, slates_tag, table_dir)
    if run_sec8:
        from slate_basket.analysis.economic_value import (
            prepare_complete_journey_simulation_orders,
            run_economic_value_analysis,
        )
        from slate_basket.models.l1_independent.bct import BCTRecommender

        bct = BCTRecommender.load(ckpt_dir / f"bct_seed{args.seed}.pt")
        simulation_orders = prepare_complete_journey_simulation_orders(pools_df, masks_df, orders_df, users_df, bct)
        del bct
        promo_slate_dir = slate_dir if args.seed == 13 else slate_dir / f"seed{args.seed}"
        sec8 = run_economic_value_analysis(
            per_order_df, simulation_orders, PROJECT_ROOT / "data" / "raw" / args.dataset,
            proc_dir / "items.parquet", table_dir, out_slate_dir=promo_slate_dir, out_fig_dir=fig_dir,
            ar_gen=ar_gen, ar_user_history=test_hist, k=PRIMARY_K, n_bootstrap=args.n_bootstrap,
        )
        print(f"Section 8: {sec8['n_test_orders']:,} orders; Figure 12 -> {sec8['artifacts']['figure']}", flush=True)


if __name__ == "__main__":
    main()
