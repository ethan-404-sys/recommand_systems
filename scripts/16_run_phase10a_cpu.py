#!/usr/bin/env python3
"""Run Phase 10A on a CPU compute node; verify completed artifacts from the login node."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
COHORTS = {"instacart": 108_963, "online_retail_ii": 2_770, "complete_journey": 1_590}
DISPLAY = {"instacart": "Instacart", "online_retail_ii": "Online Retail II",
           "complete_journey": "Complete Journey"}
BASE_SLATES = "slates_phase3_l4_main_N200_seed13.parquet"
L5_SLATES = ("slates_l5_qwen1p5b_full_main_N200_seed13.parquet",
             "slates_l5_covrl_qwen1p5b_full_main_N200_seed13.parquet")
IC_SLATES = "slates_phase4_l5_qwen1p5b_full108k.parquet"
PNG_NAMES = ("fig11_history_novelty.png", "fig11b_selective_routing.png", "fig12_value_sensitivity.png")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Check tables, figures and summaries; no analysis")
    parser.add_argument("--expected-job-id", help="With --verify-only, require summaries from this Slurm job")
    parser.add_argument("--val-l5-slates", type=Path,
                        help="Reserved for a supervised router once Step 8 generates selection slates")
    args = parser.parse_args(argv)
    if args.expected_job_id and not args.verify_only:
        parser.error("--expected-job-id needs --verify-only")
    if args.val_l5_slates is not None:
        parser.error("--val-l5-slates is reserved for Step 8; Phase 10A never fits a supervised router")
    return args


def tables(dataset):
    pairs = [
        (f"fig11_history_novelty_{dataset}", f"fig11_history_novelty_summary_{dataset}"),
        (f"routing_policy_{dataset}", f"routing_policy_summary_{dataset}"),
    ]
    if dataset == "complete_journey":
        pairs.append(("fig12_value_sensitivity", "fig12_value_sensitivity_summary"))
    return [(ROOT / "outputs/tables" / dataset / f"{table}.csv",
             ROOT / "outputs/tables" / dataset / f"{summary}.json") for table, summary in pairs]


def write_table(pair, frame, summary):
    import numpy as np

    table_path, summary_path = pair
    estimates = frame.loc[frame["n_orders"].gt(0), ["estimate", "estimate_ci_low", "estimate_ci_high"]]
    if not np.isfinite(estimates.to_numpy()).all() or estimates["estimate_ci_low"].gt(estimates["estimate_ci_high"]).any():
        raise ValueError(f"Invalid estimate or CI in a populated slice of {table_path}")
    table_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(table_path, index=False)
    payload = dict(summary, n_table_rows=len(frame), slurm_job_id=os.environ.get("SLURM_JOB_ID"))
    summary_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify(expected_job_id):
    jobs = set()
    summaries = []
    for dataset, n_orders in COHORTS.items():
        for table, summary in tables(dataset):
            info = json.loads(summary.read_text(encoding="utf-8"))
            for key, value in dict(dataset=dataset, n_test_orders=n_orders, seed=13,
                                   pool_id="main_N200", k=10, n_bootstrap=2000).items():
                if info.get(key) != value:
                    raise ValueError(f"{summary}: invalid {key}")
            job_id = info.get("slurm_job_id")
            if not job_id or (expected_job_id and job_id != expected_job_id):
                raise ValueError(f"{summary}: expected Slurm job {expected_job_id or 'ID'}, got {job_id}")
            jobs.add(job_id)
            with table.open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            if not rows or len(rows) != info["n_table_rows"]:
                raise ValueError(f"{table}: CSV row count differs from summary")
            summaries.append(summary)
    written_after = max(p.stat().st_mtime_ns for p in summaries)
    # Stale figures from an earlier allocation cannot satisfy this run's gate.
    for name in PNG_NAMES:
        path = ROOT / "outputs/figures" / name
        with path.open("rb") as stream:
            if stream.read(8) != b"\x89PNG\r\n\x1a\n":
                raise ValueError(f"{path}: not a PNG")
        if path.stat().st_mtime_ns < written_after:
            raise ValueError(f"{path}: older than the job's summaries")
    if len(jobs) != 1:
        raise ValueError("Phase 10A summaries are from different jobs")
    print(f"PHASE10A_VERIFY_PASSED job_id={jobs.pop()} datasets={len(COHORTS)} tables=7 figures=3")


def slates_for(dataset, index, methods):
    import pandas as pd
    from slate_basket.analysis import h4_routing_value as h4

    directory = ROOT / "outputs/slates" / dataset
    files = [BASE_SLATES, IC_SLATES] if dataset == "instacart" else [BASE_SLATES, *L5_SLATES]
    result = {}
    required = dict(dataset=dataset, seed=13, pool_id=h4.POOL)
    l5 = {h4.SFT, h4.COVRL, h4.RERANK}
    source_methods = ([methods - l5, methods & l5] if dataset == "instacart" else
                      [methods - l5, methods & {h4.SFT, h4.RERANK}, methods & {h4.COVRL}])
    for name, requested in zip(files, source_methods, strict=True):
        frame = pd.read_parquet(
            directory / name, columns=[*h4.KEYS, "method", "slate", "k", *required],
            filters=[("split", "==", "test"), ("mask_id", "==", h4.MASK), ("method", "in", sorted(requested))],
        )
        if not all(frame[k].eq(v).all() for k, v in required.items()):
            raise ValueError(f"{name}: nonmatching dataset, seed or pool")
        for method, group in frame.groupby("method"):
            aligned = h4.order_index(group)
            if method in result or not aligned.index.equals(index):
                raise ValueError(f"{name}: duplicate source or mismatched focal orders for {method}")
            result[method] = h4.stored_top_k(aligned)
    if set(result) != set(methods):
        raise ValueError(f"{dataset}: missing stored methods {set(methods) - set(result)}")
    return result, files


def locked_routing(dataset, processed, users, n_items, orders):
    import pandas as pd
    from slate_basket.analysis import h4_routing_value as h4
    from slate_basket.models.l1_independent.bct import BCTRecommender

    keys = ["split", *h4.KEYS]
    pool_path = ROOT / "data/pools" / dataset / f"pools_{h4.POOL}.parquet"
    filters = [("mask_id", "==", h4.MASK), ("split", "in", ["val", "test"])]
    obs = pd.read_parquet(processed / "masks.parquet", columns=[*keys, "observed_items"], filters=filters)
    # The pool artifact also contains target-based ceilings. Do not read those columns.
    pool = pd.read_parquet(pool_path, columns=[*keys, "candidate_pool", "pool_id"], filters=filters)
    if not pool["pool_id"].eq(h4.POOL).all():
        raise ValueError(f"Nonmatching pool ID: {pool_path}")
    val, test = h4.routing_observation_cohorts(obs, users, orders)
    checkpoint = ROOT / "outputs/checkpoints" / dataset / "bct_seed13.pt"
    bct = BCTRecommender.load(checkpoint, device="cpu")
    if bct.seed != 13 or bct.n_items != n_items or str(bct.device) != "cpu":
        raise ValueError(f"{checkpoint}: expected seed-13 CPU BCT on the frozen catalog")

    def build(sub, split, history, lengths):
        sub = sub.merge(pool, on=keys, how="left", validate="one_to_one")
        if not sub["candidate_pool"].map(lambda p: p is not None and hasattr(p, "__len__") and len(p) == 200).all():
            raise ValueError(f"{dataset}: missing or wrong-sized frozen {split} N200 pools")
        return h4.observable_features(sub, history, lengths, bct.score_batch_candidates)

    # Fit before even scoring the test observations, and before reading any test targets.
    # Deterministic +1 protocol offset: every eligible user has exactly 1 val order between
    # train and test, so aligning val selection counts to (N_train + 1) prevents 0%-call collapse
    # on low-minimum datasets without inspecting any test observation or target.
    train_history, train_lengths = h4.prefocal_history(orders, split="val")
    aligned_val_lengths = {u: c + 1 for u, c in train_lengths.items()}
    fit = h4.fit_routing_thresholds(build(val, "val", train_history, aligned_val_lengths))
    del train_history, train_lengths, aligned_val_lengths
    test_history, test_lengths = h4.prefocal_history(orders, split="test")
    decisions = h4.apply_routing_thresholds(build(test, "test", test_history, test_lengths), fit)
    return decisions, fit, test_history, test_lengths, str(checkpoint.relative_to(ROOT))


def table5_latencies(dataset):
    import numpy as np
    import pandas as pd
    from slate_basket.analysis import h4_routing_value as h4

    name = (f"table5_phase4_l5_qwen1p5b_full108k_{dataset}.csv" if dataset == "instacart"
            else f"table5_l5_covrl_stage_qwen1p5b_full_{dataset}.csv")
    path = ROOT / "outputs/tables" / dataset / name
    raw = pd.read_csv(path)
    methods = {*h4.CHEAP, h4.COVRL}
    rows = raw.loc[raw["method"].isin(methods) & raw["k"].eq(h4.K)].set_index("method")
    if (not rows.index.is_unique or set(rows.index) != methods or not rows["n_orders"].eq(COHORTS[dataset]).all()
            or not np.isfinite(rows["p50_latency_ms"]).all() or not rows["p50_latency_ms"].gt(0).all()):
        raise ValueError(f"{path}: missing full-cohort p50 cost anchors")
    return rows["p50_latency_ms"].to_dict(), str(path.relative_to(ROOT))


def analyze_dataset(dataset):
    import numpy as np
    import pandas as pd
    from slate_basket.analysis import h4_routing_value as h4

    processed = ROOT / "data/processed" / dataset
    items = pd.read_parquet(processed / "items.parquet")
    users = pd.read_parquet(processed / "users.parquet", columns=["user_id", "val_role", "history_order_count"])
    n = COHORTS[dataset]
    if len(users) != n or not users["user_id"].is_unique or not users["val_role"].isin(
        ["tuning", "calibration", "selection"]
    ).all():
        raise ValueError(f"{dataset}: wrong user cohort or validation roles")
    categories = dict(zip(items["item_idx"], items["category_id"], strict=True))
    orders = pd.read_parquet(processed / "orders.parquet", columns=[*h4.KEYS, "items", "split"],
                             filters=[("split", "in", ["train", "val"])])
    print(f"{dataset}: CPU BCT observable features, then lock/apply selection cutoffs", flush=True)
    decisions, fit, history, lengths, checkpoint = locked_routing(dataset, processed, users, len(items), orders)
    counts = users["user_id"].map(lengths)
    if not counts.eq(users["history_order_count"]).all():
        raise ValueError(f"{dataset}: history length differs from processed test-time convention")
    targets = h4.order_index(pd.read_parquet(
        processed / "masks.parquet", columns=[*h4.KEYS, "target_items"],
        filters=[("split", "==", "test"), ("mask_id", "==", h4.MASK)],
    ))["target_items"]
    if not targets.index.equals(decisions.index):
        raise ValueError(f"{dataset}: locked test cohort differs from outcome cohort")
    methods = set(h4.H4_METHODS)
    if dataset == "complete_journey":
        methods.update(m for m in h4.VALUE_METHODS if m != "Pool-prefix@10")
    slates, files = slates_for(dataset, targets.index, methods)
    if dataset == "complete_journey":
        cj_pools = h4.order_index(pd.read_parquet(
            ROOT / "data/pools" / dataset / f"pools_{h4.POOL}.parquet",
            columns=[*h4.KEYS, "candidate_pool"],
            filters=[("split", "==", "test"), ("mask_id", "==", h4.MASK)],
        ))["candidate_pool"]
        if not cj_pools.index.equals(targets.index):
            raise ValueError("CJ Pool-prefix@10 index mismatch")
        slates["Pool-prefix@10"] = cj_pools.map(lambda p: [int(x) for x in p[:h4.K]])
    common = dict(dataset=dataset, n_test_orders=n, seed=13, pool_id=h4.POOL, mask_id=h4.MASK,
                  k=h4.K, n_bootstrap=h4.BOOTSTRAPS, bootstrap_seed=h4.BOOT_SEED,
                  slate_rule="First ten items in stored rank order; no slate regeneration",
                  inference="95% percentile intervals, paired within order and resampled by user")
    outputs = tables(dataset)
    with np.load(processed / "train_stats.npz") as stats:
        train_counts = stats["item_order_counts"]
        cutoff = h4.popularity_cutoff(train_counts)
        if (len(train_counts) != len(items) or int(stats["n_train_orders"][0]) != orders["split"].eq("train").sum()
                or not np.array_equal(stats["high_pop_mask"], train_counts >= cutoff)):
            raise ValueError(f"{dataset}: novelty cutoff differs from the stored train-only high-pop mask")
    print(f"{dataset}: Fig. 11, paired history and novelty intervals", flush=True)
    focal_lengths = pd.Series(targets.index.get_level_values("user_id").map(lengths), index=targets.index)
    fig11, h_summary = h4.history_novelty_table(targets, slates, categories, history, focal_lengths, train_counts)
    write_table(outputs[0], fig11, dict(common, **h_summary, slate_files=files))
    print(f"{dataset}: Fig. 11b, both cheap arms and exact-budget random baselines", flush=True)
    scores = h4.routing_scores(targets, slates, categories, history)
    latencies, latency_source = table5_latencies(dataset)
    routing = h4.routing_frontier(decisions, scores, latencies)
    candidates = routing.loc[routing["policy"].isin(h4.POLICIES)]
    go_no_go = []
    for (cheap, metric), group in candidates.groupby(["cheap_method", "metric"]):
        go_no_go.append(dict(
            cheap_method=cheap, metric=metric,
            n_positive_vs_all_cheap=int(group["delta_vs_all_cheap"].gt(0).sum()),
            n_ci_above_all_cheap=int(group["delta_vs_all_cheap_ci_low"].gt(0).sum()),
            n_ci_above_all_cheap_and_random=int((group["delta_vs_all_cheap_ci_low"].gt(0)
                                                & group["delta_vs_random_ci_low"].gt(0)).sum()),
        ))
    n_role_selection = int(users["val_role"].eq("selection").sum())
    write_table(outputs[1], routing, dict(
        common, checkpoint=checkpoint, slate_files=files, n_selection=fit.n_selection,
        n_selection_users_total=n_role_selection, n_selection_users_unmaskable=n_role_selection - fit.n_selection,
        cheap_methods=list(h4.CHEAP), expensive_method=h4.COVRL,
        random_draws=h4.RANDOM_DRAWS, random_seed=h4.RANDOM_SEED, tie_seed=h4.TIE_SEED,
        test_tie_seed=h4.TIE_SEED + 1,
        thresholds_source="All mask-eligible half_basket_main orders with val_role=selection, split=val",
        threshold_rule="Top round(r*n) on selection, score plus seeded tie uniform; lock both cutoffs for test",
        locked_cutoffs={p: {str(r): dict(score=c[0], tie_uniform=c[1]) for r, c in cuts.items()}
                        for p, cuts in fit.cutoffs.items()},
        signed_features_order=["negative_history_order_count", "negative_pool_repeat_share", "bct_pool_entropy"],
        selection_feature_mean=list(fit.mean), selection_feature_scale=list(fit.scale),
        composite_weights=[1 / 3] * 3,
        pool_repeat_share="Fraction of frozen N200 pool items in prior item history",
        policy_high_bct_entropy="Normalized softmax entropy of CPU BCT logits over N200",
        random_ci="Bootstrap over paired users, conditional on the average across 200 fixed exact-budget draws",
        explore_recall="Study 1 convention: exclude orders with no new target items",
        p50_table5_source=latency_source, p50_latency_ms=latencies,
        cost_definition="Weighted branch p50 proxy; excludes shared retrieval, CPU router/BCT and serving overhead. "
                        "GPU proxy counts only LLM branch p50, normalized to All-LLM.",
        go_no_go=go_no_go, supervised_router=False,
    ))
    step7_tag = {"online_retail_ii": "step7-or2-full", "instacart": "step7-ic-2k"}.get(dataset)
    if step7_tag:
        s7_path = ROOT / "outputs/slates" / dataset / f"slates_step7_decoder_decomp_{step7_tag}.parquet"
        if s7_path.is_file():
            print(f"{dataset}: Step-7 rep=1.0 CovRL sensitivity routing ({step7_tag})", flush=True)
            s7_df = pd.read_parquet(
                s7_path, columns=[*h4.KEYS, "method", "slate", "k", "latency_ms"],
                filters=[("method", "==", "arm_e_covrl_greedy_prefix_rep1p0")],
            )
            s7_aligned = h4.order_index(s7_df)
            s7_idx = s7_aligned.index
            s7_slates = {m: slates[m].loc[s7_idx] for m in h4.CHEAP}
            s7_slates[h4.COVRL] = h4.stored_top_k(s7_aligned)
            s7_scores = h4.routing_scores(targets.loc[s7_idx], s7_slates, categories, history)
            s7_lat = dict(latencies)
            s7_lat[h4.COVRL] = float(s7_aligned["latency_ms"].median())
            s7_routing = h4.routing_frontier(decisions.loc[s7_idx], s7_scores, s7_lat)
            s7_cands = s7_routing.loc[s7_routing["policy"].isin(h4.POLICIES)]
            s7_gng = [dict(
                cheap_method=ch, metric=met,
                n_positive_vs_all_cheap=int(g["delta_vs_all_cheap"].gt(0).sum()),
                n_ci_above_all_cheap=int(g["delta_vs_all_cheap_ci_low"].gt(0).sum()),
                n_ci_above_all_cheap_and_random=int((g["delta_vs_all_cheap_ci_low"].gt(0)
                                                    & g["delta_vs_random_ci_low"].gt(0)).sum()),
            ) for (ch, met), g in s7_cands.groupby(["cheap_method", "metric"])]
            s7_dir = ROOT / "outputs/tables" / dataset
            write_table(
                (s7_dir / f"routing_policy_rep1p0_{dataset}.csv", s7_dir / f"routing_policy_rep1p0_summary_{dataset}.json"),
                s7_routing,
                dict(common, n_test_orders=len(s7_idx), step7_tag=step7_tag,
                     expensive_method="arm_e_covrl_greedy_prefix_rep1p0",
                     p50_latency_ms=s7_lat, go_no_go=s7_gng,
                     note="Training-matched repetition_penalty=1.0 CovRL routing sensitivity using identical selection-locked cutoffs"),
            )
    value = None
    if dataset == "complete_journey":
        print(f"{dataset}: Fig. 12, train unit price and store-week audit", flush=True)
        transactions = pd.read_csv(ROOT / "data/raw/complete_journey/transaction_data.csv",
                                   usecols=["household_key", "BASKET_ID", "PRODUCT_ID", "QUANTITY", "SALES_VALUE"])
        unit, u_summary = h4.train_unit_prices(transactions, orders, items)
        valid_train_ids = set(
            transactions.loc[transactions["QUANTITY"].gt(0) & transactions["SALES_VALUE"].gt(0), "PRODUCT_ID"]
        )
        orig_by_idx = dict(zip(items["item_idx"], items["orig_product_id"], strict=True))
        train_keys_set = set(zip(orders.loc[orders["split"].eq("train"), "user_id"].astype(str),
                                 orders.loc[orders["split"].eq("train"), "order_id"].astype(str)))
        tx_train_mask = pd.Series(list(zip(transactions["household_key"].astype(str),
                                           transactions["BASKET_ID"].astype(str)))).isin(train_keys_set)
        valid_train_pids = set(transactions.loc[tx_train_mask & transactions["QUANTITY"].gt(0)
                                                & transactions["SALES_VALUE"].gt(0), "PRODUCT_ID"])
        all_test_targets = [int(t) for ts in targets for t in ts]
        n_test_target_fallback = sum(1 for t in all_test_targets if orig_by_idx.get(t) not in valid_train_pids)
        u_summary["test_target_fallback_unit_price_share"] = (
            n_test_target_fallback / len(all_test_targets) if all_test_targets else 0.0
        )
        u_summary["n_test_target_instances"] = len(all_test_targets)
        u_summary["n_test_target_fallback_instances"] = n_test_target_fallback
        a = h4.price_sensitivity(targets, slates, {
            "row_sales_mean_price": dict(zip(items["item_idx"], items["mean_price"], strict=True)),
            "train_only_unit_price": unit,
        })
        sales = h4.order_index(pd.read_parquet(processed / "orders.parquet",
                               columns=[*h4.KEYS, "items", "sales_values"], filters=[("split", "==", "test")]))
        if not sales.index.equals(targets.index):
            raise ValueError("CJ realized sales must match the focal test cohort")
        realized_sales = pd.Series([
            [by_item[t] for t in ts]
            for by_item, ts in zip((dict(zip(i, v, strict=True)) for i, v in
                                   zip(sales["items"], sales["sales_values"], strict=True)), targets, strict=True)
        ], index=targets.index)
        promo_name = "slates_sec8_promotional_slots.parquet"
        promo = pd.read_parquet(ROOT / "outputs/slates" / dataset / promo_name,
                                filters=[("dataset", "==", dataset), ("split", "==", "test"),
                                         ("mask_id", "==", h4.MASK), ("k", "==", h4.K)])
        b, b_summary = h4.promo_sensitivity(promo, targets, realized_sales, categories)
        value = pd.concat([a, b], ignore_index=True)
        write_table(outputs[2], value, dict(
            common, **u_summary, **b_summary, promotional_slates=promo_name, slate_files=files,
            panel_a_methods=list(h4.VALUE_METHODS),
            row_sales_mean_price="Replicates processed items.mean_price (all-period transaction line SALES_VALUE mean); "
                                 "legacy reference only, never a routing input",
        ))
    return fig11, routing, value


def report_figure(fig, filename):
    import matplotlib.pyplot as plt

    fig_dir = ROOT / "outputs/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / filename, dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_history(results):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    from slate_basket.analysis import h4_routing_value as h4

    references = (*h4.BASELINES, h4.SFT)
    palette = dict(zip(references, ["#2563a8", "#007e76", "#bc5d1e", "#7656a5", "#4b5563"]))
    fig, axes = plt.subplots(6, 2, figsize=(12, 15), layout="constrained")
    styles = {h4.SFT: "o", h4.COVRL: "D"}
    for d, (dataset, table) in enumerate(results.items()):
        for m, metric in enumerate(("recall", "catcov")):
            for j, (kind, labels) in enumerate((("history", h4.QUINTILES), ("novelty", h4.NOVELTY))):
                ax = axes[2 * d + m, j]
                ax.axhline(0, color="#8e949a", lw=0.8)
                subset = table.loc[table["slice_type"].eq(kind) & table["metric"].eq(metric)]
                for mi, method in enumerate(styles):
                    for ri, ref in enumerate(references):
                        rows = subset.loc[subset["method"].eq(method) & subset["reference"].eq(ref)]
                        if rows.empty:
                            continue
                        rows = rows.set_index("slice").reindex(labels)
                        x = np.arange(len(labels)) + (ri - 2) * 0.15 + (mi - 0.5) * 0.07
                        color = palette[ref]
                        ax.vlines(x, 100 * rows["estimate_ci_low"], 100 * rows["estimate_ci_high"],
                                  color=color, alpha=0.7, lw=0.9)
                        ax.scatter(x, 100 * rows["estimate"], c=color, s=13, marker=styles[method])
                ax.set_xticks(range(len(labels)), labels)
                label = "Recall" if metric == "recall" else "CatCov"
                ax.set_title(f"{DISPLAY[dataset]} · {label}@10" + (" · prior orders" if j == 0 else " · target novelty"),
                             loc="left", fontsize=10)
                if j == 0:
                    ax.set_ylabel("Paired change (pp)")
                ax.grid(axis="y", alpha=0.16)
    handles = [Line2D([], [], marker=mk, ls="", color="#222222", label=name)
               for name, mk in styles.items()]
    handles += [Line2D([], [], color=color, lw=3, label=f"vs {ref}") for ref, color in palette.items()]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Fig. 11  |  Paired H4 effects by user history and target novelty", fontsize=16)
    report_figure(fig, PNG_NAMES[0])


def plot_routing(results):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from slate_basket.analysis import h4_routing_value as h4

    fig, axes = plt.subplots(6, 3, figsize=(13, 14), layout="constrained")
    labels = ["Low history", "Low pool repeat", "High BCT entropy", "Composite"]
    colors = ["#2563a8", "#007e76", "#bc5d1e", "#7656a5"]
    for d, (dataset, table) in enumerate(results.items()):
        for c, cheap in enumerate(h4.CHEAP):
            for m, (metric, label) in enumerate(zip(h4.ROUTING_METRICS, ("CatCov", "Recall", "Explore-Recall"))):
                ax = axes[2 * d + c, m]
                subset = table.loc[table["cheap_method"].eq(cheap) & table["metric"].eq(metric)]
                base = subset.loc[subset["policy"].isin(["all_cheap", "all_llm"])]
                random = subset.loc[subset["policy"].eq("random_routing")].drop_duplicates("n_llm_calls")
                ax.axhline(0, color="#8e949a", lw=0.8)
                ax.scatter(100 * random["realized_call_rate"], 100 * random["delta_vs_all_cheap"],
                           marker="x", c="#777777", s=14)
                for policy, color in zip(h4.POLICIES, colors):
                    rows = subset.loc[subset["policy"].eq(policy)].sort_values("realized_call_rate")
                    x, y = 100 * rows["realized_call_rate"], 100 * rows["delta_vs_all_cheap"]
                    ax.plot(x, y, "o-", lw=0.9, ms=3, color=color)
                    ax.vlines(x, 100 * rows["delta_vs_all_cheap_ci_low"], 100 * rows["delta_vs_all_cheap_ci_high"],
                              lw=0.8, color=color, alpha=0.7)
                ax.scatter(100 * base["realized_call_rate"], 100 * base["delta_vs_all_cheap"], color="#222222", s=14)
                ax.vlines(100 * base["realized_call_rate"], 100 * base["delta_vs_all_cheap_ci_low"],
                          100 * base["delta_vs_all_cheap_ci_high"], color="#222222", lw=0.8)
                ax.set_title(f"{DISPLAY[dataset]} · {cheap}\n{label}@10", loc="left", fontsize=9)
                ax.set_xticks([0, 10, 20, 30, 50, 100])
                ax.grid(axis="y", alpha=0.16)
                if m == 0:
                    ax.set_ylabel("Change vs. All-Cheap (pp)")
                if d == 2 and c == 1:
                    ax.set_xlabel("Relative LLM GPU cost (%)")
    handles = [Line2D([], [], marker="o", color=c, label=l) for l, c in zip(labels, colors)]
    handles += [Line2D([], [], marker=mk, ls="", color=c, label=l) for mk, c, l in
                [("x", "#777777", "Matched random"), ("o", "#222222", "All-Cheap / All-LLM")]]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Fig. 11b  |  Selective routing at realized budgets (LLM-only GPU cost proxy)", fontsize=15)
    report_figure(fig, PNG_NAMES[1])


def plot_value(table):
    import matplotlib.pyplot as plt
    import numpy as np
    from slate_basket.analysis import h4_routing_value as h4

    fig = plt.figure(figsize=(12, 7), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[1, 1.2])
    a = left.subplots()
    left.suptitle("A · RevCov@10 by price definition", fontsize=12)
    y = np.arange(len(h4.VALUE_METHODS))
    for offset, arm, label, color in [(-0.13, "row_sales_mean_price", "Legacy row sales", "#2563a8"),
                                       (0.13, "train_only_unit_price", "Train-only unit price", "#bc5d1e")]:
        x = table.loc[table["price_source"].eq(arm)].set_index("method").reindex(h4.VALUE_METHODS)
        a.hlines(y + offset, 100 * x["estimate_ci_low"], 100 * x["estimate_ci_high"], colors=color)
        a.scatter(100 * x["estimate"], y + offset, color=color, label=label, s=20)
    a.set_yticks(y, h4.VALUE_METHODS)
    a.invert_yaxis()
    a.set_xlabel("Revenue coverage (%)")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=False)
    a.grid(axis="x", alpha=0.16)
    axes = right.subplots(3, 1, sharex=True)
    right.suptitle("B · CatCov@10 change at matched promo budgets", fontsize=12)
    for ax, method in zip(axes, ("Coverage-Greedy", "BCT", "AR-Gen")):
        ax.axhline(0, color="#8e949a", lw=0.8)
        for shift, cohort, label, color in [(-0.11, h4.FULL, "Full sample", "#2563a8"),
                                            (0, h4.EXACT, "Store-week exact", "#007e76"),
                                            (0.11, h4.FALLBACK, "Any fallback", "#bc5d1e")]:
            rows = table.loc[table["method"].eq(method) & table["cohort"].eq(cohort)
                             & table["metric"].eq("catcov") & table["p"].gt(0)].sort_values("p")
            x = rows["p"] + shift
            ax.plot([0, *x], [0, *(100 * rows["delta_vs_p0"])], "o-", color=color, label=label, ms=3)
            ax.vlines(x, 100 * rows["delta_vs_p0_ci_low"], 100 * rows["delta_vs_p0_ci_high"], color=color, lw=0.8)
        ax.set_title(method, loc="left", fontsize=10)
        ax.set_ylabel("Change (pp)")
        ax.grid(axis="y", alpha=0.16)
    axes[-1].set_xticks([0, 1, 2, 3])
    axes[-1].set_xlabel("Forced slots (p); paired to same orders at p=0")
    axes[0].legend(loc="best", frameon=False, fontsize=8)
    fig.suptitle("Fig. 12  |  Complete Journey economic-value sensitivity", fontsize=15)
    report_figure(fig, PNG_NAMES[2])


def main():
    args = parse_args()
    if args.verify_only:
        verify(args.expected_job_id)
        return
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("Phase 10A analysis must run on a Slurm compute node")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(ROOT / "src"))
    import matplotlib
    import torch

    matplotlib.use("Agg")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    torch.set_num_interop_threads(1)
    results = {dataset: analyze_dataset(dataset) for dataset in COHORTS}
    plot_history({dataset: triple[0] for dataset, triple in results.items()})
    plot_routing({dataset: triple[1] for dataset, triple in results.items()})
    plot_value(results["complete_journey"][2])
    verify(os.environ["SLURM_JOB_ID"])


if __name__ == "__main__":
    main()
