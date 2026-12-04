"""Package Guidebook manuscript assets from fixed seed-13 evidence, on CPU only."""

from __future__ import annotations

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from slate_basket.analysis import guidebook_h1h2 as g

TABLES = Path("outputs/tables")
FIGURES = Path("outputs/figures")
SLATES = Path("outputs/slates")
INDEX = Path("manuscript/ARTIFACT_INDEX.json")
SCHEMA = "manuscript_part1_v1"
PREFIX = "Pool-prefix@10"
CEILING = "Pool-Ceiling@10"
METHODS = (*g.FORMAL, *g.CONTROLS)
COMPOSITION_METHODS = ("BCT", "Coverage-Greedy", "AR-Gen", "TIFU-KNN")
B1_METRICS = {"recall": "Recall@10", "catcov": "CatCov@10",
              "covered_categories": "CoveredCategories@10", "hits": "Hits@10",
              "explore_recall": "Explore-Recall@10"}
UNIFIED_SUFFIX = {"instacart": "ic2k", "online_retail_ii": "or2"}
ABLATORS = ("no_item_text", "no_alignment_stage", "no_generated_context", "no_constrained_decoding")
ARMS = {
    "arm_a_greedy_prefix_rep1p1": "Arm A · greedy prefix, rep=1.1",
    "arm_b_greedy_prefix_rep1p0": "Arm B · greedy prefix, rep=1.0",
    "arm_c_exact4tok_prefix_rep1p0": "Arm C · exact 4-token, prefix",
    "arm_d_exact4tok_noprefix_rep1p0": "Arm D · exact 4-token, no prefix",
    "arm_e_covrl_greedy_prefix_rep1p0": "Arm E · CovRL, rep=1.0",
    "arm_e0_covrl_greedy_prefix_rep1p1": "LLM-SID-Gen+CovRL · Arm E0, rep=1.1",
}
CONVERSION_METHODS = ("TIFU-KNN", PREFIX, "BCT", "Coverage-Greedy", "AR-Gen",
                      "LLM-Rerank", "LLM-SID-Gen+CovRL")
RATES = (.01, .02, .05, .10)


def step8_builder():
    spec = spec_from_file_location("_step8_figure_builder", ROOT / "scripts/07_build_figures_tables.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require_finite(frame, columns, label):
    if frame.empty or not np.isfinite(frame[list(columns)].to_numpy(dtype=float)).all():
        raise ValueError(f"{label}: empty or nonfinite required values")


def require_close(actual, expected, label):
    if not np.allclose(actual, expected, rtol=0, atol=1e-10):
        raise ValueError(f"{label}: stored-slate estimate does not match canonical evidence")


def dataset_inputs(root, dataset):
    proc = g.proc_path(root, dataset)
    focal = g.parquet_rows(proc / "masks.parquet", split="test", masks=[g.MAIN],
                          columns=[*g.KEYS, "n_target", "target_items", "observed_items"])
    focal = focal.sort_values(g.KEYS).reset_index(drop=True)
    users = pd.read_parquet(proc / "users.parquet", columns=["user_id"])["user_id"]
    if not focal["user_id"].is_unique or not users.is_unique or set(focal["user_id"]) != set(users):
        raise ValueError(f"{dataset}: expected one focal order per eligible user")
    items = pd.read_parquet(proc / "items.parquet", columns=["item_idx", "category_id"])
    cats = items.set_index("item_idx", verify_integrity=True)["category_id"].to_dict()
    return g.attach_pools(focal, g.pool_path(root, dataset)), cats


def target_strata(proc, focal):
    """Keep only prior purchases intersecting the focal targets; never scan test items."""
    import pyarrow.dataset as ds

    targets = g.target_sets(focal)["all"]
    user_targets = dict(zip(focal["user_id"], targets, strict=True))
    repeat = {u: set() for u in user_targets}
    source = ds.dataset(proc / "orders.parquet")
    for batch in source.to_batches(columns=["user_id", "items"], filter=ds.field("split").isin(["train", "val"])):
        for user, items in zip(batch[0].to_pylist(), batch[1].to_pylist(), strict=True):
            if user in user_targets:
                repeat[user].update(user_targets[user].intersection(items))
    with np.load(proc / "train_stats.npz") as stats:
        high_pop = stats["high_pop_mask"]
    high = [{i for i in target if high_pop[i]} for target in targets]
    repeats = [repeat[u] for u in focal["user_id"]]
    return dict(zip(g.STRATA, (targets, repeats, [t - r for t, r in zip(targets, repeats, strict=True)],
                              high, [t - h for t, h in zip(targets, high, strict=True)]), strict=True))


def main_slate_sources(root, dataset):
    src = root / SLATES / dataset
    sources = [(g.base_path(root, dataset), (*g.L04, "AR-Static")),
               (src / "sec6" / f"slates_pool_prefix_{dataset}.parquet", (PREFIX,))]
    if dataset == "instacart":
        sources.append((src / "slates_phase4_l5_qwen1p5b_full108k.parquet", g.L5))
    else:
        sources.extend([(src / "slates_l5_qwen1p5b_full_main_N200_seed13.parquet", g.L5[:3]),
                        (src / "slates_l5_covrl_qwen1p5b_full_main_N200_seed13.parquet", g.L5[3:])])
    return sources


def main_slates(root, dataset, focal):
    """Load only formal test slates and the two stored Step 8 controls."""
    cols = [*g.KEYS, "dataset", "method", "seed", "pool_id", "k", "slate"]
    groups = []
    for path, methods in main_slate_sources(root, dataset):
        rows = g.parquet_rows(path, split="test", masks=[g.MAIN], methods=methods, columns=cols)
        g.require_metadata(rows, dataset=dataset, seed=g.SEED, pool_id=g.POOL)
        g.check_slate_cohort(rows, focal, methods)
        groups.append(rows[[*g.KEYS, "method", "k", "slate"]])
    slates = pd.concat(groups, ignore_index=True)
    g.validate_slates(slates, focal, METHODS)
    prefix = groups[1].set_index(g.KEYS).reindex(g.index_of(focal))
    if not all(list(s[:10]) == list(p[:10]) for s, p in zip(prefix["slate"], focal["candidate_pool"], strict=True)):
        raise ValueError(f"{dataset}: Step 6 prefix differs from frozen pool order")
    return slates


def bootstrap_columns(values, users, *, test=False):
    """Common resamples for columns with the same eligible users."""
    point, draws, n_users = g.user_bootstrap(values, users, n_resamples=g.N_BOOT, seed=g.SEED)
    se = draws.std(axis=0, ddof=1)
    return [dict(g.interval(p, d, test=test), se=float(s), n_users=n_users)
            for p, d, s in zip(point, draws.T, se, strict=True)]


def uncertainty_tables(base, scored, focal, sets):
    if set(base["method"]) != {*METHODS, CEILING} or not base["n_orders"].eq(len(focal)).all():
        raise ValueError("Table 5A does not cover the formal Step 8 cohort")
    base = base.set_index("method", verify_integrity=True).copy()
    users = focal["user_id"].to_numpy()
    eligible = focal["n_target"].le(10).to_numpy()
    explore = np.array([bool(targets) for targets in sets["new_explore"]])
    if not eligible.any() or not explore.any():
        raise ValueError("Table 5A requires eligible Complete and Explore-Recall cohorts")
    comparisons = tuple(m for m in g.FORMAL if m != "BCT")
    data = {metric: g.matrix(scored, "recall" if metric == "explore_recall" else metric, METHODS,
                            stratum="new_explore" if metric == "explore_recall" else "all")
            for metric in B1_METRICS}
    data["complete_at_10_all_orders"] = g.matrix(scored, "complete", METHODS)
    data["complete_at_10"] = data["complete_at_10_all_orders"]
    if np.any(data["complete_at_10"].loc[~eligible].to_numpy() != 0):
        raise ValueError("K=10 completion is impossible for targets larger than ten")
    contrasts = []

    def paired_block(metrics, mask):
        delta = [data[m].loc[mask, list(comparisons)].sub(data[m].loc[mask, "BCT"], axis=0)
                 for m in metrics]
        results = bootstrap_columns(np.column_stack(delta), users[mask], test=True)
        for (metric, method), ci in zip(((m, a) for m in metrics for a in comparisons), results, strict=True):
            label = B1_METRICS[metric]
            contrasts.append(dict(method=method, reference="BCT", pair=f"{method} - BCT",
                                  metric=label, family=label, n_orders=int(mask.sum()),
                                  n_resamples=g.N_BOOT, seed=g.SEED, bootstrap_seed=g.SEED,
                                  inference=g.BOOT, **ci))

    all_orders = np.ones(len(users), dtype=bool)
    paired_block(tuple(m for m in B1_METRICS if m != "explore_recall"), all_orders)
    paired_block(("explore_recall",), explore)
    g.adjust_rows(contrasts)
    b1 = pd.DataFrame(contrasts)
    require_finite(b1, ("estimate", "se", "ci_low", "ci_high", "p_value", "p_holm"), "Table B1")

    # Add SE/CI for every reported statistic; preserve original Step 8 point estimates
    # and Recall/CatCov intervals (those used the original Step 8 bootstrap seed).
    def standalone_block(metrics, mask):
        results = bootstrap_columns(np.column_stack([data[m].loc[mask, list(METHODS)] for m in metrics]), users[mask])
        for (metric, method), ci in zip(((m, a) for m in metrics for a in METHODS), results, strict=True):
            if metric in base:
                require_close(ci["estimate"], base.at[method, metric], f"Table 5A {method}, {metric}")
            elif metric != "complete_at_10_all_orders":
                raise ValueError(f"Missing Table 5A metric: {metric}")
            for key in ("se", "ci_low", "ci_high", "n_users"):
                col = f"{metric}_user_{key}"
                if key in ("ci_low", "ci_high") and metric in ("recall", "catcov"):
                    continue
                base.at[method, col] = ci[key]

    # Set this whole column before validation; do not derive uncertainty by scaling an eligible-order CI.
    base["complete_at_10_all_orders"] = data["complete_at_10_all_orders"].mean().reindex(base.index)
    standalone_block(("recall", "catcov", "hits", "covered_categories", "complete_at_10_all_orders"), all_orders)
    standalone_block(("complete_at_10",), eligible)
    standalone_block(("explore_recall",), explore)
    base["supplement_n_resamples"] = g.N_BOOT
    base["supplement_bootstrap_seed"] = g.SEED
    base["original_recall_catcov_ci_seed"] = g.BOOT_SEED
    base["supplement_status"] = np.where(base.index == CEILING, "theoretical bound; no stored slate", "estimated")
    cols = [c for c in base if "_user_" in c] + list(data)
    require_finite(base.loc[list(METHODS)], cols, "Table 5A")
    return b1, base.reset_index()


def composition_table(base, scored, sets):
    if set(base["stratum"]) != set(g.STRATA):
        raise ValueError("Table 6 strata differ from the fixed target subsets")
    result = base.copy()
    for stratum, targets in sets.items():
        mask = np.array([bool(x) for x in targets])
        rows = result["stratum"].eq(stratum)
        if not mask.any() or not result.loc[rows, "n_orders"].eq(mask.sum()).all():
            raise ValueError(f"Table 6 denominator mismatch: {stratum}")
        for metric in ("recall", "catcov"):
            estimates = g.matrix(scored, metric, COMPOSITION_METHODS, stratum=stratum).loc[mask]
            require_finite(estimates, COMPOSITION_METHODS, f"Table 6 {stratum}")
            for method, estimate in estimates.mean().items():
                result.loc[rows, f"{method}_{metric}_at_10"] = estimate
    return result


def descriptive_rows(root, dataset, focal_n):
    summary = read_json(g.proc_path(root, dataset) / "summary.json")
    ceiling = read_json(g.pool_path(root, dataset).with_name(f"ceilings_{g.POOL}.json"))[g.MAIN]
    test = summary["test_regimes"][g.MAIN]
    if (summary["dataset"] != dataset or
            {summary["n_eligible_users"], summary["n_test_orders"], ceiling["n_orders"], test["n_orders"]} != {focal_n}):
        raise ValueError(f"{dataset}: mismatch between cohort, processed summary and pool ceiling")
    cols = ("median_target_items", "median_target_categories", "share_ge3_target_categories",
            "share_mixed_repeat_and_new", "share_target_le_10", "mean_repeat_target_share")
    descriptives = dict(dataset=dataset, mask_id=g.MAIN, pool_tag=g.POOL, k=10, n_test_orders=focal_n,
                        **{col: test[col] for col in cols}, target_in_pool_rate=ceiling["target_in_pool_rate"],
                        attainable_catcov_at_10=ceiling["attainable_catcov_k10"])
    splits = {f"n_{split}_orders": summary[f"n_{split}_orders"] for split in ("train", "val", "test")}
    actual = dict(dataset=dataset, n_users=summary["n_eligible_users"], n_orders=sum(splits.values()),
                  n_items=summary["n_items"], n_categories=summary["n_categories"],
                  n_coarse_categories=summary["n_coarse_categories"], **splits,
                  **{f"n_val_{r}_users": summary["val_role_counts"][r] for r in ("tuning", "calibration", "selection")})
    return descriptives, actual


def reliability_figure(table):
    import matplotlib.pyplot as plt
    from slate_basket.visualization.style import apply_isr_style

    apply_isr_style()
    arms = {
        "raw_bct_sigmoid": ("Raw BCT sigmoid", "#b44f3b", "s"),
        "uncalibrated_m_formula": ("Uncalibrated m-formula", "#296397", "^"),
        "calibrated_isotonic": ("Calibrated isotonic", "#19724b", "o"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True, layout="constrained")
    for ax, split, title in zip(axes, ("val_selection", "test"), ("Validation selection", "Test"), strict=True):
        heldout = table.loc[table["split"].eq(split)]
        if set(heldout["arm"]) != set(arms):
            raise ValueError(f"Missing calibration arms for {split}")
        ax.plot([0, 1], [0, 1], "--", c="#888888", lw=1, label="Perfect calibration")
        for arm, (name, color, marker) in arms.items():
            bins = heldout.loc[heldout["arm"].eq(arm)].sort_values("bin")
            if bins["bin"].duplicated().any() or bins[["brier", "ece", "n_candidates"]].nunique().ne(1).any():
                raise ValueError(f"Inconsistent reliability bins for {split}: {arm}")
            require_finite(bins, ("brier", "ece", "count", "n_candidates"), f"Reliability {split} {arm}")
            if bins["count"].lt(0).any() or bins["count"].sum() != bins["n_candidates"].iat[0]:
                raise ValueError(f"Reliability {split} {arm}: bin counts do not match denominator")
            bins = bins.loc[bins["count"].gt(0)]
            require_finite(bins, ("mean_prediction", "empirical_hit_rate"), f"Reliability {split} {arm}")
            ax.plot(bins["mean_prediction"], bins["empirical_hit_rate"], color=color, marker=marker, ms=4,
                    label=f"{name} (Brier {bins['brier'].iat[0]:.4g}, ECE {bins['ece'].iat[0]:.4g})")
        ax.set(title=title, xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability", aspect="equal")
        ax.legend(loc="upper left", frameon=True, fontsize=7.5, framealpha=.95)
    axes[0].set_ylabel("Observed target-hit frequency")
    return fig


def table10_sources(root, dataset):
    directory = root / TABLES / dataset
    tag = "step7-ic-2k" if dataset == "instacart" else "step7-or2-full"
    model = "pilot2k_full" if dataset == "instacart" else "full"
    return (directory / f"table10_l5_ablations_qwen1p5b_{model}_{dataset}.csv",
            directory / f"table10_decoder_decomposition_{tag}.csv",
            directory / f"fig10_cost_frontier_{dataset}.csv",
            root / SLATES / dataset / f"slates_phase4_l5_ablations_qwen1p5b_{model}.parquet",
            root / SLATES / dataset / f"slates_step7_decoder_decomp_{tag}.parquet")


def table10_keys(path, dataset, methods):
    cols = [*g.KEYS, "method", "seed", "dataset", "pool_id", "k"]
    data = g.parquet_rows(path, split="test", masks=[g.MAIN], methods=methods, columns=cols)
    g.require_metadata(data, dataset=dataset, seed=g.SEED, pool_id=g.POOL, k=10)
    focal = data.loc[data["method"].eq(methods[0]), g.KEYS]
    g.check_slate_cohort(data, focal, methods)
    return g.index_of(focal).sort_values()


def unified_table10(root, dataset, focal, scored):
    ab_path, arm_path, cost_path, ab_slates, arm_slates = table10_sources(root, dataset)
    ablation_methods = ("LLM-SID-Gen", *ABLATORS, "memorization_probe")
    cohort = table10_keys(ab_slates, dataset, ablation_methods)
    expected_n = 2000 if dataset == "instacart" else len(focal)
    if (len(cohort) != expected_n or not cohort.isin(g.index_of(focal)).all()
            or not cohort.equals(table10_keys(arm_slates, dataset, tuple(ARMS)))):
        raise ValueError(f"{dataset}: Table 10 quality panels do not share identical test keys")
    labels = {"instacart": "Instacart Step 7 / SFT matched 2k", "online_retail_ii": "Online Retail II full test"}
    ablation, arms, cost = (pd.read_csv(p).set_index("method", verify_integrity=True)
                            for p in (ab_path, arm_path, cost_path))
    cost_fields = ("gpu_sec_per_1k_orders", "gpu_model", "precision", "batch_size", "n_bench_orders", "uses_gpu")
    if cost[["gpu_model", "precision", "batch_size"]].nunique(dropna=False).ne(1).any():
        raise ValueError(f"{dataset}: Fig. 10 timing is not a same-hardware benchmark")
    require_finite(cost, ("gpu_sec_per_1k_orders", "batch_size", "n_bench_orders"), "Table 10 benchmark")
    rows = []

    def append(method, panel, source, quality, *, label=None, cost_method=None):
        if quality["n_orders"] != expected_n:
            raise ValueError(f"{dataset}: Table 10 quality denominator differs for {method}")
        benchmark = cost.loc[cost_method, list(cost_fields)].to_dict() if cost_method is not None else {}
        rows.append(dict(dataset=dataset, method=method, label=label or method, panel=panel, cohort=labels[dataset],
                         seed=g.SEED, k=10, quality_source=str(source.relative_to(root)), **quality,
                         cost_status="matched Fig. 10 benchmark" if benchmark else "not separately benchmarked in Fig. 10",
                         cost_method=cost_method, cost_source=str(cost_path.relative_to(root)) if benchmark else None,
                         **benchmark))

    metrics = ("recall", "catcov", "explore_recall")
    source_by_method = {method: p for p, methods in main_slate_sources(root, dataset) for method in methods}
    for method in ("AR-Gen", "TIFU-KNN", "Coverage-Greedy", PREFIX, "LLM-Cat->Item", "LLM-Rerank"):
        # Subset the same Step 8 stored predictions to the verified Table 10 keys.
        quality = {m: scored["all", method, 10].loc[cohort, m].mean() for m in metrics[:2]}
        explore = scored["new_explore", method, 10].loc[cohort, "recall"]
        if not explore.notna().any():
            raise ValueError(f"{dataset}: empty Table 10 explore cohort")
        quality.update(explore_recall=explore.mean(), n_orders=expected_n)
        append(method, "reference", source_by_method[method], quality, cost_method=None if method == PREFIX else method)
    for method in ablation_methods:
        source_row = ablation.loc[method]
        quality = source_row[[*metrics, "n_orders", "fallback_rate", "invalid_or_dup_rate"]].to_dict()
        if method == "memorization_probe":
            pre = float(source_row["probe_pre_fill_matched_recall"])
            if not 0 <= pre <= 1 or not 0 <= quality["fallback_rate"] <= 1:
                raise ValueError(f"{dataset}: missing/invalid memorization probe or fallback evidence")
            quality.update(pre_fill_matched_recall=pre, post_fill_recall=quality["recall"],
                           post_fill_minus_pre_fill_recall=quality["recall"]-pre,
                           reporting_note="Post-fill metrics include fallback hits and inflate apparent memorization; "
                           "use pre_fill_matched_recall for the order-ID-only probe.")
        append(method, "SFT ablation / probe", ab_path, quality,
               label="LLM-SID-Gen (full SFT)" if method == "LLM-SID-Gen" else None,
               cost_method=method if method == "LLM-SID-Gen" else None)
    for method, label in ARMS.items():
        quality = arms.loc[method, [*metrics, "n_orders", "fallback_rate"]].to_dict()
        append(method, "Step 7 decoder", arm_path, quality, label=label)
    result = pd.DataFrame(rows)
    require_finite(result, (*metrics, "n_orders"), "Table 10 quality")
    require_finite(result.loc[result["panel"].ne("reference")], ("fallback_rate",), "Table 10 fallback")
    return result


def table11_supplement(root, base, cats, eligible_users):
    extra = []
    methods = ("LLM-SID-Gen", "BCT")
    pair = "LLM-SID-Gen - BCT"
    cols = ("recall", "catcov")
    for setting in g.GAP_SETTINGS:
        sec9 = g.sec9_receipt(root, setting)
        l5 = read_json(root / TABLES / "instacart" / f"table11_l5_gaps_{setting}_full.json")
        expected = dict(dataset="instacart", setting=setting, seed=g.SEED, split="test",
                        appendix_c1_passed=True, cohort="full", pool_tag=sec9["pool_tag"], pool_size=sec9["pool_size"],
                        n_orders=sec9["n_masked_orders"], n_users=eligible_users, n_eligible_users=eligible_users)
        if (any(l5.get(k) != v for k, v in expected.items()) or sec9["n_users"] != eligible_users
                or sec9["max_test_orders"] != 0 or sec9["category_column"] != "category_id"
                or Path(l5["pool_source"]) != Path(sec9["pool_path"])):
            raise ValueError(f"{setting}: full-cohort Step 8 / Section 9 receipt mismatch")
        path = Path(l5["slates"])
        output_key = path.relative_to(root).as_posix()
        stat = path.stat()
        if l5["artifacts"].get(output_key) != [stat.st_size, stat.st_mtime_ns]:
            raise ValueError(f"{setting}: changed Step 8 L5 slates")
        focal, bct = g.sec9_inputs(root, sec9, ("BCT",))
        if (set(focal["mask_id"]) != set(sec9["masks"]) or focal.duplicated(["user_id", "mask_id"]).any()
                or len(focal) != eligible_users * len(sec9["masks"])):
            raise ValueError(f"{setting}: expected every eligible user under every mask")
        sid = g.parquet_rows(path, split="test", masks=sec9["masks"], methods=[methods[0]],
                             columns=[*g.KEYS, "dataset", "seed", "pool_id", "method", "k", "slate"])
        g.require_metadata(sid, dataset="instacart", seed=g.SEED, pool_id=sec9["pool_tag"])
        combined = pd.concat([sid, bct[sid.columns]], ignore_index=True)
        g.check_slate_cohort(combined, focal, methods)
        if not (combined["k"].ge(10) & combined["slate"].str.len().ge(10)).all():
            raise ValueError(f"{setting}: short stored slate")
        scored = g.score_slates(combined, focal, g.target_sets(focal), cats)
        a, b = [scored["all", m, 10][list(cols)] for m in methods]
        relevant = base.loc[base["setting"].eq(setting) & base["name"].isin(methods)]
        g.require_metadata(relevant, dataset="instacart", n_users=eligible_users, n_masked_orders=len(focal),
                           pool_tag=sec9["pool_tag"], seed=g.SEED, max_test_orders=0, appendix_c1_passed=True,
                           kind="method", k=10)
        one = relevant.set_index(["name", "metric"], verify_integrity=True)
        if len(one) != 4 or not one.loc[methods[0], "cohort"].eq("full").all():
            raise ValueError(f"{setting}: Table 11 is missing full-cohort method endpoints")
        users = focal["user_id"].to_numpy()
        for method, values in zip(methods, (a, b), strict=True):
            require_close(values.groupby(users, sort=False).mean().mean(),
                          [one.loc[(method, B1_METRICS[m]), "estimate"] for m in cols], f"{setting} {method}")
        for metric, ci in zip(cols, bootstrap_columns((a-b).to_numpy(), users, test=True), strict=True):
            label = B1_METRICS[metric]
            fields = one.loc[(methods[0], label)].to_dict()
            extra.append(dict(fields, name=pair, metric=label, kind="contrast", source="Stored Step 8 / Section 9",
                              family=f"table11_sid_vs_bct_{metric}", inference=g.BOOT, n_resamples=g.N_BOOT, **ci))
        print(f"Table 11: paired {setting}, {len(focal):,} orders", flush=True)
    g.adjust_rows(extra)
    supplement = pd.DataFrame(extra)
    require_finite(supplement, ("estimate", "se", "ci_low", "ci_high", "p_value", "p_holm"), "Table 11 supplement")
    if base.loc[base["setting"].isin(g.GAP_SETTINGS), "name"].eq(pair).any():
        raise ValueError("Table 11 already includes the requested supplement")
    return pd.concat([base, supplement], ignore_index=True)


def conversion_table(fig12, focal, slates, prices):
    from slate_basket.analysis.h4_routing_value import PRICE_ARMS
    from slate_basket.evaluation.metrics import revcov_at_k

    keys = g.index_of(focal)
    targets = g.target_sets(focal)["all"]
    panel = fig12.loc[fig12["panel"].eq("A") & fig12["metric"].eq("revcov")].set_index(
        ["method", "price_source"], verify_integrity=True)
    if set(prices) != set(PRICE_ARMS):
        raise ValueError("Conversion sensitivity requires both Fig. 12 price definitions")
    rows = []
    for method in CONVERSION_METHODS:
        lists = slates.loc[slates["method"].eq(method)].set_index(g.KEYS, verify_integrity=True).reindex(keys)["slate"]
        for arm in PRICE_ARMS:
            weights = prices[arm]
            source = panel.loc[(method, arm)]
            totals = np.asarray([sum(weights.get(i, 0.) for i in t) for t in targets])
            fractions = np.asarray([revcov_at_k(s, t, weights, 10) for s, t in zip(lists, targets, strict=True)])
            if source["n_orders"] != len(focal) or source["n_users"] != focal["user_id"].nunique():
                raise ValueError(f"Fig. 12 {method} / {arm}: cohort mismatch")
            require_close(fractions.mean(), source["estimate"], f"Fig. 12 {method} / {arm}")
            # Apply conversion to order-level covered dollars, never product-of-means.
            recoverable = float(np.mean(np.maximum(totals, 0.) * fractions))
            for rate in RATES:
                rows.append(dict(method=method, price_source=arm, k=10, p=0, conversion_rate=rate,
                                 n_orders=source["n_orders"], n_users=source["n_users"],
                                 revcov_at_10=source["estimate"], revcov_ci_low=source["estimate_ci_low"],
                                 revcov_ci_high=source["estimate_ci_high"],
                                 recoverable_sales_value_per_order=recoverable,
                                 expected_incremental_revenue_per_order=rate*recoverable,
                                 expected_incremental_revenue_per_1000_orders=1000*rate*recoverable,
                                 expected_converted_target_value_share=rate*source["estimate"],
                                 reporting_note="Hypothetical conversion, not a causal estimate"))
    frame = pd.DataFrame(rows)
    require_finite(frame, frame.select_dtypes(include="number").columns, "Section 8 conversion")
    return frame


def cj_conversion(root, focal, slates):
    from slate_basket.analysis.h4_routing_value import train_unit_prices

    dataset = "complete_journey"
    proc = g.proc_path(root, dataset)
    orders = pd.read_parquet(proc / "orders.parquet", columns=["split", "user_id", "order_id"],
                             filters=[("split", "==", "train")])
    items = pd.read_parquet(proc / "items.parquet", columns=["item_idx", "orig_product_id", "mean_price"])
    transactions = pd.read_csv(root / "data/raw/complete_journey/transaction_data.csv",
                               usecols=["household_key", "BASKET_ID", "PRODUCT_ID", "QUANTITY", "SALES_VALUE"])
    unit_prices, _ = train_unit_prices(transactions, orders, items)
    return conversion_table(pd.read_csv(root / TABLES / dataset / "fig12_value_sensitivity.csv"), focal, slates, {
        "row_sales_mean_price": dict(zip(items["item_idx"], items["mean_price"], strict=True)),
        "train_only_unit_price": unit_prices,
    })


def artifact_index():
    """Explicit allowlist; an unlisted file is never a manuscript input."""
    def files(*paths):
        return {"status": "canonical", "paths": [str(p) for p in paths]}

    def by_ds(folder, stem, ext="csv", datasets=g.DATASETS):
        return files(*(folder / d / f"{stem}_{d}.{ext}" for d in datasets))

    def guidebook(page, note):
        return {"status": "guidebook_only", "paths": ["docs/research_guide.pdf"], "page": page, "note": note}

    ic_or2 = tuple(UNIFIED_SUFFIX)
    cj = TABLES / "complete_journey"
    tables = {
        "1": guidebook(5, "Positioning table; no standalone export."),
        "2": files(TABLES / "table2_datasets_actual.csv"),
        "3": guidebook(14, "Method taxonomy; no standalone export."),
        "4": guidebook(15, "Metric definitions; no standalone export."),
        "5": {"A": by_ds(TABLES, "table5a_18_full_se"), "B": by_ds(TABLES, "table5b_18")},
        "6": by_ds(TABLES, "table6_composition_full"),
        "7": by_ds(TABLES, "table7_selection"),
        "8": by_ds(TABLES, "table8_structure"),
        "9": {
            "A": by_ds(TABLES, "table9a_ablations", datasets=ic_or2),
            "B": by_ds(TABLES, "table9b_stability_tost"),
            "B_crossfit_utility": by_ds(TABLES, "table9b_crossfit_utility"),
            "B_nested_sampling": by_ds(TABLES, "table9b_nested_sampling"),
        },
        "10": files(*(TABLES / d / f"table10_unified_{suffix}.csv" for d, suffix in UNIFIED_SUFFIX.items())),
        "11": files(TABLES / "table11_guide_complete.csv"),
        "Online Appendix B1": by_ds(TABLES, "table_b1_paired_vs_bct"),
    }
    figures = {
        "1": guidebook(2, "Concept illustration; no standalone export."),
        "2": {"png": files(FIGURES / "fig2_simulation.png"), "data": files(TABLES / "fig2_simulation.csv")},
        "3": guidebook(12, "Evaluation design illustration; no standalone export."),
        "4": by_ds(FIGURES, "fig4_rank_bump_18", "png"),
        "5": {
            panel: {"png": by_ds(FIGURES, stem, "png"), "data": by_ds(TABLES, stem)}
            for panel, stem in zip(("a", "b"), g.FIG5_FIGURES, strict=True)
        },
        "6": by_ds(FIGURES, "fig6_structure_18", "png"),
        "7": {"png": by_ds(FIGURES, "fig7_slot_budget_18", "png"), "data": by_ds(TABLES, "fig7_slot_budget_18")},
        "8": {"png": by_ds(FIGURES, "fig8_frontiers", "png"), "data": by_ds(FIGURES, "fig8_frontiers")},
        "9": {"png": by_ds(FIGURES, "fig9_dependence", "png"), "data": by_ds(FIGURES, "fig9_dependence")},
        "10": {"png": by_ds(FIGURES, "fig10_cost_frontier", "png"), "data": by_ds(TABLES, "fig10_cost_frontier")},
        "11": {"png": files(FIGURES / "fig11_history_novelty.png", FIGURES / "fig11b_selective_routing.png"),
               "data": by_ds(TABLES, "fig11_history_novelty"), "routing": by_ds(TABLES, "routing_policy")},
        "12": {"png": files(FIGURES / "fig12_value_sensitivity.png"), "data": files(cj / "fig12_value_sensitivity.csv")},
        "App. Fig. 6": by_ds(FIGURES, "appendix_fig6_covered_categories_18", "png"),
        "App. B Reliability": {
            "png": files(FIGURES / "instacart/appendix_b_reliability_diagram.png"),
            "data": files(TABLES / "instacart/brier_heldout_reliability.csv"),
        },
    }
    diagnostics = {
        "C.1": files(*(f"outputs/metrics/diagnostics_{d}_{g.POOL}_seed{g.SEED}.json" for d in g.DATASETS)),
        "C.2": {"data": by_ds(TABLES, "appendix_c2_probe"), "summary": by_ds(TABLES, "appendix_c2_probe_summary", "json")},
        "C.3": {"summary": by_ds(TABLES, "appendix_c3_distributions"), "pmf": by_ds(TABLES, "appendix_c3_full_pmf")},
    }
    excluded = {
        str(TABLES / "table11_guide.csv"): "superseded by table11_guide_complete.csv",
        str(TABLES / "table11_robustness.csv"): "pre-Step 8 robustness table",
        str(cj / "table_sec8_conversion_sensitivity.csv"): "superseded by the two-price conversion supplement",
        str(FIGURES / "complete_journey/fig12_revenue_and_promotional_slots.png"): "superseded by Phase 10A Fig. 12",
    }
    for d in g.DATASETS:
        for old, new in (("table5a_18", "table5a_18_full_se"), ("table6_composition", "table6_composition_full"),
                         ("table9_panel_b", "table9b_stability_tost"), (f"table5_{d}_{g.MAIN}", "Table 5A/B")):
            name = f"{old}_{d}" if not old.startswith("table5_") else old
            excluded[str(TABLES / d / f"{name}.csv")] = f"superseded by {new}"
        for stem in (f"fig5_equal_hits_{d}_{g.MAIN}", f"fig5_equal_hits_{d}_leave_multi_m3",
                     "fig6_metric_reversal_and_gains_by_structure", "fig7_slot_budget",
                     "app_fig6_covered_categories_count_version", f"fig4_rank_bump_{d}_{g.MAIN}"):
            excluded[str(FIGURES / d / f"{stem}.png")] = "superseded pre-Step 8 figure or noncanonical mask"
        for mask in (g.MAIN, "leave_multi_m3", "leave_one"):
            excluded[str(TABLES / d / f"fig5_equal_hits_{d}_{mask}.csv")] = "legacy CatCov-only equal-hits table"
    for d in ic_or2:
        for source in table10_sources(Path("."), d)[:2]:
            excluded[str(source)] = "input evidence only; use unified Table 10"
    return dict(schema=SCHEMA, seed=g.SEED, policy="Only paths explicitly listed as canonical are release assets. "
                "Guidebook-only entries are reference pages, not empirical figures or tables.",
                tables=tables, figures=figures, diagnostics=diagnostics,
                supplements={"Section 5.1": files(TABLES / "table_sec5_1_descriptives.csv"),
                             "Section 8": files(cj / "table_sec8_conversion_sensitivity_full.csv"),
                             "Fig. 11 rep=1.0 routing": by_ds(TABLES, "routing_policy_rep1p0", datasets=ic_or2)},
                excluded={path: {"status": "excluded", "reason": reason} for path, reason in excluded.items()})


def validate_index(root, index, *, staging=None):
    def check(entry):
        if "paths" in entry:
            for name in entry["paths"]:
                path = staging / name if staging and (staging / name).is_file() else root / name
                if name in index["excluded"] or not path.is_file() or path.stat().st_size == 0:
                    raise ValueError(f"Index points to missing, empty or excluded evidence: {name}")
        else:
            for child in entry.values():
                check(child)

    for section in ("tables", "figures", "diagnostics", "supplements"):
        check(index[section])


def receipt_path(dataset):
    suffix = "" if dataset == "all" else f"_{dataset}"
    return TABLES / f"part1_packager_receipt{suffix}.json"


def dataset_outputs(dataset):
    folder = TABLES / dataset
    paths = {*g.fig5_paths(dataset).values(), *(folder / f"{stem}_{dataset}.csv" for stem in
             ("table_b1_paired_vs_bct", "table5a_18_full_se", "table6_composition_full"))}
    if dataset in UNIFIED_SUFFIX:
        paths.add(folder / f"table10_unified_{UNIFIED_SUFFIX[dataset]}.csv")
    if dataset == "instacart":
        paths.update((FIGURES / dataset / "appendix_b_reliability_diagram.png", TABLES / "table11_guide_complete.csv"))
    if dataset == "complete_journey":
        paths.add(folder / "table_sec8_conversion_sensitivity_full.csv")
    return paths


def expected_outputs(dataset):
    if dataset != "all":
        return dataset_outputs(dataset)
    return set().union(*(dataset_outputs(ds) for ds in g.DATASETS),
                       {TABLES / "table_sec5_1_descriptives.csv", TABLES / "table2_datasets_actual.csv", INDEX})


def artifact_stamp(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def verify_receipt(root, dataset, *, job_id=None):
    # A fresh single-dataset receipt takes precedence; a full receipt can also
    # verify a single dataset without requiring unrelated datasets' outputs.
    own = root / receipt_path(dataset)
    path = own if own.exists() else root / receipt_path("all")
    receipt = read_json(path)
    expected_scope = dataset if path == own else "all"
    scope = g.DATASETS if expected_scope == "all" else (expected_scope,)
    if (receipt.get("schema") != SCHEMA or receipt.get("seed") != g.SEED or receipt.get("n_resamples") != g.N_BOOT
            or tuple(receipt["datasets"]) != scope or (job_id and receipt.get("job_id") != job_id)):
        raise ValueError(f"Wrong scope, seed or allocation: {path}")
    required = {p.as_posix() for p in expected_outputs(expected_scope)}
    if set(receipt["artifacts"]) != required:
        raise ValueError(f"Incomplete or unexpected manuscript outputs in {path}")
    checked = expected_outputs(dataset)
    mismatches = [p for p in checked if artifact_stamp(root / p) != receipt["artifacts"][p.as_posix()]
                  or receipt["artifacts"][p.as_posix()][0] == 0]
    if mismatches:
        raise ValueError(f"Stale or empty manuscript outputs: {sorted(mismatches)}")
    if dataset == "all":
        validate_index(root, read_json(root / INDEX))
    return len(checked)


def build_dataset(root, dataset, write, render_fig5):
    import matplotlib.pyplot as plt

    proc = g.proc_path(root, dataset)
    focal, cats = dataset_inputs(root, dataset)
    slates = main_slates(root, dataset, focal)
    sets = target_strata(proc, focal)
    composition = slates["method"].isin(COMPOSITION_METHODS)
    scored = g.score_slates(slates.loc[composition], focal, sets, cats)
    scored.update(g.score_slates(slates.loc[~composition], focal, {s: sets[s] for s in ("all", "new_explore")}, cats))
    folder = TABLES / dataset
    cond, equal, dist, pmf = g.conditional_tables(scored, focal)
    fig5 = g.fig5_paths(dataset)
    for stem, data in zip(g.FIG5_TABLES, (cond, equal, dist, pmf), strict=True):
        write(fig5[stem], data)
    render_fig5(lambda stem, fig: write(fig5[f"{stem}_png"], fig), cond, equal)
    b1, full = uncertainty_tables(pd.read_csv(root / folder / f"table5a_18_{dataset}.csv"), scored, focal, sets)
    write(folder / f"table_b1_paired_vs_bct_{dataset}.csv", b1.assign(dataset=dataset))
    write(folder / f"table5a_18_full_se_{dataset}.csv", full)
    write(folder / f"table6_composition_full_{dataset}.csv",
          composition_table(pd.read_csv(root / folder / f"table6_composition_{dataset}.csv"), scored, sets))
    if dataset in UNIFIED_SUFFIX:
        write(folder / f"table10_unified_{UNIFIED_SUFFIX[dataset]}.csv", unified_table10(root, dataset, focal, scored))
    if dataset == "complete_journey":
        write(folder / "table_sec8_conversion_sensitivity_full.csv", cj_conversion(root, focal, slates))
    del scored, slates, sets
    if dataset == "instacart":
        reliability = reliability_figure(pd.read_csv(root / folder / "brier_heldout_reliability.csv"))
        write(FIGURES / dataset / "appendix_b_reliability_diagram.png", reliability)
        plt.close(reliability)
        write(TABLES / "table11_guide_complete.csv",
              table11_supplement(root, pd.read_csv(root / TABLES / "table11_guide.csv"), cats, len(focal)))
    print(f"{dataset}: packaged manuscript assets ({len(focal):,} focal orders)", flush=True)
    return descriptive_rows(root, dataset, len(focal))


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--dataset", choices=("all", *g.DATASETS), default="all")
    cli.add_argument("--verify-only", action="store_true", help="Check existing path/size/mtime receipts without scoring")
    args = cli.parse_args(argv)
    job_id = os.environ.get("EXPCTL_SLURM_JOB_ID") or os.environ.get("SLURM_JOB_ID")
    if args.verify_only:
        print(f"Manuscript Part 1 PASS: {verify_receipt(ROOT, args.dataset, job_id=job_id)} verified artifacts")
        return
    if not os.environ.get("SLURM_JOB_ID"):
        cli.error("Build on a Slurm CPU compute node; only --verify-only is supported on the login node")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("MPLBACKEND", "Agg")
    from tempfile import TemporaryDirectory

    scope = g.DATASETS if args.dataset == "all" else (args.dataset,)
    rendered = step8_builder()
    # Stage the whole bundle: a failed computation cannot overwrite Step 8 figs
    # or publish a new receipt for a partially regenerated package.
    with TemporaryDirectory(prefix=".part1_", dir=ROOT / TABLES) as tmp:
        stage = Path(tmp)
        written = set()

        def write(path, obj):
            if path in written:
                raise ValueError(f"Duplicate manuscript output: {path}")
            g.write_artifact(stage / path, obj)
            written.add(path)

        summaries = [build_dataset(ROOT, ds, write, rendered.render_fig5) for ds in scope]
        if args.dataset == "all":
            descriptive, actual = map(pd.DataFrame, zip(*summaries, strict=True))
            for name, data in (("table_sec5_1_descriptives", descriptive), ("table2_datasets_actual", actual)):
                require_finite(data, data.select_dtypes(include="number").columns, name)
                write(TABLES / f"{name}.csv", data)
            index = artifact_index()
            validate_index(ROOT, index, staging=stage)
            write(INDEX, index)
        if written != expected_outputs(args.dataset):
            raise ValueError("Generated paths differ from the manuscript receipt contract")
        for path in sorted(written):
            dest = ROOT / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            (stage / path).replace(dest)
        g.write_artifact(ROOT / receipt_path(args.dataset),
                         dict(schema=SCHEMA, datasets=list(scope), seed=g.SEED, n_resamples=g.N_BOOT, job_id=job_id,
                              artifacts={p.as_posix(): artifact_stamp(ROOT / p) for p in sorted(written)}))
    print(f"Manuscript Part 1 PASS: {verify_receipt(ROOT, args.dataset, job_id=job_id)} verified artifacts")


if __name__ == "__main__":
    main()
