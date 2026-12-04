"""Step 8 CPU builder: Guidebook H1/H2 tables and figures from stored slates."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--dataset", choices=("all", "instacart", "online_retail_ii", "complete_journey"), default="all")
    p.add_argument("--seed", type=int, choices=(13,), default=13, help="Formal paired cohort uses seed 13")
    scope = p.add_mutually_exclusive_group()
    scope.add_argument("--only-table11", action="store_true", help="Refresh the global table after the L5 gap runs")
    scope.add_argument("--skip-table11", action="store_true")
    p.add_argument("--verify-only", action="store_true", help="Verify the current allocation's artifact receipt")
    return p.parse_args(argv)


def render_fig5(save, cond, equal):
    import matplotlib.pyplot as plt
    from slate_basket.visualization.style import apply_isr_style

    apply_isr_style()
    colors = {"BCT": "#2254a0", "Coverage-Greedy": "#127545", "AR-Gen": "#c54c2e"}
    ticks = dict(xticks=range(1, 7), xticklabels=["1", "2", "3", "4", "5", "6+"])
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot([1, 6], [1, 6], "--", c="#777777", lw=1, label="Each hit a new category")
    for method, grp in cond.groupby("method", sort=False):
        ax.plot(grp["h"], grp["covered_categories"], "o-", label=method, color=colors[method])
    ax.set(xlabel="Item hits h (orders differ across methods)", ylabel="Covered target categories",
           title="(a) Descriptive: conditional means", **ticks)
    ax.legend(frameon=False, ncol=2)
    ax.text(.99, .02, "6+ pooled; diagonal ends at h = 6", ha="right",
            transform=ax.transAxes, fontsize=8)
    save("fig5a_cond_means", fig)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    pair_colors = ["#127545", "#c54c2e", "#555555"]
    ax.axhline(0, color="#777777", lw=.8)
    for j, (pair, grp) in enumerate(equal.groupby("pair", sort=False)):
        x = grp["h"] + (j-1)*.13
        ax.plot(x, grp["estimate"].to_numpy(dtype=float), "o-", color=pair_colors[j], ms=4, label=pair)
        grp = grp.dropna(subset=["ci_low", "ci_high"])
        x = x.loc[grp.index]
        ax.vlines(x, grp["ci_low"], grp["ci_high"], color=pair_colors[j])
        for bound in ("ci_low", "ci_high"):
            ax.hlines(grp[bound], x-.035, x+.035, color=pair_colors[j])
    ax.set(xlabel="Hits, equal for both methods in the same order",
           ylabel="Δ covered categories (95% CI)", title="(b) Paired within order", **ticks)
    ax.legend(frameon=False, fontsize=8)
    for row in equal.loc[equal["pair"].eq("AR-Gen - BCT")].itertuples():
        share = f"{row.tie_share:.0%}" if row.n_either_hits_bin else "—"
        ax.text(row.h, -.16, share, color=colors["AR-Gen"], ha="center",
                fontsize=8, transform=ax.get_xaxis_transform())
    fig.subplots_adjust(bottom=.27)
    fig.text(.5, .04, "AR-Gen / BCT exact ties among orders where either method is in the hit bin",
             ha="center", fontsize=8)
    save("fig5b_equal_hits_18", fig)
    plt.close(fig)


def render_figures(dataset, save, table, ranks, cond, equal, budget, paired):
    import matplotlib.pyplot as plt
    from slate_basket.analysis import guidebook_h1h2 as g
    from slate_basket.analysis import study2_structure as s2
    from slate_basket.visualization.style import LEVEL_COLORS, apply_isr_style

    apply_isr_style()
    colors = {"Coverage-Greedy": "#127545", "Pairwise-Greedy": "#4294ab", "BCT": "#2254a0",
              "LLM-SID-Gen+CovRL": "#9945aa", "AR-Gen": "#c54c2e"}
    subset = table.loc[~table["is_control"]]
    fig, ax = plt.subplots(figsize=(9, 8))
    for row in subset.itertuples():
        color = colors.get(row.method, "#777777")
        bold = row.method in colors
        ax.plot([0, 1], [row.rank_recall, row.rank_catcov], "o-", c=color, lw=2.2 if bold else 0.8,
                alpha=1 if bold else 0.48, zorder=3 if bold else 2)
    # Order labels by metric rank, spreading tied methods without moving the rank markers.
    for x, metric, align, dx in ((0, "recall", "right", -.045), (1, "catcov", "left", .045)):
        col = f"rank_{metric}"
        for label_y, row in enumerate(subset.sort_values([col, "method"]).itertuples(), 1):
            rank_y = getattr(row, col)
            ax.annotate(row.method, xy=(x, rank_y), xytext=(x + dx, label_y), ha=align, va="center",
                        c=colors.get(row.method, "#555555"), weight="bold" if row.method in colors else "normal",
                        arrowprops=dict(arrowstyle="-", color="#bbbbbb", lw=.5) if label_y != rank_y else None)
    subtitle = "   ·   ".join(
        f"ρ{n} = {r['estimate']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]"
        if r["estimate"] is not None else f"ρ{n} undefined"
        for n in (18, 17) for r in (ranks[f"rho_{n}"],)
    )
    display_name = {"instacart": "Instacart", "online_retail_ii": "Online Retail II", "complete_journey": "Complete Journey"}.get(dataset, dataset.replace("_", " ").title())
    ax.set(title=f"{display_name} · formal method ranks\n{subtitle}",
           xticks=[0, 1], xticklabels=["Recall@10 rank", "CatCov@10 rank"],
           yticks=[1, 5, 10, 15, 18], ylim=(18.7, .3), xlim=(-.4, 1.48))
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(length=0)
    save("fig4_rank_bump_18", fig)
    plt.close(fig)

    render_fig5(save, cond, equal)

    # Reuse the original Figure 6 visual and orientation without rewriting its live filenames.
    fig_paired = paired.copy()
    inverse = fig_paired["pair"].eq("Coverage-Greedy - AR-Gen")
    fig_paired.loc[inverse, "pair"] = "AR-Gen - Coverage-Greedy"
    for col in ("delta_catcov", "delta_covered_categories"):
        fig_paired.loc[inverse, col] *= -1
    for metric in ("recall", "catcov"):
        a, b = f"{metric}_a", f"{metric}_b"
        fig_paired.loc[~inverse, [a, b]] = fig_paired.loc[~inverse, [b, a]].to_numpy()
    reversal, heat = s2._fig6_data(fig_paired, 5)
    for stem, count in (("fig6_structure_18", False), ("appendix_fig6_covered_categories_18", True)):
        save(stem, (reversal, heat, count))

    panels = (("recall", "Recall"), ("catcov", "Category coverage"),
              ("covered_categories", "Covered category count"),
              ("complete_common_le5", "Complete (common |T| ≤ 5)"),
              ("complete_native_le_k", "Complete (native |T| ≤ K)"))
    fig, grid = plt.subplots(2, 3, figsize=(13, 7.6), layout="constrained")
    for ax, (col, title) in zip(grid.flat, panels):
        for method, grp in budget.groupby("method", sort=False):
            diff = method in ("DMSG-H", "DDBC-H")
            ax.plot(grp["k"], grp[col], marker=".", lw=1.6 if method in colors else .8,
                    ls="--" if diff else ":", alpha=1 if method in colors else .65,
                    color=colors.get(method, LEVEL_COLORS[g.LEVELS[method]]),
                    label=method)
        ax.set(title=title, xlabel="Slots K", xticks=g.BUDGETS)
    lines, labels = grid.flat[0].get_legend_handles_labels()
    grid.flat[-1].axis("off")
    grid.flat[-1].legend(lines, labels, loc="center", ncol=2, frameon=False, fontsize=8)
    fig.suptitle("Stored-slate prefixes · diffusion fixed horizon M=20 · L5 stops at K=10")
    save("fig7_slot_budget_18", fig)
    plt.close(fig)


def build_dataset(dataset):
    import pandas as pd
    from slate_basket.analysis import guidebook_h1h2 as g
    from slate_basket.analysis import study2_structure as s2
    from slate_basket.data.statistics import build_user_item_history, load_training_statistics

    proc = g.proc_path(ROOT, dataset)
    src = ROOT / "outputs/slates" / dataset
    tables = ROOT / "outputs/tables" / dataset
    figs = ROOT / "outputs/figures" / dataset
    outputs = []

    def save(stem, data, ext="csv", folder=tables):
        path = folder / f"{stem}_{dataset}.{ext}"
        g.write_artifact(path, data)
        outputs.append(path)

    masks = proc / "masks.parquet"
    users = pd.read_parquet(proc / "users.parquet")
    cats = pd.read_parquet(proc / "items.parquet").set_index("item_idx")["category_id"].to_dict()
    pool = g.pool_path(ROOT, dataset)
    focal = g.parquet_rows(masks, split="test", masks=[g.MAIN]).sort_values(g.KEYS).reset_index(drop=True)
    if not focal["user_id"].is_unique or set(focal["user_id"]) != set(users["user_id"]):
        raise ValueError("Main test must cover exactly one order for every eligible user")
    focal = g.attach_pools(focal, pool)
    orders = g.read_orders(proc)
    histories = build_user_item_history(orders, include_val=True)
    stats = load_training_statistics(proc)
    sets = g.target_sets(focal, histories, stats)

    def read_slates(paths, methods, split, mask):
        rows = pd.concat([g.parquet_rows(p, split=split, masks=[mask], methods=methods) for p in paths],
                         ignore_index=True)
        g.require_metadata(rows, dataset=dataset, seed=g.SEED, pool_id=g.POOL)
        return rows

    l4_path = g.base_path(ROOT, dataset)
    l5_paths = ([src / "slates_phase4_l5_qwen1p5b_full108k.parquet"] if dataset == "instacart" else
                [src / f"slates_l5_{tag}qwen1p5b_full_main_N200_seed13.parquet" for tag in ("", "covrl_")])
    base = read_slates([l4_path], (*g.L04, "AR-Static"), "test", g.MAIN)
    l5 = read_slates(l5_paths, g.L5, "test", g.MAIN)
    prefix = src / "sec6" / f"slates_pool_prefix_{dataset}.parquet"
    if prefix.exists():
        control = read_slates([prefix], ["Pool-prefix@10"], "test", g.MAIN)
        linked = control.set_index(g.KEYS).reindex(g.index_of(focal))
        if not all(list(s) == list(p[:10]) for s, p in zip(linked["slate"], focal["candidate_pool"], strict=True)):
            raise ValueError("Step 6 pool prefix does not match frozen pool order")
    else:
        control = focal[g.KEYS].assign(method="Pool-prefix@10", k=10,
                                      slate=[p[:10] for p in focal["candidate_pool"]])
    combined = pd.concat([base, l5, control], ignore_index=True)
    g.validate_slates(base, focal, (*g.L04, "AR-Static"), k=20)
    g.validate_slates(pd.concat([l5, control], ignore_index=True), focal, (*g.L5, "Pool-prefix@10"))
    scored = g.score_slates(combined, focal, sets, cats, g.BUDGETS)
    del combined, base, l5, control

    ceiling = json.loads((pool.parent / f"ceilings_{g.POOL}.json").read_text())[g.MAIN]
    multi = tables / f"multiseed_table5_{dataset}.csv"
    multiseed = pd.read_csv(multi).set_index("method", verify_integrity=True) if multi.exists() else None
    table, ranks = g.table5a(scored, focal, ceiling, multiseed)
    save("table5a_18", table)
    save("table6_composition", g.composition_table(scored, focal, sets))
    cond, equal, dist, pmf = g.conditional_tables(scored, focal)
    for stem, data in zip(g.FIG5_TABLES, (cond, equal, dist, pmf), strict=True):
        save(stem, data)
    budget = g.slot_budget_table(scored, focal)
    save("fig7_slot_budget_18", budget)

    val = g.selection_cohort(g.parquet_rows(masks, split="val", masks=[g.MAIN]), users)
    val = g.attach_pools(val.sort_values(g.KEYS).reset_index(drop=True), pool)
    baseline = read_slates([l4_path], g.L04, "val", g.MAIN)
    baseline = baseline.loc[baseline["user_id"].isin(val["user_id"])]
    selection_paths = sorted((src / "step8").glob("slates_l5_selection_*.parquet"))
    val_l5 = None
    selection_note = "No full validation prediction file"
    nested = g.selection_methods(baseline, None, val)
    g.validate_slates(baseline, val, g.L04)
    if selection_paths:
        try:
            # Read whole files; filtering out test rows would hide a labeling error.
            candidate = pd.concat([pd.read_parquet(p) for p in selection_paths], ignore_index=True)
            g.require_metadata(candidate, dataset=dataset, seed=g.SEED, pool_id=g.POOL)
            verified_sets = g.selection_methods(baseline, candidate, val)
            for slate_file in selection_paths:
                sidecar = slate_file.with_name(f"pools_{slate_file.stem.removeprefix('slates_')}.parquet")
                if sidecar.exists():
                    frozen = pd.read_parquet(sidecar).set_index(g.KEYS, verify_integrity=True)
                    native = val.set_index(g.KEYS, verify_integrity=True)
                    if not frozen.index.isin(native.index).all() or not frozen["pool_id"].eq(g.POOL).all() or not all(
                        list(a) == list(b) for a, b in zip(frozen["candidate_pool"],
                                                          native.loc[frozen.index, "candidate_pool"], strict=True)
                    ):
                        raise ValueError("L5 selection pools differ from the shared native validation pool")
            g.validate_slates(candidate, val, g.L5)
        except (KeyError, ValueError) as exc:
            selection_note = f"L5 selection no-go: {exc}"
            print(f"{dataset}: {selection_note}", file=sys.stderr, flush=True)
        else:
            nested, val_l5 = verified_sets, candidate
            selection_note = "Four formal L5 methods cover the same complete validation selection keys"
    val_rows = baseline if val_l5 is None else pd.concat([baseline, val_l5], ignore_index=True)
    val_scores = g.score_slates(val_rows, val, g.target_sets(val), cats)
    save("table7_selection", g.table7(val_scores, scored, focal["user_id"], nested, len(val)))

    features = s2.compute_order_structure_features(focal, focal, cats, histories, stats, orders)
    features = features.merge(focal[g.KEYS].assign(basket_size=focal["n_observed"] + focal["n_target"]),
                              on=g.KEYS, how="left", validate="one_to_one")
    paired = g.paired_structure(scored, features)
    save("table8_structure", g.structure_table(paired))
    frozen = g.frozen_tifu_slates(orders, focal, stats)
    g.validate_slates(frozen, focal, ["TIFU-KNN-frozen-train-bank"])
    frozen_dir = src / "step8"
    save("slates_tifu_frozen_train", frozen.assign(
        dataset=dataset, level="L0", seed=g.SEED, pool_id=g.POOL, checkpoint="train-only neighbor bank",
        forward_passes=1), "parquet", frozen_dir)
    stored_frozen = pd.read_parquet(outputs[-1])
    frozen_scores = g.score_slates(stored_frozen, focal, {k: sets[k] for k in ("all", "repeat", "new_explore")}, cats)
    save("tifu_frozen_train_sensitivity", g.tifu_table(scored, frozen_scores, focal))

    def plot_save(stem, obj):
        if isinstance(obj, tuple):
            reversal, heat, count = obj
            # Render with the repository figure helper into a Step 8-specific destination.
            figs.mkdir(parents=True, exist_ok=True)
            path = figs / f"{stem}_{dataset}.png"
            s2._plot_fig6(reversal, heat, path, 10, 5, count_version=count)
            outputs.append(path)
        else:
            save(stem, obj, "png", figs)

    render_figures(dataset, plot_save, table, ranks, cond, equal, budget, paired)
    save("table5a_18_summary", dict(dataset=dataset, seed=g.SEED, n_orders=len(focal),
         n_users=focal["user_id"].nunique(), n_resamples=g.N_BOOT, bootstrap_seed=g.BOOT_SEED,
         formal_methods=list(g.FORMAL), formal_count=18, no_pop_count=17,
         control_rows=[*g.CONTROLS, "Pool-Ceiling@10"], complete_at_10_eligible_share=focal["n_target"].le(10).mean(),
         appendix_c1_passed=True, ranks=ranks, l5_selection_available=val_l5 is not None,
         selection_orders=len(val), l5_selection_status=selection_note, seed_sd_available=multiseed is not None,
         seed_sd_seeds=[13, 29, 47] if multiseed is not None else [],
         l5_training_seeds=[13], pool_prefix_source="Step 6" if prefix.exists() else "frozen main_N200",
         user_uncertainty=g.BOOT, strata_definition="nonempty target subsets; overlapping strata"), "json")
    print(f"{dataset}: formal 18/17 methods, {len(focal)} orders, L5 selection={val_l5 is not None}", flush=True)
    return outputs


def artifact_stamp(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def verify_artifacts(root, artifacts):
    """Only the Fig. 5/C.3 bundle may be superseded by a Part 1 receipt."""
    from slate_basket.analysis import guidebook_h1h2 as g

    replaced = set()
    for dataset in g.DATASETS:
        bundle = {path.as_posix() for path in g.fig5_paths(dataset).values()}
        if not any(name in artifacts and artifact_stamp(root / name) != artifacts[name] for name in bundle):
            continue
        for suffix in ("", f"_{dataset}"):
            path = root / f"outputs/tables/part1_packager_receipt{suffix}.json"
            if not path.is_file():
                continue
            receipt = json.loads(path.read_text())
            stamps = receipt["artifacts"]
            if (receipt.get("schema") == "manuscript_part1_v1" and receipt.get("seed") == g.SEED
                    and dataset in receipt["datasets"] and bundle <= stamps.keys()
                    and all(artifact_stamp(root / name) == stamps[name] for name in bundle)):
                replaced |= bundle
                break
    for name, stamp in artifacts.items():
        if name not in replaced and artifact_stamp(root / name) != stamp:
            raise ValueError(f"Changed artifact: {root / name}")


def main(argv=None):
    args = parse_args(argv)
    from slate_basket.analysis import guidebook_h1h2 as g

    suffix = "table11" if args.only_table11 else args.dataset + ("_no_table11" if args.skip_table11 else "")
    receipt = ROOT / "outputs/tables" / f"step8_cpu_{suffix}.json"
    job = os.environ.get("EXPCTL_SLURM_JOB_ID") or os.environ.get("SLURM_JOB_ID")
    if args.verify_only:
        data = json.loads(receipt.read_text())
        if (job and data["job_id"] != job) or not data["artifacts"]:
            raise ValueError("Missing Step 8 evidence for this allocation")
        verify_artifacts(ROOT, data["artifacts"])
        print(f"Step 8 CPU PASS: {len(data['artifacts'])} verified artifacts")
        return
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("Build tables and figures on a Slurm compute node")
    os.environ.setdefault("MPLBACKEND", "Agg")
    outputs = []
    if not args.only_table11:
        for dataset in g.DATASETS if args.dataset == "all" else (args.dataset,):
            outputs.extend(build_dataset(dataset))
    if not args.skip_table11:
        path = ROOT / "outputs/tables/table11_guide.csv"
        g.write_artifact(path, g.table11_guide(ROOT))
        outputs.append(path)
    g.write_artifact(receipt, dict(job_id=job, seed=g.SEED, artifacts={
        str(f.relative_to(ROOT)): artifact_stamp(f) for f in outputs
    }))


if __name__ == "__main__":
    main()
