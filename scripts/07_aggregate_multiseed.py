"""Step 7: Aggregate multi-seed (13, 29, 47) Phase 2 results across Study 1, Study 2, Study 3 Panel B, and Section 8."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from slate_basket.data.datasets import SUPPORTED_DATASETS

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _seed_dir(dataset: str, seed: int) -> Path:
    base = PROJECT_ROOT / "outputs" / "tables" / dataset
    return base if seed == 13 else base / f"seed{seed}"


def aggregate_dataset(dataset: str, seeds: list[int]) -> dict:
    # 1. Study 1 Table 5 (half_basket_main) + Spearman rho
    t5_frames = []
    rho_records = []
    expected_methods: set[tuple[str, str]] | None = None
    for seed in seeds:
        sdir = _seed_dir(dataset, seed)
        t5 = pd.read_csv(sdir / f"table5_{dataset}_half_basket_main.csv")
        t5 = t5[t5["method"] != "Pool ceiling"].copy()
        methods = set(zip(t5["level"], t5["method"]))
        if not methods or len(methods) != len(t5):
            raise ValueError(f"{dataset} seed {seed}: empty or duplicate Study 1 method rows")
        if expected_methods is not None and methods != expected_methods:
            raise ValueError(f"{dataset} seed {seed}: Study 1 method set differs across seeds; do not mix Phase 2 and Phase 3 L4")
        expected_methods = methods
        t5["seed"] = seed
        t5_frames.append(t5)

        s1 = json.loads((sdir / f"study1_summary_{dataset}.json").read_text(encoding="utf-8"))
        hb = s1["regimes"]["half_basket_main"]
        rho_records.append(
            {
                "seed": seed,
                "rho_all": float(hb["spearman_all"]["spearman_rho"]),
                "rho_no_pop": float(hb["spearman_no_pop"]["spearman_rho"]),
                "rho_high_pop": hb["target_subsets_table6"].get("high_pop", {}).get("spearman_rho"),
                "rho_leave_multi_m3": float(s1["regimes"]["leave_multi_m3"]["spearman_all"]["spearman_rho"]),
                "rho_leave_one": float(s1["regimes"]["leave_one"]["spearman_all"]["spearman_rho"]),
            }
        )

    t5_all = pd.concat(t5_frames, ignore_index=True)
    study1_agg = (
        t5_all.groupby(["level", "method"], sort=False)
        .agg(
            recall_mean=("recall", "mean"),
            recall_sd=("recall", "std"),
            catcov_mean=("catcov", "mean"),
            catcov_sd=("catcov", "std"),
            rank_recall_mean=("rank_recall", "mean"),
            rank_catcov_mean=("rank_catcov", "mean"),
            repeat_recall_mean=("repeat_recall", "mean"),
            explore_recall_mean=("explore_recall", "mean"),
        )
        .reset_index()
    )
    study1_agg["rank_shift_rec_to_cov"] = study1_agg["rank_recall_mean"] - study1_agg["rank_catcov_mean"]

    rho_df = pd.DataFrame(rho_records)
    rho_summary = {}
    for col in ["rho_all", "rho_no_pop", "rho_high_pop", "rho_leave_multi_m3", "rho_leave_one"]:
        values = rho_df[col].dropna()
        if col == "rho_high_pop" and len(values) != len(seeds):
            # Study 1 omits this subset when the support threshold is unmet.
            rho_summary[col] = {"mean": None, "sd": None, "n_seeds_defined": len(values)}
        else:
            rho_summary[col] = {"mean": float(values.mean()), "sd": float(values.std(ddof=1))}

    # 2. Study 2 Table 8 key coefficients + Fig 7 slot budget Coverage-Greedy - BCT
    t8_frames = []
    f7_frames = []
    for seed in seeds:
        sdir = _seed_dir(dataset, seed)
        t8 = pd.read_csv(sdir / "table8_determinants_reversal_and_gains.csv")
        if not np.isfinite(t8[["coef", "ci_low", "ci_high"]].to_numpy(dtype=float)).all():
            raise ValueError(f"{dataset} seed {seed}: non-finite Study 2 coefficients or intervals")
        t8["seed"] = seed
        t8_frames.append(t8)

        f7 = pd.read_csv(sdir / "fig7_slot_budget.csv")
        f7["seed"] = seed
        f7_frames.append(f7)

    t8_all = pd.concat(t8_frames, ignore_index=True)
    t8_key = (
        t8_all.groupby(["panel", "pair", "term"], sort=False)
        .agg(coef_mean=("coef", "mean"), coef_sd=("coef", "std"), ci_low_min=("ci_low", "min"),
             ci_high_max=("ci_high", "max"), n_seeds_defined=("seed", "nunique"))
        .reset_index()
    )

    f7_all = pd.concat(f7_frames, ignore_index=True)
    f7_cg = f7_all[f7_all["method"] == "Coverage-Greedy"]
    f7_cg_bct = []
    for k_val in sorted(f7_cg["k"].unique()):
        sub_r = f7_cg[(f7_cg["k"] == k_val) & (f7_cg["metric"] == "Recall")]["delta_vs_bct"]
        sub_c = f7_cg[(f7_cg["k"] == k_val) & (f7_cg["metric"] == "CatCov")]["delta_vs_bct"]
        f7_cg_bct.append(
            {
                "k": int(k_val),
                "cg_minus_bct_recall_mean": float(sub_r.mean()),
                "cg_minus_bct_recall_sd": float(sub_r.std(ddof=1)) if len(seeds) > 1 else 0.0,
                "cg_minus_bct_catcov_mean": float(sub_c.mean()),
                "cg_minus_bct_catcov_sd": float(sub_c.std(ddof=1)) if len(seeds) > 1 else 0.0,
            }
        )

    # 3. Study 3 Panel B (Table 9B)
    t9_frames = []
    for seed in seeds:
        sdir = _seed_dir(dataset, seed)
        t9 = pd.read_csv(sdir / f"table9_panel_b_{dataset}.csv")
        t9["seed"] = seed
        t9_frames.append(t9)
    t9_all = pd.concat(t9_frames, ignore_index=True)
    panel_b_agg = (
        t9_all.groupby(["method_a", "method_b"], sort=False)
        .agg(
            recall_delta_mean=("recall_delta_mean", "mean"),
            recall_delta_sd=("recall_delta_mean", "std"),
            catcov_delta_mean=("catcov_delta_mean", "mean"),
            catcov_delta_sd=("catcov_delta_mean", "std"),
        )
        .reset_index()
    )

    # 4. Section 8 Economic Value (Complete Journey only)
    sec8_summary = None
    if dataset == "complete_journey":
        promo_frames = []
        rev_frames = []
        for seed in seeds:
            sdir = _seed_dir(dataset, seed)
            p_df = pd.read_csv(sdir / "table_sec8_promotional_slots.csv")
            p_df["seed"] = seed
            promo_frames.append(p_df)
            r_df = pd.read_csv(sdir / "table_sec8_revcov.csv")
            r_df["seed"] = seed
            rev_frames.append(r_df)
        promo_all = pd.concat(promo_frames, ignore_index=True)
        promo_agg = (
            promo_all.groupby(["method", "p"], sort=False)
            .agg(
                catcov_mean=("catcov", "mean"),
                catcov_sd=("catcov", "std"),
                loss_pp_mean=("loss_pp", "mean"),
                loss_pp_sd=("loss_pp", "std"),
            )
            .reset_index()
        )
        rev_all = pd.concat(rev_frames, ignore_index=True)
        rev_agg = (
            rev_all.groupby("method", sort=False)
            .agg(
                revcov_mean=("revcov", "mean"),
                revcov_sd=("revcov", "std"),
                gap_delta_vs_bct_mean=("gap_delta_vs_bct", "mean"),
                gap_delta_vs_bct_sd=("gap_delta_vs_bct", "std"),
            )
            .reset_index()
        )
        sec8_summary = {
            "promotional_slots": promo_agg.to_dict(orient="records"),
            "revcov": rev_agg.to_dict(orient="records"),
        }

    out_dir = PROJECT_ROOT / "outputs" / "tables" / dataset
    study1_agg.to_csv(out_dir / f"multiseed_table5_{dataset}.csv", index=False)
    panel_b_agg.to_csv(out_dir / f"multiseed_table9_panel_b_{dataset}.csv", index=False)

    t8_selected = t8_key[
        ((t8_key["panel"] == "A") & (t8_key["pair"] == "Pooled") & (t8_key["term"].isin(["target_concentration", "within_cat_npmi_std", "candidate_reachability"])))
        | ((t8_key["panel"] == "B") & (t8_key["pair"] == "Coverage-Greedy - BCT") & (t8_key["term"].isin(["cat_share", "cat_share_sq", "candidate_reachability"])))
    ].copy()
    # A regression term can be estimable in only one seed; its cross-seed SD is undefined.
    t8_selected["coef_sd"] = t8_selected["coef_sd"].astype(object).where(t8_selected["n_seeds_defined"].gt(1), None)
    summary = {
        "dataset": dataset,
        "seeds": seeds,
        "spearman_rho": rho_summary,
        "study1_methods": study1_agg.to_dict(orient="records"),
        "study2_key_terms": t8_selected.to_dict(orient="records"),
        "study2_fig7_cg_vs_bct": f7_cg_bct,
        "study3_panel_b": panel_b_agg.to_dict(orient="records"),
        "section8": sec8_summary,
    }
    (out_dir / f"multiseed_summary_{dataset}.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate seed results with a consistent Study 1 method set.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[13, 29, 47])
    parser.add_argument("--datasets", nargs="+", default=["complete_journey", "instacart"], choices=SUPPORTED_DATASETS)
    args = parser.parse_args()
    if len(set(args.seeds)) < 2 or len(args.seeds) != len(set(args.seeds)):
        parser.error("Provide at least two distinct seeds")

    for ds in args.datasets:
        res = aggregate_dataset(ds, args.seeds)
        print(f"\n=== {len(args.seeds)}-Seed Summary: {ds} (seeds={args.seeds}) ===")
        print("Spearman rho:", json.dumps(res["spearman_rho"], indent=2))
        df_s1 = pd.DataFrame(res["study1_methods"])[
            ["level", "method", "recall_mean", "recall_sd", "catcov_mean", "catcov_sd", "rank_recall_mean", "rank_catcov_mean"]
        ]
        print(df_s1.to_string(index=False))
        print("\nStudy 2 key terms:")
        print(pd.DataFrame(res["study2_key_terms"]).to_string(index=False))
        print("\nStudy 2 Fig 7 (Coverage-Greedy - BCT):")
        print(pd.DataFrame(res["study2_fig7_cg_vs_bct"]).to_string(index=False))
        print("\nStudy 3 Panel B:")
        print(pd.DataFrame(res["study3_panel_b"]).to_string(index=False))
        if res["section8"]:
            print("\nSection 8 Promo Slots (p=3):")
            p_df = pd.DataFrame(res["section8"]["promotional_slots"])
            print(p_df[p_df["p"] == 3].to_string(index=False))


if __name__ == "__main__":
    main()
