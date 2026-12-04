"""Study 1 (Section 5, RQ1 / H1): Metric misalignment analysis computed strictly from stored slates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from slate_basket.data.statistics import TrainingStatistics, build_user_item_history
from slate_basket.evaluation.inference import paired_user_bootstrap_ci, spearman_rank_bootstrap_ci
from slate_basket.evaluation.metrics import (
    catcov_at_k,
    complete_at_k,
    covered_categories_at_k,
    hits_at_k,
    hr_and_ndcg_single_item,
    recall_at_k,
    revcov_at_k,
)

METHOD_ORDER = [
    ("L0", "Pop"),
    ("L0", "GP-TopFreq"),
    ("L0", "TIFU-KNN"),
    ("L1", "SASRec"),
    ("L1", "BCT"),
    ("L2", "MMR"),
    ("L2", "DPP"),
    ("L3", "Coverage-Greedy"),
    ("L3", "Pairwise-Greedy"),
    ("L3", "Type-then-Item"),
    ("L4", "TIGER-Set"),
    ("L4", "DMSG-H"),
    ("L4", "DDBC-H"),
    ("L4", "AR-Static"),
    ("L4", "AR-Gen"),
    ("L5", "LLM-Rerank"),
    ("L5", "LLM-Cat->Item"),
    ("L5", "LLM-SID-Gen"),
    ("L5", "LLM-SID-Gen+CovRL"),
]


def _order_methods(present: set[str]) -> list[tuple[str, str]]:
    ordered = [(lvl, m) for lvl, m in METHOD_ORDER if m in present]
    known = {m for _, m in ordered}
    for m in sorted(present - known):
        ordered.append(("Other", m))
    return ordered


def score_stored_slates(
    slates_df: pd.DataFrame,
    masks_df: pd.DataFrame,
    item_to_cat: Mapping[int, int],
    user_hist: Mapping[str, Mapping[int, int]],
    stats: TrainingStatistics,
    item_to_price: Mapping[int, float] | None = None,
    k: int = 10,
) -> pd.DataFrame:
    """Compute per-order metrics for every stored slate (single source of truth, Table 4)."""
    mask_lookup = {
        (r.split, r.user_id, r.order_id, r.mask_id): (r.target_items, int(r.n_target))
        for r in masks_df.itertuples(index=False)
    }

    rows: list[dict] = []
    for r in slates_df.itertuples(index=False):
        tgt_list, n_tgt = mask_lookup[(r.split, r.user_id, r.order_id, r.mask_id)]
        tgt_set = set(int(x) for x in tgt_list)
        slate = [int(x) for x in r.slate[:k]]

        h_set = set(user_hist.get(r.user_id, {}).keys())
        rep_tgts = {t for t in tgt_set if t in h_set}
        new_tgts = tgt_set - rep_tgts
        high_pop_tgts = {t for t in tgt_set if stats.high_pop_mask[t]}
        low_pop_tgts = tgt_set - high_pop_tgts

        hits = hits_at_k(slate, tgt_set, k)
        rec = recall_at_k(slate, tgt_set, k)
        cov_cats = covered_categories_at_k(slate, tgt_set, item_to_cat, k)
        catcov = catcov_at_k(slate, tgt_set, item_to_cat, k)
        comp = complete_at_k(slate, tgt_set, k)

        # Single-item legacy HR & nDCG (meaningful for leave_one; also defined when |T|==1)
        if n_tgt == 1:
            hr, ndcg = hr_and_ndcg_single_item(slate, next(iter(tgt_set)), k)
        else:
            hr, ndcg = np.nan, np.nan

        rev = revcov_at_k(slate, tgt_set, item_to_price, k) if item_to_price else np.nan

        rows.append(
            {
                "split": r.split,
                "user_id": r.user_id,
                "order_id": r.order_id,
                "mask_id": r.mask_id,
                "method": r.method,
                "level": r.level,
                "n_target": n_tgt,
                "hits": float(hits),
                "recall": float(rec),
                "covered_categories": float(cov_cats),
                "catcov": float(catcov),
                "complete": float(comp),
                "complete_le_k": float(comp) if n_tgt <= k else np.nan,
                "repeat_recall": float(recall_at_k(slate, rep_tgts, k)) if rep_tgts else np.nan,
                "explore_recall": float(recall_at_k(slate, new_tgts, k)) if new_tgts else np.nan,
                "repeat_catcov": float(catcov_at_k(slate, rep_tgts, item_to_cat, k)) if rep_tgts else np.nan,
                "explore_catcov": float(catcov_at_k(slate, new_tgts, item_to_cat, k)) if new_tgts else np.nan,
                "high_pop_recall": float(recall_at_k(slate, high_pop_tgts, k)) if high_pop_tgts else np.nan,
                "low_pop_recall": float(recall_at_k(slate, low_pop_tgts, k)) if low_pop_tgts else np.nan,
                "high_pop_catcov": float(catcov_at_k(slate, high_pop_tgts, item_to_cat, k)) if high_pop_tgts else np.nan,
                "low_pop_catcov": float(catcov_at_k(slate, low_pop_tgts, item_to_cat, k)) if low_pop_tgts else np.nan,
                "hr": float(hr) if not np.isnan(hr) else np.nan,
                "ndcg": float(ndcg) if not np.isnan(ndcg) else np.nan,
                "revcov": float(rev) if not np.isnan(rev) else np.nan,
                "latency_ms": float(r.latency_ms),
            }
        )
    return pd.DataFrame.from_records(rows)


def run_study1_analysis(
    dataset_name: str,
    per_order_df: pd.DataFrame,
    pools_df: pd.DataFrame,
    users_df: pd.DataFrame,
    out_dir: Path,
    k: int = 10,
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 202602,
) -> dict:
    """Produce full Study 1 (RQ1 / H1) tables and rank-misalignment tests across all 3 holdout regimes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    test_df = per_order_df[per_order_df["split"] == "test"].copy()
    val_df = per_order_df[per_order_df["split"] == "val"].copy()

    present_methods = set(test_df["method"].unique())
    ordered_methods = _order_methods(present_methods)
    method_names = [m for _, m in ordered_methods]

    results: dict = {
        "dataset": dataset_name,
        "k": k,
        "n_methods": len(method_names),
        "methods": method_names,
        "regimes": {},
    }

    # --- 1. Main Table (Table 5A / 5B + leave_multi_m3) & Spearman Rank Alignment ---
    for mask_id in ["half_basket_main", "leave_multi_m3", "leave_one"]:
        sub = test_df[test_df["mask_id"] == mask_id]
        if sub.empty:
            continue

        table_rows: list[dict] = []
        for lvl, m in ordered_methods:
            m_df = sub[sub["method"] == m]
            if m_df.empty:
                continue
            row = {
                "level": lvl,
                "method": m,
                "hits": float(m_df["hits"].mean()),
                "recall": float(m_df["recall"].mean()),
                "covered_categories": float(m_df["covered_categories"].mean()),
                "catcov": float(m_df["catcov"].mean()),
                "complete_le_k": float(m_df["complete_le_k"].dropna().mean()),
                "complete_all": float(m_df["complete"].mean()),
                "repeat_recall": float(m_df["repeat_recall"].dropna().mean()),
                "explore_recall": float(m_df["explore_recall"].dropna().mean()),
                "hr": float(m_df["hr"].dropna().mean()) if m_df["hr"].notna().any() else np.nan,
                "ndcg": float(m_df["ndcg"].dropna().mean()) if m_df["ndcg"].notna().any() else np.nan,
                "revcov": float(m_df["revcov"].dropna().mean()) if m_df["revcov"].notna().any() else np.nan,
                "p50_latency_ms": float(np.percentile(m_df["latency_ms"], 50)),
                "p95_latency_ms": float(np.percentile(m_df["latency_ms"], 95)),
            }
            table_rows.append(row)

        # Append pool ceiling row
        p_sub = pools_df[(pools_df["split"] == "test") & (pools_df["mask_id"] == mask_id)]
        if not p_sub.empty:
            table_rows.append(
                {
                    "level": "Ceiling",
                    "method": "Pool ceiling",
                    "hits": float(p_sub["attainable_hits"].mean()),
                    "recall": float(p_sub["attainable_recall"].mean()),
                    "covered_categories": float(p_sub["attainable_covered_categories"].mean()),
                    "catcov": float(p_sub["attainable_catcov"].mean()),
                    "complete_le_k": np.nan,
                    "complete_all": np.nan,
                    "repeat_recall": np.nan,
                    "explore_recall": np.nan,
                    "hr": float(p_sub["target_in_pool_rate"].mean()) if mask_id == "leave_one" else np.nan,
                    "ndcg": np.nan,
                    "revcov": np.nan,
                    "p50_latency_ms": np.nan,
                    "p95_latency_ms": np.nan,
                }
            )

        tbl = pd.DataFrame(table_rows)
        # Add 1-indexed ranks (excluding Pool ceiling)
        m_mask = tbl["level"] != "Ceiling"
        tbl.loc[m_mask, "rank_recall"] = tbl.loc[m_mask, "recall"].rank(ascending=False, method="min")
        tbl.loc[m_mask, "rank_catcov"] = tbl.loc[m_mask, "catcov"].rank(ascending=False, method="min")
        tbl.to_csv(out_dir / f"table5_{dataset_name}_{mask_id}.csv", index=False)

        # Spearman rank correlation with 2,000-resample user-clustered bootstrap
        piv_rec = sub.pivot(index="user_id", columns="method", values="recall")[method_names]
        piv_cov = sub.pivot(index="user_id", columns="method", values="catcov")[method_names]
        spearman_all = spearman_rank_bootstrap_ci(
            piv_rec.to_numpy(), piv_cov.to_numpy(), n_resamples=n_bootstrap, seed=bootstrap_seed
        )
        no_pop = [m for m in method_names if m != "Pop"]
        spearman_no_pop = spearman_rank_bootstrap_ci(
            piv_rec[no_pop].to_numpy(), piv_cov[no_pop].to_numpy(),
            n_resamples=n_bootstrap, seed=bootstrap_seed,
        )

        # Repeat vs. New & Popularity subset misalignment (Table 6)
        subset_summary = {}
        for label, r_col, c_col in [
            ("all", "recall", "catcov"),
            ("repeat", "repeat_recall", "repeat_catcov"),
            ("new_explore", "explore_recall", "explore_catcov"),
            ("high_pop", "high_pop_recall", "high_pop_catcov"),
            ("low_pop", "low_pop_recall", "low_pop_catcov"),
        ]:
            s_rec = sub.pivot(index="user_id", columns="method", values=r_col)[method_names].dropna()
            s_cov = sub.pivot(index="user_id", columns="method", values=c_col)[method_names].loc[s_rec.index]
            if len(s_rec) >= 10:
                sp = spearman_rank_bootstrap_ci(
                    s_rec.to_numpy(), s_cov.to_numpy(),
                    n_resamples=min(n_bootstrap, 1000), seed=bootstrap_seed,
                )
                subset_summary[label] = {
                    "n_orders": int(len(s_rec)),
                    "bct_recall": float(s_rec["BCT"].mean()) if "BCT" in s_rec else np.nan,
                    "bct_catcov": float(s_cov["BCT"].mean()) if "BCT" in s_cov else np.nan,
                    "cov_greedy_recall": float(s_rec["Coverage-Greedy"].mean()) if "Coverage-Greedy" in s_rec else np.nan,
                    "cov_greedy_catcov": float(s_cov["Coverage-Greedy"].mean()) if "Coverage-Greedy" in s_cov else np.nan,
                    "spearman_rho": sp["spearman_rho"],
                    "ci_low": sp["ci_low"],
                    "ci_high": sp["ci_high"],
                }

        # Table 7: Validation-to-Test model selection impact (strictly on val_role == 'selection')
        selection_impact = {}
        sel_users = set(users_df.loc[users_df["val_role"] == "selection", "user_id"])
        val_sel = val_df[(val_df["mask_id"] == mask_id) & (val_df["user_id"].isin(sel_users))]
        if not val_sel.empty:
            val_means = val_sel.groupby("method")[["recall", "catcov"]].mean()
            best_by_rec = str(val_means["recall"].idxmax())
            best_by_cov = str(val_means["catcov"].idxmax())
            cov_diff = paired_user_bootstrap_ci(
                piv_cov[best_by_cov].to_numpy(), piv_cov[best_by_rec].to_numpy(),
                n_resamples=n_bootstrap, seed=bootstrap_seed,
            )
            rec_diff = paired_user_bootstrap_ci(
                piv_rec[best_by_cov].to_numpy(), piv_rec[best_by_rec].to_numpy(),
                n_resamples=n_bootstrap, seed=bootstrap_seed,
            )
            selection_impact = {
                "candidate_methods": method_names,
                "chosen_by_val_recall": best_by_rec,
                "chosen_by_val_catcov": best_by_cov,
                "test_delta_catcov": cov_diff,
                "test_delta_recall": rec_diff,
            }

        # Equal-hits paired analysis (Figure 5b: Coverage-Greedy vs BCT, Pairwise-Greedy vs BCT)
        equal_hits_rows = []
        if "BCT" in present_methods and "Coverage-Greedy" in present_methods:
            piv_h = sub.pivot(index="user_id", columns="method", values="hits")
            piv_cc = sub.pivot(index="user_id", columns="method", values="covered_categories")
            for pair_b in ["Coverage-Greedy", "Pairwise-Greedy"]:
                if pair_b not in present_methods:
                    continue
                for hit_lvl in [1, 2, 3, 4, 5]:
                    tie_mask = (piv_h["BCT"] == hit_lvl) & (piv_h[pair_b] == hit_lvl)
                    n_tie = int(tie_mask.sum())
                    n_bct_hit = int((piv_h["BCT"] == hit_lvl).sum())
                    if n_tie >= 5:
                        ci = paired_user_bootstrap_ci(
                            piv_cc.loc[tie_mask, pair_b].to_numpy(),
                            piv_cc.loc[tie_mask, "BCT"].to_numpy(),
                            n_resamples=min(n_bootstrap, 1000),
                            seed=bootstrap_seed,
                        )
                        equal_hits_rows.append(
                            {
                                "pair": f"{pair_b} - BCT",
                                "hits": hit_lvl,
                                "n_tied_orders": n_tie,
                                "tie_share_given_bct_hits": n_tie / max(1, n_bct_hit),
                                **ci,
                            }
                        )
        if equal_hits_rows:
            pd.DataFrame(equal_hits_rows).to_csv(
                out_dir / f"fig5_equal_hits_{dataset_name}_{mask_id}.csv", index=False
            )

        results["regimes"][mask_id] = {
            "n_test_orders": int(piv_rec.shape[0]),
            "spearman_all": spearman_all,
            "spearman_no_pop": spearman_no_pop,
            "target_subsets_table6": subset_summary,
            "model_selection_table7": selection_impact,
        }

    (out_dir / f"study1_summary_{dataset_name}.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    return results
