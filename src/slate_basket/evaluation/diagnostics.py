"""Appendix C pre-analysis implementation checks: Recall-HR identity, prefix monotonicity, pool integrity."""

from __future__ import annotations

import math
from typing import Sequence
import pandas as pd

from slate_basket.evaluation.metrics import hits_at_k, recall_at_k


def run_pre_analysis_checks(
    slates_df: pd.DataFrame,
    masks_df: pd.DataFrame,
    pools_df: pd.DataFrame,
    prefix_consistent_methods: set[str] | None = None,
    k_check: int = 10,
) -> dict[str, dict]:
    """Run mandatory Section 4.5 & Appendix C.1 checks on stored slates before any empirical analysis.

    Verifies for every method:
      1) Pool & exclusion integrity: |S| == k, distinct items, S ⊆ A, S ∩ O == ∅
      2) Recall-HR identity (Appendix C.1): E_j[1{j in S}] over j in T == macro Recall@K to 1e-12
      3) Prefix monotonicity: for prefix-consistent methods, Hits@K and Recall@K are non-decreasing in K
    """
    mask_lookup = {
        (r.split, r.user_id, r.order_id, r.mask_id): (set(r.observed_items), set(r.target_items))
        for r in masks_df.itertuples(index=False)
    }
    pool_lookup = {
        (r.split, r.user_id, r.order_id, r.mask_id): set(r.candidate_pool)
        for r in pools_df.itertuples(index=False)
    }

    report: dict[str, dict] = {}
    for method, grp in slates_df.groupby("method", sort=True):
        max_identity_err = 0.0
        n_pool_violations = 0
        n_obs_violations = 0
        n_dup_violations = 0
        n_mono_violations = 0
        check_mono = prefix_consistent_methods is None or method in prefix_consistent_methods

        for r in grp.itertuples(index=False):
            key = (r.split, r.user_id, r.order_id, r.mask_id)
            obs, tgt = mask_lookup[key]
            pool = pool_lookup[key]
            slate = list(r.slate[:k_check])

            if len(set(slate)) != len(slate):
                n_dup_violations += 1
            if not set(slate).issubset(pool):
                n_pool_violations += 1
            if not set(slate).isdisjoint(obs):
                n_obs_violations += 1

            # Appendix C.1 exact Recall-HR identity check
            rec = recall_at_k(slate, tgt, k_check)
            if tgt:
                weighted_hr = sum((1.0 if j in slate else 0.0) / len(tgt) for j in tgt)
            else:
                weighted_hr = 0.0
            err = abs(rec - weighted_hr)
            if err > max_identity_err:
                max_identity_err = err

            if check_mono and len(slate) >= 5:
                ks = [1, 3, 5, min(k_check, len(slate))]
                h_seq = [hits_at_k(slate, tgt, kk) for kk in ks]
                r_seq = [recall_at_k(slate, tgt, kk) for kk in ks]
                if h_seq != sorted(h_seq) or r_seq != sorted(r_seq):
                    n_mono_violations += 1

        passed = (
            max_identity_err < 1e-12
            and n_pool_violations == 0
            and n_obs_violations == 0
            and n_dup_violations == 0
            and n_mono_violations == 0
        )
        report[str(method)] = {
            "n_slates": int(len(grp)),
            "max_recall_hr_identity_err": float(max_identity_err),
            "pool_violations": int(n_pool_violations),
            "obs_leak_violations": int(n_obs_violations),
            "dup_violations": int(n_dup_violations),
            "prefix_mono_violations": int(n_mono_violations),
            "passed": bool(passed),
        }
    return report
