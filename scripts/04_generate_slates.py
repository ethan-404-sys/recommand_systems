"""Step 4 (Phase 1): Calibrate, tune on disjoint val splits, and generate stored slates for L0-L3 (10 methods)."""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
import numpy as np
import pandas as pd

from slate_basket.calibration.isotonic import HitProbabilityCalibrator, raw_hit_probabilities
from slate_basket.data.statistics import build_user_item_history, load_training_statistics
from slate_basket.evaluation.metrics import catcov_at_k
from slate_basket.evaluation.slate_store import save_slates
from slate_basket.models.base import BasketInstance
from slate_basket.models.l0_frequency.gp_topfreq import GPTopFreqRecommender
from slate_basket.models.l0_frequency.pop import PopRecommender
from slate_basket.models.l0_frequency.tifu_knn import TIFUKNNRecommender
from slate_basket.models.l1_independent.bct import BCTRecommender
from slate_basket.models.l1_independent.sasrec import SASRecRecommender
from slate_basket.models.l2_diversity.dpp import dpp_greedy_map_select
from slate_basket.models.l2_diversity.mmr import mmr_select
from slate_basket.models.l3_rerank.coverage_greedy import coverage_greedy_select
from slate_basket.models.l3_rerank.pairwise_greedy import pairwise_greedy_select
from slate_basket.models.l3_rerank.type_then_item import TypeThenItemScorer

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _build_user_sequences(orders_df: pd.DataFrame, include_val: bool, max_tail: int = 48) -> dict[str, list[int]]:
    allowed = {"train", "val"} if include_val else {"train"}
    sub = orders_df[orders_df["split"].isin(allowed)].sort_values(["user_id", "order_seq"])
    seqs: dict[str, list[int]] = {}
    for uid, grp in sub.groupby("user_id", sort=False):
        flat: list[int] = []
        for items in grp["items"]:
            flat.extend(int(x) for x in items)
        seqs[str(uid)] = flat[-max_tail:]
    return seqs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and store L0-L3 slates for RQ1 Phase 1.")
    parser.add_argument("--dataset", required=True, choices=["instacart", "complete_journey"])
    parser.add_argument("--pool-tag", default="main_N200")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    proc_dir = PROJECT_ROOT / "data" / "processed" / args.dataset
    pool_dir = PROJECT_ROOT / "data" / "pools" / args.dataset
    ckpt_dir = PROJECT_ROOT / "outputs" / "checkpoints" / args.dataset
    slate_dir = PROJECT_ROOT / "outputs" / "slates" / args.dataset
    slate_dir.mkdir(parents=True, exist_ok=True)

    items_df = pd.read_parquet(proc_dir / "items.parquet")
    orders_df = pd.read_parquet(proc_dir / "orders.parquet")
    users_df = pd.read_parquet(proc_dir / "users.parquet")
    masks_df = pd.read_parquet(proc_dir / "masks.parquet")
    pools_df = pd.read_parquet(pool_dir / f"pools_{args.pool_tag}.parquet")
    stats = load_training_statistics(proc_dir)

    item_to_cat = dict(zip(items_df["item_idx"].to_numpy(), items_df["category_id"].to_numpy()))
    user_role = dict(zip(users_df["user_id"].to_numpy(), users_df["val_role"].to_numpy()))

    # Merge pools with masks (exact 1-to-1 alignment on split, user_id, order_id, mask_id)
    eval_df = pools_df.merge(
        masks_df[["split", "user_id", "order_id", "mask_id", "observed_items", "target_items", "n_observed", "n_target"]],
        on=["split", "user_id", "order_id", "mask_id"],
        how="inner",
    ).reset_index(drop=True)

    print(
        f"=== Generating L0-L3 slates for {args.dataset} [{args.pool_tag}]: "
        f"{len(eval_df):,} (order, mask) instances ===",
        flush=True,
    )

    val_hist = build_user_item_history(orders_df, include_val=False)
    test_hist = build_user_item_history(orders_df, include_val=True)
    val_seqs = _build_user_sequences(orders_df, include_val=False)
    test_seqs = _build_user_sequences(orders_df, include_val=True)

    # Load trained models
    bct = BCTRecommender.load(ckpt_dir / f"bct_seed{args.seed}.pt")
    sas = SASRecRecommender.load(ckpt_dir / f"sasrec_seed{args.seed}.pt")
    with (ckpt_dir / "type_then_item.pkl").open("rb") as f:
        tti: TypeThenItemScorer = pickle.load(f)
    norm_emb = bct.get_normalized_item_embeddings()

    # Pre-compute batched BCT and SASRec scores across ALL eval instances (fast!)
    t_score0 = time.perf_counter()
    hist_list = [
        (val_hist.get(r.user_id, {}) if r.split == "val" else test_hist.get(r.user_id, {}))
        for r in eval_df.itertuples(index=False)
    ]
    obs_list = [list(r.observed_items) for r in eval_df.itertuples(index=False)]
    pool_list = [list(r.candidate_pool) for r in eval_df.itertuples(index=False)]
    seq_list = [
        (val_seqs.get(r.user_id, []) if r.split == "val" else test_seqs.get(r.user_id, [])) + list(r.observed_items)
        for r in eval_df.itertuples(index=False)
    ]

    bct_scores_all = bct.score_batch_candidates(hist_list, obs_list, pool_list, batch_size=512)
    bct_ms_per_order = (time.perf_counter() - t_score0) * 1000.0 / max(1, len(eval_df))

    t_sas0 = time.perf_counter()
    sas_scores_all = sas.score_batch_candidates(seq_list, pool_list, batch_size=512)
    sas_ms_per_order = (time.perf_counter() - t_sas0) * 1000.0 / max(1, len(eval_df))
    print(f"Scored BCT ({bct_ms_per_order:.2f} ms/order) and SASRec ({sas_ms_per_order:.2f} ms/order).", flush=True)

    # --- Held-out Isotonic Calibration strictly on val_role == 'calibration' (half_basket_main) ---
    calibrator = HitProbabilityCalibrator()
    cal_mask = (
        (eval_df["split"] == "val")
        & (eval_df["mask_id"] == "half_basket_main")
        & (eval_df["user_id"].map(user_role) == "calibration")
    )
    cal_idxs = np.flatnonzero(cal_mask.to_numpy())
    calibrator.fit_expected_m(
        eval_df.loc[cal_idxs, "n_observed"].to_numpy(),
        eval_df.loc[cal_idxs, "n_target"].to_numpy(),
    )
    cal_raw_probs = []
    cal_labels = []
    for idx in cal_idxs:
        r = eval_df.iloc[idx]
        m_hat = calibrator.get_expected_m(int(r.n_observed))
        rp = raw_hit_probabilities(bct_scores_all[idx], expected_m=m_hat)
        tgt_set = set(int(x) for x in r.target_items)
        lbl = np.array([1.0 if int(it) in tgt_set else 0.0 for it in r.candidate_pool], dtype=np.float64)
        cal_raw_probs.append(rp)
        cal_labels.append(lbl)

    cal_report = calibrator.fit_isotonic(np.concatenate(cal_raw_probs), np.concatenate(cal_labels))
    (slate_dir / f"calibration_report_{args.pool_tag}_seed{args.seed}.json").write_text(
        json.dumps(cal_report.__dict__, indent=2), encoding="utf-8"
    )
    print(
        f"Isotonic calibration (n={cal_report.n_samples:,}): "
        f"raw Brier={cal_report.raw_brier:.5f} -> cal Brier={cal_report.calibrated_brier:.5f}",
        flush=True,
    )

    # Pre-compute calibrated hit probabilities for all instances
    cal_probs_all = np.empty_like(bct_scores_all, dtype=np.float64)
    for idx, r in enumerate(eval_df.itertuples(index=False)):
        m_hat = 1.0 if r.mask_id == "leave_one" else (3.0 if r.mask_id == "leave_multi_m3" else calibrator.get_expected_m(int(r.n_observed)))
        rp = raw_hit_probabilities(bct_scores_all[idx], expected_m=m_hat)
        cal_probs_all[idx] = calibrator.transform(rp)

    # --- Hyperparameter tuning strictly on val_role == 'tuning' (half_basket_main) ---
    tune_mask = (
        (eval_df["split"] == "val")
        & (eval_df["mask_id"] == "half_basket_main")
        & (eval_df["user_id"].map(user_role) == "tuning")
    )
    tune_idxs = np.flatnonzero(tune_mask.to_numpy())[:1000]  # cap at 1000 tuning users for fast grid search

    def _tune_grid(grid, fn):
        best_val, best_hp = -1.0, grid[0]
        for hp in grid:
            covs = []
            for idx in tune_idxs:
                r = eval_df.iloc[idx]
                pool_arr = np.asarray(r.candidate_pool, dtype=np.int32)
                cats_arr = np.array([item_to_cat[int(it)] for it in pool_arr], dtype=np.int64)
                sl = fn(idx, pool_arr, cats_arr, hp)
                covs.append(catcov_at_k(sl, set(int(x) for x in r.target_items), item_to_cat, args.k))
            score = float(np.mean(covs))
            if score > best_val:
                best_val, best_hp = score, hp
        return best_hp, best_val

    best_mmr_lam, mmr_val = _tune_grid(
        [0.3, 0.5, 0.7, 0.85],
        lambda i, p, c, hp: mmr_select(p, bct_scores_all[i], norm_emb, k=args.k, lam=hp),
    )
    best_dpp_theta, dpp_val = _tune_grid(
        [0.5, 0.7, 0.85, 0.95],
        lambda i, p, c, hp: dpp_greedy_map_select(p, bct_scores_all[i], norm_emb, k=args.k, theta=hp),
    )
    best_pw_gamma, pw_val = _tune_grid(
        [0.1, 0.25, 0.5, 0.75],
        lambda i, p, c, hp: pairwise_greedy_select(p, cal_probs_all[i], c, stats, k=args.k, gamma=hp),
    )
    tuned_hps = {
        "mmr_lambda": best_mmr_lam,
        "mmr_val_catcov": mmr_val,
        "dpp_theta": best_dpp_theta,
        "dpp_val_catcov": dpp_val,
        "pairwise_gamma": best_pw_gamma,
        "pairwise_val_catcov": pw_val,
    }
    (slate_dir / f"tuned_hparams_{args.pool_tag}_seed{args.seed}.json").write_text(
        json.dumps(tuned_hps, indent=2), encoding="utf-8"
    )
    print(f"Tuned L2/L3 hyperparams on disjoint tuning split: {tuned_hps}", flush=True)

    # --- Fit TIFU-KNN strictly on train (for val) and train+val (for test) ---
    tifu_val = TIFUKNNRecommender(stats=stats, n_items=len(items_df), k_neighbors=100)
    tifu_val.fit(orders_df[orders_df["split"] == "train"].sort_values(["user_id", "order_seq"]))
    tifu_test = TIFUKNNRecommender(stats=stats, n_items=len(items_df), k_neighbors=100)
    tifu_test.fit(orders_df[orders_df["split"].isin(["train", "val"])].sort_values(["user_id", "order_seq"]))

    pop_rec = PopRecommender(stats=stats)
    gp_val = GPTopFreqRecommender(stats=stats, user_hist_freq=val_hist)
    gp_test = GPTopFreqRecommender(stats=stats, user_hist_freq=test_hist)

    # --- Generate slates for all 10 L0-L3 methods and persist in unified SlateRecord schema ---
    all_rows: list[dict] = []

    def _append_row(r, method: str, level: str, ckpt: str, slate: list[int], lat_ms: float, fp: int):
        all_rows.append(
            {
                "dataset": args.dataset,
                "split": r.split,
                "method": method,
                "level": level,
                "checkpoint": ckpt,
                "seed": args.seed,
                "user_id": r.user_id,
                "order_id": r.order_id,
                "mask_id": r.mask_id,
                "pool_id": args.pool_tag,
                "k": args.k,
                "slate": slate,
                "latency_ms": float(lat_ms),
                "forward_passes": int(fp),
            }
        )

    for idx, r in enumerate(eval_df.itertuples(index=False)):
        pool_arr = np.asarray(r.candidate_pool, dtype=np.int32)
        cats_arr = np.array([item_to_cat[int(it)] for it in pool_arr], dtype=np.int64)
        obs_cats = [item_to_cat[int(it)] for it in r.observed_items if int(it) in item_to_cat]
        u_hist = val_hist.get(r.user_id, {}) if r.split == "val" else test_hist.get(r.user_id, {})

        inst = BasketInstance(
            dataset=args.dataset,
            user_id=r.user_id,
            order_id=r.order_id,
            mask_id=r.mask_id,
            history_items=[],
            observed_items=list(r.observed_items),
            target_items=list(r.target_items),
            candidate_pool=list(r.candidate_pool),
            pool_id=args.pool_tag,
        )

        # L0: Pop, GP-TopFreq, TIFU-KNN
        rec_pop = pop_rec.recommend_slate(inst, k=args.k)
        _append_row(r, "Pop", "L0", "train_stats", rec_pop.slate, rec_pop.latency_ms, 0)

        rec_gp = (gp_val if r.split == "val" else gp_test).recommend_slate(inst, k=args.k)
        _append_row(r, "GP-TopFreq", "L0", "train_stats", rec_gp.slate, rec_gp.latency_ms, 0)

        rec_tifu = (tifu_val if r.split == "val" else tifu_test).recommend_slate(inst, k=args.k)
        _append_row(r, "TIFU-KNN", "L0", "tifu_knn", rec_tifu.slate, rec_tifu.latency_ms, 1)

        # L1: SASRec, BCT
        s_ord = np.argsort(-sas_scores_all[idx], kind="mergesort")[: args.k]
        _append_row(r, "SASRec", "L1", f"sasrec_seed{args.seed}", [int(pool_arr[i]) for i in s_ord], sas_ms_per_order, 1)

        b_ord = np.argsort(-bct_scores_all[idx], kind="mergesort")[: args.k]
        _append_row(r, "BCT", "L1", f"bct_seed{args.seed}", [int(pool_arr[i]) for i in b_ord], bct_ms_per_order, 1)

        # L2: MMR, DPP
        t0 = time.perf_counter()
        sl_mmr = mmr_select(pool_arr, bct_scores_all[idx], norm_emb, k=args.k, lam=best_mmr_lam)
        _append_row(r, "MMR", "L2", f"bct_seed{args.seed}+mmr", sl_mmr, bct_ms_per_order + (time.perf_counter() - t0) * 1000.0, 1)

        t0 = time.perf_counter()
        sl_dpp = dpp_greedy_map_select(pool_arr, bct_scores_all[idx], norm_emb, k=args.k, theta=best_dpp_theta)
        _append_row(r, "DPP", "L2", f"bct_seed{args.seed}+dpp", sl_dpp, bct_ms_per_order + (time.perf_counter() - t0) * 1000.0, 1)

        # L3: Coverage-Greedy, Pairwise-Greedy, Type-then-Item
        t0 = time.perf_counter()
        sl_cg = coverage_greedy_select(pool_arr, cal_probs_all[idx], cats_arr, k=args.k)
        _append_row(r, "Coverage-Greedy", "L3", f"bct_seed{args.seed}+iso", sl_cg, bct_ms_per_order + (time.perf_counter() - t0) * 1000.0, 1)

        t0 = time.perf_counter()
        sl_pg = pairwise_greedy_select(pool_arr, cal_probs_all[idx], cats_arr, stats, k=args.k, gamma=best_pw_gamma)
        _append_row(r, "Pairwise-Greedy", "L3", f"bct_seed{args.seed}+lift", sl_pg, bct_ms_per_order + (time.perf_counter() - t0) * 1000.0, 1)

        t0 = time.perf_counter()
        sl_tti = tti.select_slate(pool_arr, cal_probs_all[idx], cats_arr, obs_cats, u_hist, item_to_cat, k=args.k)
        _append_row(r, "Type-then-Item", "L3", f"bct_seed{args.seed}+tti", sl_tti, bct_ms_per_order + (time.perf_counter() - t0) * 1000.0, 1)

    slates_df = pd.DataFrame.from_records(all_rows)
    out_path = slate_dir / f"slates_phase1_{args.pool_tag}_seed{args.seed}.parquet"
    save_slates(slates_df, out_path)
    print(f"Saved {len(slates_df):,} stored slates across 10 methods -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
