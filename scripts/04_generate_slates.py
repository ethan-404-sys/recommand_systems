"""Step 4: Calibrate, tune on disjoint val roles, and store L0–L4 slates."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import pickle
import time
from pathlib import Path
import numpy as np
import pandas as pd

from slate_basket.calibration.isotonic import HitProbabilityCalibrator, raw_hit_probabilities
from slate_basket.data.datasets import SUPPORTED_DATASETS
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
from slate_basket.models.l4_generative.ar_gen import ARGenRecommender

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


def _build_user_history(orders_df: pd.DataFrame, include_val: bool) -> dict[str, dict[int, int]]:
    # Keep orders in their native dtype; history consumers use string lookup keys.
    return {str(uid): hist for uid, hist in build_user_item_history(orders_df, include_val=include_val).items()}


def _merge_pools_and_masks(pools_df: pd.DataFrame, masks_df: pd.DataFrame) -> pd.DataFrame:
    """Align each pool row to one mask, preserving pool order and native IDs."""
    keys = ["split", "user_id", "order_id", "mask_id"]
    masks = masks_df[keys + ["observed_items", "target_items", "n_observed", "n_target"]]
    if pools_df["user_id"].dtype == masks["user_id"].dtype:
        merged = pools_df.merge(masks, on=keys, how="inner", sort=False, validate="one_to_one")
    else:
        # Match 1 to "1" but never to "001"; keep the pool's original user_id column.
        key = "_user_id_key"
        pools = pools_df.assign(**{key: pools_df["user_id"].astype(str)})
        masks = masks.assign(**{key: masks["user_id"].astype(str)}).drop(columns="user_id")
        keys[1] = key
        merged = pools.merge(masks, on=keys, how="inner", sort=False, validate="one_to_one").drop(columns=key)

    if len(merged) != len(pools_df):
        raise ValueError(f"Missing masks for {len(pools_df) - len(merged):,} of {len(pools_df):,} pool rows")
    return merged.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and store slates for all available models.")
    parser.add_argument("--dataset", required=True, choices=SUPPORTED_DATASETS)
    parser.add_argument("--pool-tag", default="main_N200")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--slates-tag", help="Default: phase2 with an AR-Gen checkpoint, otherwise phase1.")
    parser.add_argument("--k", type=int, help="Default: 20 for phase2, otherwise 10.")
    parser.add_argument("--workers", type=int, default=8, help="Thread workers for batched TIFU-KNN & L2/L3 re-ranking")
    args = parser.parse_args()

    proc_dir = PROJECT_ROOT / "data" / "processed" / args.dataset
    pool_dir = PROJECT_ROOT / "data" / "pools" / args.dataset
    ckpt_dir = PROJECT_ROOT / "outputs" / "checkpoints" / args.dataset
    ar_path = ckpt_dir / f"ar_gen_seed{args.seed}.pt"
    has_ar = ar_path.is_file()
    slates_tag = args.slates_tag or ("phase2" if has_ar else "phase1")
    if args.k is None:
        args.k = 20 if slates_tag == "phase2" else 10
    if args.k < 1:
        parser.error("--k must be positive")
    k_tune = min(10, args.k)
    slate_dir = PROJECT_ROOT / "outputs" / "slates" / args.dataset
    slate_dir.mkdir(parents=True, exist_ok=True)

    items_df = pd.read_parquet(proc_dir / "items.parquet")
    orders_df = pd.read_parquet(proc_dir / "orders.parquet")
    users_df = pd.read_parquet(proc_dir / "users.parquet")
    masks_df = pd.read_parquet(proc_dir / "masks.parquet")
    pools_df = pd.read_parquet(pool_dir / f"pools_{args.pool_tag}.parquet")
    stats = load_training_statistics(proc_dir)

    item_to_cat = dict(zip(items_df["item_idx"].to_numpy(), items_df["category_id"].to_numpy()))
    user_role = dict(zip(users_df["user_id"].astype(str), users_df["val_role"].to_numpy()))
    eval_df = _merge_pools_and_masks(pools_df, masks_df)
    eval_roles = eval_df["user_id"].astype(str).map(user_role)

    print(
        f"=== Generating {slates_tag} slates for {args.dataset} [{args.pool_tag}, k={args.k}]: "
        f"{len(eval_df):,} (order, mask) instances (workers={args.workers}) ===",
        flush=True,
    )

    val_hist = _build_user_history(orders_df, include_val=False)
    test_hist = _build_user_history(orders_df, include_val=True)
    val_seqs = _build_user_sequences(orders_df, include_val=False)
    test_seqs = _build_user_sequences(orders_df, include_val=True)

    # Load trained models
    bct = BCTRecommender.load(ckpt_dir / f"bct_seed{args.seed}.pt")
    sas = SASRecRecommender.load(ckpt_dir / f"sasrec_seed{args.seed}.pt")
    with (ckpt_dir / "type_then_item.pkl").open("rb") as f:
        tti: TypeThenItemScorer = pickle.load(f)
    norm_emb = bct.get_normalized_item_embeddings()

    # Pre-compute batched BCT and SASRec scores across ALL eval instances (fast on GPU!)
    t_score0 = time.perf_counter()
    rows_data = list(eval_df.itertuples(index=False))
    user_keys = [str(r.user_id) for r in rows_data]
    hist_list = [
        (val_hist if r.split == "val" else test_hist).get(uid, {})
        for r, uid in zip(rows_data, user_keys)
    ]
    obs_list = [list(r.observed_items) for r in rows_data]
    pool_list = [list(r.candidate_pool) for r in rows_data]
    seq_list = [
        (val_seqs if r.split == "val" else test_seqs).get(uid, []) + list(r.observed_items)
        for r, uid in zip(rows_data, user_keys)
    ]

    bct_scores_all = bct.score_batch_candidates(hist_list, obs_list, pool_list, batch_size=1024)
    bct_ms_per_order = (time.perf_counter() - t_score0) * 1000.0 / max(1, len(eval_df))

    t_sas0 = time.perf_counter()
    sas_scores_all = sas.score_batch_candidates(seq_list, pool_list, batch_size=1024)
    sas_ms_per_order = (time.perf_counter() - t_sas0) * 1000.0 / max(1, len(eval_df))
    print(f"Scored BCT ({bct_ms_per_order:.3f} ms/order) and SASRec ({sas_ms_per_order:.3f} ms/order).", flush=True)

    # --- Held-out Isotonic Calibration strictly on val_role == 'calibration' (half_basket_main) ---
    calibrator = HitProbabilityCalibrator()
    cal_mask = (
        (eval_df["split"] == "val")
        & (eval_df["mask_id"] == "half_basket_main")
        & (eval_roles == "calibration")
    )
    cal_idxs = np.flatnonzero(cal_mask.to_numpy())
    calibrator.fit_expected_m(
        eval_df.loc[cal_idxs, "n_observed"].to_numpy(),
        eval_df.loc[cal_idxs, "n_target"].to_numpy(),
    )
    cal_raw_probs = []
    cal_labels = []
    for idx in cal_idxs:
        r = rows_data[idx]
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
    for idx, r in enumerate(rows_data):
        m_hat = 1.0 if r.mask_id == "leave_one" else (3.0 if r.mask_id == "leave_multi_m3" else calibrator.get_expected_m(int(r.n_observed)))
        rp = raw_hit_probabilities(bct_scores_all[idx], expected_m=m_hat)
        cal_probs_all[idx] = calibrator.transform(rp)

    # --- Hyperparameter tuning strictly on val_role == 'tuning' (half_basket_main) ---
    tune_mask = (
        (eval_df["split"] == "val")
        & (eval_df["mask_id"] == "half_basket_main")
        & (eval_roles == "tuning")
    )
    tune_idxs = np.flatnonzero(tune_mask.to_numpy())[:1000]  # cap at 1000 tuning users for fast grid search

    def _tune_grid(grid, fn):
        best_val, best_hp = -1.0, grid[0]
        for hp in grid:
            covs = []
            for idx in tune_idxs:
                r = rows_data[idx]
                pool_arr = np.asarray(r.candidate_pool, dtype=np.int32)
                cats_arr = np.array([item_to_cat[int(it)] for it in pool_arr], dtype=np.int64)
                sl = fn(idx, pool_arr, cats_arr, hp)
                covs.append(catcov_at_k(sl, set(int(x) for x in r.target_items), item_to_cat, k_tune))
            score = float(np.mean(covs))
            if score > best_val:
                best_val, best_hp = score, hp
        return best_hp, best_val

    best_mmr_lam, mmr_val = _tune_grid(
        [0.3, 0.5, 0.7, 0.85],
        lambda i, p, c, hp: mmr_select(p, bct_scores_all[i], norm_emb, k=k_tune, lam=hp),
    )
    best_dpp_theta, dpp_val = _tune_grid(
        [0.5, 0.7, 0.85, 0.95],
        lambda i, p, c, hp: dpp_greedy_map_select(p, bct_scores_all[i], norm_emb, k=k_tune, theta=hp),
    )
    best_pw_gamma, pw_val = _tune_grid(
        [0.1, 0.25, 0.5, 0.75],
        lambda i, p, c, hp: pairwise_greedy_select(p, cal_probs_all[i], c, stats, k=k_tune, gamma=hp),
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
    t_tifu0 = time.perf_counter()
    tifu_val = TIFUKNNRecommender(stats=stats, n_items=len(items_df), k_neighbors=100)
    tifu_val.fit(orders_df[orders_df["split"] == "train"].sort_values(["user_id", "order_seq"]))
    tifu_test = TIFUKNNRecommender(stats=stats, n_items=len(items_df), k_neighbors=100)
    tifu_test.fit(orders_df[orders_df["split"].isin(["train", "val"])].sort_values(["user_id", "order_seq"]))

    # Pre-compute batched TIFU-KNN slates in parallel chunks across val & test splits
    n_total = len(rows_data)
    tifu_slates: list[list[int]] = [[] for _ in range(n_total)]
    tifu_lats: list[float] = [0.0] * n_total

    def _run_tifu_split(split_name: str, model: TIFUKNNRecommender) -> None:
        idxs = [i for i, r in enumerate(rows_data) if r.split == split_name]
        if not idxs:
            return
        n_w = max(1, min(args.workers, len(idxs)))
        chunk_sz = max(128, (len(idxs) + n_w * 4 - 1) // (n_w * 4))
        sub_chunks = [idxs[s : s + chunk_sz] for s in range(0, len(idxs), chunk_sz)]

        def _work(c_idxs: list[int]) -> tuple[list[int], list[list[int]], list[float]]:
            u_ids = [user_keys[i] for i in c_idxs]
            o_l = [obs_list[i] for i in c_idxs]
            p_l = [pool_list[i] for i in c_idxs]
            sls, lts = model.recommend_slates_batch(u_ids, o_l, p_l, k=args.k, batch_size=128)
            return c_idxs, sls, lts

        if n_w == 1:
            for sc in sub_chunks:
                c_i, sls, lts = _work(sc)
                for ii, sl, lt in zip(c_i, sls, lts):
                    tifu_slates[ii] = sl
                    tifu_lats[ii] = lt
        else:
            with ThreadPoolExecutor(max_workers=n_w) as ex:
                for c_i, sls, lts in ex.map(_work, sub_chunks):
                    for ii, sl, lt in zip(c_i, sls, lts):
                        tifu_slates[ii] = sl
                        tifu_lats[ii] = lt

    _run_tifu_split("val", tifu_val)
    _run_tifu_split("test", tifu_test)
    print(f"Computed batched TIFU-KNN slates in {time.perf_counter() - t_tifu0:.1f}s.", flush=True)

    pop_rec = PopRecommender(stats=stats)
    gp_val = GPTopFreqRecommender(stats=stats, user_hist_freq=val_hist)
    gp_test = GPTopFreqRecommender(stats=stats, user_hist_freq=test_hist)

    if has_ar:
        del bct, sas  # Only their CPU scores and embeddings are needed below.
        ar_gen = ARGenRecommender.load(ar_path)
        t_ar = time.perf_counter()
        static_scores = ar_gen.score_static_batch(hist_list, obs_list, pool_list)
        static_slates = [
            [int(pool[i]) for i in np.argsort(-scores[:len(pool)], kind="stable")[:args.k]]
            for pool, scores in zip(pool_list, static_scores, strict=True)
        ]
        static_ms = (time.perf_counter() - t_ar) * 1000.0 / n_total
        del static_scores
        t_ar = time.perf_counter()
        ar_slates, _ = ar_gen.generate_slates_batch(hist_list, obs_list, pool_list, k=args.k, beam_width=1)
        ar_ms = (time.perf_counter() - t_ar) * 1000.0 / n_total
        print(f"Scored AR-Static ({static_ms:.3f} ms/order) and AR-Gen ({ar_ms:.3f} ms/order).", flush=True)

    # --- Assemble unified stored slates in parallel chunks ---
    t_gen0 = time.perf_counter()

    def _gen_chunk(bounds: tuple[int, int]) -> list[dict]:
        s_idx, e_idx = bounds
        out_rows: list[dict] = []

        def _append(r, method: str, level: str, ckpt: str, slate: list[int], lat_ms: float, fp: int) -> None:
            out_rows.append(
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

        for idx in range(s_idx, e_idx):
            r = rows_data[idx]
            pool_arr = np.asarray(r.candidate_pool, dtype=np.int32)
            cats_arr = np.array([item_to_cat[int(it)] for it in pool_arr], dtype=np.int64)
            obs_cats = [item_to_cat[int(it)] for it in r.observed_items if int(it) in item_to_cat]
            u_hist = hist_list[idx]

            inst = BasketInstance(
                dataset=args.dataset,
                user_id=user_keys[idx],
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
            _append(r, "Pop", "L0", "train_stats", rec_pop.slate, rec_pop.latency_ms, 0)

            rec_gp = (gp_val if r.split == "val" else gp_test).recommend_slate(inst, k=args.k)
            _append(r, "GP-TopFreq", "L0", "train_stats", rec_gp.slate, rec_gp.latency_ms, 0)

            _append(r, "TIFU-KNN", "L0", "tifu_knn", tifu_slates[idx], tifu_lats[idx], 1)

            # L1: SASRec, BCT
            s_ord = np.argsort(-sas_scores_all[idx], kind="mergesort")[: args.k]
            _append(r, "SASRec", "L1", f"sasrec_seed{args.seed}", [int(pool_arr[i]) for i in s_ord], sas_ms_per_order, 1)

            b_ord = np.argsort(-bct_scores_all[idx], kind="mergesort")[: args.k]
            _append(r, "BCT", "L1", f"bct_seed{args.seed}", [int(pool_arr[i]) for i in b_ord], bct_ms_per_order, 1)

            # L2: MMR, DPP
            t0 = time.perf_counter()
            sl_mmr = mmr_select(pool_arr, bct_scores_all[idx], norm_emb, k=args.k, lam=best_mmr_lam)
            _append(r, "MMR", "L2", f"bct_seed{args.seed}+mmr", sl_mmr, bct_ms_per_order + (time.perf_counter() - t0) * 1000.0, 1)

            t0 = time.perf_counter()
            sl_dpp = dpp_greedy_map_select(pool_arr, bct_scores_all[idx], norm_emb, k=args.k, theta=best_dpp_theta)
            _append(r, "DPP", "L2", f"bct_seed{args.seed}+dpp", sl_dpp, bct_ms_per_order + (time.perf_counter() - t0) * 1000.0, 1)

            # L3: Coverage-Greedy, Pairwise-Greedy, Type-then-Item
            t0 = time.perf_counter()
            sl_cg = coverage_greedy_select(pool_arr, cal_probs_all[idx], cats_arr, k=args.k)
            _append(r, "Coverage-Greedy", "L3", f"bct_seed{args.seed}+iso", sl_cg, bct_ms_per_order + (time.perf_counter() - t0) * 1000.0, 1)

            t0 = time.perf_counter()
            sl_pg = pairwise_greedy_select(pool_arr, cal_probs_all[idx], cats_arr, stats, k=args.k, gamma=best_pw_gamma)
            _append(r, "Pairwise-Greedy", "L3", f"bct_seed{args.seed}+lift", sl_pg, bct_ms_per_order + (time.perf_counter() - t0) * 1000.0, 1)

            t0 = time.perf_counter()
            sl_tti = tti.select_slate(pool_arr, cal_probs_all[idx], cats_arr, obs_cats, u_hist, item_to_cat, k=args.k)
            _append(r, "Type-then-Item", "L3", f"bct_seed{args.seed}+tti", sl_tti, bct_ms_per_order + (time.perf_counter() - t0) * 1000.0, 1)

            if has_ar:
                _append(r, "AR-Static", "L4", ar_path.stem, static_slates[idx], static_ms, 1)
                _append(r, "AR-Gen", "L4", ar_path.stem, ar_slates[idx], ar_ms, args.k)

        return out_rows

    n_workers = max(1, min(args.workers, n_total))
    chunk_size = max(1, (n_total + n_workers * 4 - 1) // (n_workers * 4))
    chunks = [(s, min(n_total, s + chunk_size)) for s in range(0, n_total, chunk_size)]

    all_rows: list[dict] = []
    if n_workers == 1:
        for b in chunks:
            all_rows.extend(_gen_chunk(b))
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            for part in ex.map(_gen_chunk, chunks):
                all_rows.extend(part)

    print(f"Assembled stored slates in {time.perf_counter() - t_gen0:.1f}s.", flush=True)
    slates_df = pd.DataFrame.from_records(all_rows)
    out_path = slate_dir / f"slates_{slates_tag}_{args.pool_tag}_seed{args.seed}.parquet"
    save_slates(slates_df, out_path)
    print(f"Saved {len(slates_df):,} stored slates across {slates_df['method'].nunique()} methods -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
