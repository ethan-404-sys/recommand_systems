"""Step 21: zero-retrain Exact4Tok × Coverage-Greedy, CJ decoder and A800 timing probes."""

from __future__ import annotations

import argparse
import copy
import json
import os
from functools import lru_cache
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.isotonic import IsotonicRegression
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slate_basket.analysis import guidebook_h1h2 as guide
from slate_basket.evaluation.slate_store import REQUIRED_SLATE_COLUMNS
from slate_basket.models.l3_rerank.coverage_greedy import coverage_greedy_select

KEYS, MASK, POOL, SEED = guide.KEYS, guide.MAIN, guide.POOL, guide.SEED
K, N, EXACT_BATCH = 10, 200, 32
SIZES = {"complete_journey": 1590, "online_retail_ii": 2770, "instacart": 108963}
TOP = "LLM-Exact4Tok (Top-K)"
RAW = "LLM-Exact4Tok + CG (uncalibrated m-formula)"
LLM = "LLM-Exact4Tok + CG (isotonic, llm_tie)"
POOL_TIE = "LLM-Exact4Tok + CG (isotonic, pool_tie)"
HYBRID_LEVELS = {TOP: "L5", RAW: "L3xL5", LLM: "L3xL5", POOL_TIE: "L3xL5"}
BASE_LEVELS = {"TIFU-KNN": "L0", "Coverage-Greedy": "L3", "BCT": "L1"}
PREFIX, TIFU_CG = "Pool-prefix@10", "TIFU-CG (isotonic, tifu_tie)"
BENCH_METHODS = ("LLM-Exact4Tok (noprefix, Top-K)", "LLM-Exact4Tok + CG (L3xL5)",
                 "LLM-Exact4Tok (prefix, Arm C)")
METRICS = {"Recall@10": ("all", "recall"), "CatCov@10": ("all", "catcov"),
           "CoveredCategories@10": ("all", "covered_categories"),
           "Explore-Recall@10": ("new_explore", "recall")}
EPS = 1e-7
TAU_LIMITS = (0.01, 10000.0)


@lru_cache
def step7():
    # This module and its Step 4 helper have no top-level Torch import.
    # The latter's stage() imports Torch; disk-only functions never call it.
    return runpy.run_path(str(ROOT / "scripts/12_run_l5_ablations.py"))


@lru_cache
def fig10():
    return runpy.run_path(str(ROOT / "scripts/18_run_sid_modality_and_fig10.py"))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", required=True, choices=("l3xl5_hybrid", "cj_decoder_decomp", "timing_bench"))
    parser.add_argument("--dataset", required=True, choices=SIZES)
    parser.add_argument("--cohort", choices=("full", "pilot2k", "out_of_pilot2k"))
    parser.add_argument("--seed", type=int, choices=(SEED,), default=SEED)
    parser.add_argument("--n-bench-orders", type=int, default=None)
    parser.add_argument("--warmup-orders", type=int, default=None)
    parser.add_argument("--precision", choices=("fp32", "bf16"), help="Timing only; default: Fig. 10 FP32")
    parser.add_argument("--verify-only", action="store_true", help="Recheck stored artifacts without importing Torch")
    args = parser.parse_args(argv)
    if args.mode == "cj_decoder_decomp" and args.dataset != "complete_journey":
        parser.error("CJ decoder decomposition requires complete_journey")
    if args.mode != "l3xl5_hybrid" and args.cohort is not None:
        parser.error("--cohort only applies to l3xl5_hybrid")
    if args.mode != "timing_bench":
        if any(x is not None for x in (args.n_bench_orders, args.warmup_orders, args.precision)):
            parser.error("Benchmark options require --mode timing_bench")
    else:
        args.n_bench_orders = 256 if args.n_bench_orders is None else args.n_bench_orders
        args.warmup_orders = 16 if args.warmup_orders is None else args.warmup_orders
        args.precision = args.precision or "fp32"
        if min(args.n_bench_orders, args.warmup_orders) < 1 or (
                args.n_bench_orders + args.warmup_orders > SIZES[args.dataset]):
            parser.error("Measured and warmup counts must be positive and fit within the test cohort")
    if args.mode == "l3xl5_hybrid":
        allowed = ("pilot2k", "out_of_pilot2k") if args.dataset == "instacart" else ("full",)
        args.cohort = args.cohort or allowed[0]
        if args.cohort not in allowed:
            parser.error(f"{args.dataset} requires one of {allowed}")
    args.pool_tag = POOL
    args.model_dir = Path("data/models/Qwen2.5-1.5B-Instruct")
    args.run_tag = "step7-cj-full" if args.mode == "cj_decoder_decomp" else f"step21-{args.cohort or 'timing'}"
    args.infer_batch_size = 16 if args.mode == "cj_decoder_decomp" else 1
    args.exact_batch_size = EXACT_BATCH
    ckpt = ROOT / "outputs/checkpoints" / args.dataset
    variant = "qwen1p5b_pilot2k_full" if args.dataset == "instacart" else "qwen1p5b_full"
    args.sft_checkpoint = ckpt / f"llm_sid_gen_{variant}_seed{SEED}"
    args.covrl_checkpoint = ckpt / f"llm_sid_gen_covrl_{variant}_{POOL}_seed{SEED}"
    return args


def slate_dir(args):
    return ROOT / "outputs/slates" / args.dataset


def output_paths(args):
    tables = ROOT / "outputs/tables" / args.dataset
    probes = slate_dir(args) / "probes"
    if args.mode == "l3xl5_hybrid":
        tag = f"{args.dataset}_{args.cohort}"
        return dict(scores=probes / f"exact4tok_scores_{args.cohort}.parquet",
                    slates=probes / f"slates_l3xl5_{tag}.parquet",
                    table=tables / f"probe_l3xl5_{tag}.csv", summary=tables / f"probe_l3xl5_summary_{tag}.json")
    if args.mode == "cj_decoder_decomp":
        return dict(slates=probes / "slates_cj_decoder_decomp.parquet",
                    table=tables / "table10_decoder_decomposition_step7-cj-full.csv",
                    slots=tables / "decoder_slot_diagnostics_step7-cj-full.csv",
                    summary=tables / "decoder_decomposition_summary_step7-cj-full.json")
    stem = f"probe_exact4tok_timing_{args.dataset}"
    return dict(table=tables / f"{stem}.csv", summary=tables / f"{stem}.json")


def identity(args):
    return dict(mode=args.mode, dataset=args.dataset, cohort=args.cohort, pool_id=POOL, seed=SEED,
                k=K, exact_batch_size=EXACT_BATCH, sft_checkpoint=str(args.sft_checkpoint.resolve()))


def order_sort(frame):
    return frame.sort_values(["user_id", "order_id"]).reset_index(drop=True)


def align(frame, focal):
    actual, expected = guide.index_of(frame), guide.index_of(focal)
    if len(actual) != len(expected) or not actual.isin(expected).all():
        raise ValueError("Stored rows do not match the exact focal key set")
    return frame.set_index(KEYS).loc[expected].reset_index()


def choose_disjoint(panel, pilot, n=2000):
    idx = guide.index_of(panel)
    excluded = guide.index_of(pilot)
    eligible = order_sort(panel.loc[~idx.isin(excluded)])
    if len(eligible) < n:
        raise ValueError("Step 9 panel cannot supply the disjoint test cohort")
    return order_sort(eligible.sample(n=n, random_state=SEED))


def masks(args, split, user_ids=None):
    path = guide.proc_path(ROOT, args.dataset) / "masks.parquet"
    filters = [("split", "==", split), ("mask_id", "==", MASK)]
    if user_ids is not None:
        filters.append(("user_id", "in", list(user_ids)))
    frame = pd.read_parquet(path, filters=filters)
    guide.index_of(frame)
    if frame.empty or not frame["user_id"].is_unique or not frame["order_id"].is_unique:
        raise ValueError(f"Expected one unique {split} focal order per user")
    return order_sort(frame)


def with_pools(args, frame):
    path = guide.pool_path(ROOT, args.dataset)
    pools = pd.read_parquet(path, columns=[*KEYS, "pool_id", "candidate_pool"], filters=[
        ("split", "==", frame["split"].unique().item()), ("mask_id", "==", MASK),
        ("user_id", "in", frame["user_id"].tolist()),
    ])
    focal = guide.join_pools(frame, pools, POOL)
    for row in focal.itertuples(index=False):
        obs, targets, pool = map(set, (row.observed_items, row.target_items, row.candidate_pool))
        if (len(pool) != N or len(row.candidate_pool) != N or obs & pool
                or not targets or obs & targets or len(targets) != row.n_target or len(obs) != row.n_observed):
            raise ValueError(f"Expected a valid frozen mask and exactly {N} legal candidates for order {row.order_id}")
    return focal


def manifest(args, path, method, n, full):
    rows = guide.parquet_rows(path, split="test", masks=[MASK], methods=[method],
                              columns=[*KEYS, "dataset", "pool_id", "seed"])
    guide.require_metadata(rows, dataset=args.dataset, pool_id=POOL, seed=SEED)
    idx = guide.index_of(rows)
    if len(idx) != n or not idx.isin(guide.index_of(full)).all():
        raise ValueError(f"{path}: invalid frozen {n}-order manifest")
    return rows[KEYS]


def test_focal(args):
    full = masks(args, "test")
    if len(full) != SIZES[args.dataset]:
        raise ValueError(f"Incorrect full test size: {len(full)}")
    if args.dataset != "instacart":
        return with_pools(args, full)
    source = slate_dir(args)
    pilot = manifest(args, source / "slates_step7_decoder_decomp_step7-ic-2k.parquet",
                     step7()["ARM_D"], 2000, full)
    chosen = pilot
    if args.cohort == "out_of_pilot2k":
        panel = manifest(args, source / f"slates_phase2_panel_b_{POOL}_seed{SEED}.parquet",
                         "AR-Joint-Coverage", 5000, full)
        chosen = choose_disjoint(panel, pilot)
    return with_pools(args, order_sort(full.merge(chosen, on=KEYS, validate="one_to_one")))


def calibration_focal(args):
    proc = guide.proc_path(ROOT, args.dataset)
    users = pd.read_parquet(proc / "users.parquet", columns=["user_id", "val_role"])
    if (users["user_id"].isna().any() or not users["user_id"].is_unique
            or not users["val_role"].isin(("calibration", "tuning", "selection")).all()):
        raise ValueError("Invalid validation-role assignment")
    cal = users.loc[users["val_role"].eq("calibration")]
    frame = masks(args, "val", cal["user_id"]).merge(cal, on="user_id", validate="one_to_one")
    # Some assigned users have no valid half-basket mask on their val order.
    # Keep every existing eligible mask, not a reconstruction of missing masks.
    if args.dataset == "instacart":
        frame = order_sort(frame.sample(n=1000, random_state=SEED))
    return with_pools(args, frame)


def histories(args, *, test=None, cal=None):
    """Streaming pre-focal histories: calibration never sees its own val basket."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    test_hist = {} if test is None else {u: {} for u in test["user_id"]}
    cal_hist = {} if cal is None else {u: {} for u in cal["user_id"]}
    orders = pq.ParquetFile(guide.proc_path(ROOT, args.dataset) / "orders.parquet")
    users = pa.array(sorted(test_hist.keys() | cal_hist.keys()), type=orders.schema_arrow.field("user_id").type)
    splits = ["train", "val"] if test_hist else ["train"]
    for batch in orders.iter_batches(columns=["split", "user_id", "items"]):
        batch = batch.filter(pc.and_(pc.is_in(batch[0], value_set=pa.array(splits)),
                                     pc.is_in(batch[1], value_set=users)))
        for split, user, items in zip(*(col.to_pylist() for col in batch.columns), strict=True):
            for table in ((test_hist, cal_hist) if split == "train" else (test_hist,)):
                if (counts := table.get(user)) is not None:
                    for item in items:
                        counts[item] = counts.get(item, 0) + 1
    if any(not x for table in (test_hist, cal_hist) for x in table.values()):
        raise ValueError("Missing pre-focal history")
    return test_hist, cal_hist


def score_rows(args, focal, history, score, *, role):
    rows = []
    for i, row in enumerate(focal.itertuples(index=False), 1):
        pool = list(map(int, row.candidate_pool))
        values = score(history[row.user_id], list(map(int, row.observed_items)), pool)
        rows.append(dict(candidate_pool=pool, logprobs=values))
        if i % 128 == 0 or i == len(focal):
            print(f"Exact4Tok {role}: {i:,}/{len(focal):,} orders", flush=True)
    return focal[KEYS].assign(**{key: [r[key] for r in rows] for key in ("candidate_pool", "logprobs")},
                              dataset=args.dataset, seed=SEED, pool_id=POOL, val_role=role,
                              checkpoint=str(args.sft_checkpoint.resolve()), repetition_penalty=1.0,
                              exact_batch_size=EXACT_BATCH, decoder="exact4tok_noprefix")


def validated_scores(args, stored, focal, *, role):
    stored = align(stored, focal)
    guide.require_metadata(stored, dataset=args.dataset, seed=SEED, pool_id=POOL, val_role=role,
                           checkpoint=str(args.sft_checkpoint.resolve()), repetition_penalty=1.0,
                           exact_batch_size=EXACT_BATCH, decoder="exact4tok_noprefix")
    scores, labels = [], []
    for pool, frozen, logp, targets in zip(stored["candidate_pool"], focal["candidate_pool"],
                                          stored["logprobs"], focal["target_items"], strict=True):
        logp = np.asarray(logp, dtype=float)
        if (tuple(pool) != tuple(frozen) or logp.shape != (len(frozen),)
                or not np.isfinite(logp).all() or (logp > 1e-6).any()):
            raise ValueError("Missing/misaligned candidates or invalid exact log probabilities")
        scores.append(logp)
        labels.append(np.isin(pool, targets))
    return scores, labels


def m_formula(logprobs, m, tau):
    logits = np.asarray(logprobs, dtype=float)
    q = softmax((logits - logits.max(axis=-1, keepdims=True)) / tau, axis=-1)
    with np.errstate(divide="ignore"):
        return -np.expm1(np.asarray(m)[..., None] * np.log1p(-q))


def probability_fit(focal, scores, labels):
    if (focal.empty or not focal["split"].eq("val").all() or not focal["val_role"].eq("calibration").all()
            or not focal["user_id"].is_unique or len(scores) != len(labels) or len(scores) != len(focal)):
        raise ValueError("Probability fitting requires only distinct val/calibration users")
    by_obs = focal.groupby("n_observed")["n_target"].mean().to_dict()
    global_m = float(focal["n_target"].mean())
    m = np.array([by_obs[n] for n in focal["n_observed"]])
    y = np.concatenate(labels).astype(float)
    if np.unique(y).tolist() != [0.0, 1.0]:
        raise ValueError("Isotonic fitting requires both positive and negative calibration candidates")
    logits = np.stack(scores)

    def probabilities(log_tau):
        return m_formula(logits, m, np.exp(log_tau)).ravel()

    def objective(log_tau):
        return float(np.mean((probabilities(log_tau) - y) ** 2))

    grid = np.linspace(*np.log(TAU_LIMITS), 31)
    losses = np.array([objective(x) for x in grid])
    best = int(losses.argmin())
    local = minimize_scalar(objective, method="bounded",
                            bounds=(grid[max(0, best - 1)], grid[min(len(grid) - 1, best + 1)]),
                            options={"xatol": 1e-8})
    if not local.success:
        raise ValueError("Calibration-only temperature search did not converge")
    optimum = min([(losses[best], grid[best]), (local.fun, local.x)])
    raw = probabilities(optimum[1])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1 - EPS).fit(raw, y)
    return dict(fit_split="val", fit_role="calibration", n_fit_orders=len(focal), n_fit_candidates=len(y),
                tau=float(np.exp(optimum[1])), tau_search_bounds=list(TAU_LIMITS),
                tau_at_search_boundary=bool(optimum[1] in (grid[0], grid[-1])), global_m=global_m,
                m_by_observed={str(k): v for k, v in by_obs.items()},
                isotonic_x=iso.X_thresholds_.tolist(), isotonic_y=iso.y_thresholds_.tolist(),
                fit_raw_brier=float(optimum[0]))


def hit_probs(logp, n_observed, fit):
    raw = m_formula(logp, fit["m_by_observed"].get(str(n_observed), fit["global_m"]), fit["tau"])
    return raw, np.interp(raw, fit["isotonic_x"], fit["isotonic_y"])


def brier_ece(probs, labels):
    probs, labels = np.concatenate(probs), np.concatenate(labels)
    if (len(probs) != len(labels) or not len(probs) or not np.isfinite(probs).all()
            or (probs < 0).any() or (probs > 1).any()):
        raise ValueError("Invalid held-out calibration predictions")
    bins = np.minimum((probs * 10).astype(int), 9)
    # Weighted bin absolute deviations, using ten equal-width bins.
    residuals = np.bincount(bins, weights=probs - labels, minlength=10)
    return dict(brier=float(np.mean((probs - labels) ** 2)), ece=float(np.abs(residuals).sum() / len(probs)),
                n_candidates=len(probs), n_bins=10)


def topk(pool, logp):
    # Step 7 Arm D uses stable pool order for genuinely equal LLM scores.
    return [int(pool[i]) for i in np.argsort(-np.asarray(logp), kind="stable")[:K]]


def select_cg(pool, probs, cats, logp=None):
    pool = np.asarray(pool)
    categories = np.array([cats[item] for item in pool])
    # CG uses the first maximizer. Ordering the aligned arrays implements
    # lexicographic (gain, logprob, item ID) at *every* slot, not just slot 1.
    # Item ID is the deterministic tertiary key, never pool order in llm_tie.
    i = slice(None) if logp is None else np.lexsort((pool, -np.asarray(logp)))
    return coverage_greedy_select(pool[i], np.asarray(probs)[i], categories[i], k=K)


def exact_scorer(rec):
    from slate_basket.models.l5_llm.llm_rerank import _encode

    decoder = step7()
    cache = {}
    (space,) = _encode(rec.tokenizer, " ")
    forbidden = {space, rec.tokenizer.eos_token_id, rec.tokenizer.pad_token_id}

    def score(history, observed, pool):
        for item in pool:
            if item not in cache:
                sid = rec.sids[item]
                ids = tuple(_encode(rec.tokenizer, sid))
                if not decoder["SID"].fullmatch(sid) or len(ids) != 4 or forbidden.intersection(ids):
                    raise ValueError(f"{item}: expected four atomic non-delimiter SID tokens")
                cache[item] = ids
        tokens = [cache[item] for item in pool]
        if len(set(tokens)) != len(pool):
            raise ValueError("Ambiguous candidate SID mapping")
        values = decoder["cached_sid_logprobs"](rec.model, decoder["basket_prompt"](rec, history, observed),
                                                 tokens, chunk_size=EXACT_BATCH)
        if len(values) != len(pool) or not np.isfinite(values).all():
            raise ValueError("Incomplete or nonfinite exact candidate scores")
        return values

    return score


def baseline_slates(args, focal, *, use_tifu_cg):
    shared = step7()["common"]
    base = shared.read_base(args, focal, BASE_LEVELS, subset=args.dataset == "instacart")
    levels = {**BASE_LEVELS, PREFIX: "Control"}
    path = slate_dir(args) / "sec6" / f"slates_pool_prefix_{args.dataset}.parquet"
    sources = [(path, PREFIX)]
    if use_tifu_cg:
        sources.append((tifu_cg_path(args), TIFU_CG))
    frames = [base]
    for path, method in sources:
        stored = guide.parquet_rows(path, split="test", masks=[MASK], methods=[method])
        rows = stored.merge(focal[KEYS], on=KEYS, validate="many_to_one")
        guide.require_metadata(rows, dataset=args.dataset, pool_id=POOL, seed=SEED)
        guide.check_slate_cohort(rows, focal, [method])
        if not rows["k"].ge(K).all() or not rows["slate"].str.len().ge(K).all():
            raise ValueError(f"{path}: incomplete K=10 baseline")
        if method == PREFIX:
            aligned = align(rows, focal)
            if any(tuple(s[:K]) != tuple(p[:K]) for s, p in zip(aligned["slate"], focal["candidate_pool"])):
                raise ValueError("Stored Pool-prefix@10 differs from frozen pool order")
        else:
            levels[method] = rows["level"].unique().item()
        frames.append(rows.assign(k=K, slate=rows["slate"].map(lambda s: s[:K])))
    return pd.concat(frames, ignore_index=True)[REQUIRED_SLATE_COLUMNS], levels


def tifu_cg_path(args):
    return slate_dir(args) / "probes" / f"slates_tifu_cg_{args.dataset}.parquet"


def native_catalog(args):
    items = pd.read_parquet(guide.proc_path(ROOT, args.dataset) / "items.parquet")
    if not items["item_idx"].is_unique or items["category_id"].isna().any():
        raise ValueError("Invalid native category catalog")
    return items.set_index("item_idx")["category_id"].to_dict()


def hybrid_slates(args, focal, scores, labels, fit, cats):
    picks = {method: [] for method in HYBRID_LEVELS}
    raw_probs, cal_probs = [], []
    for row, logp in zip(focal.itertuples(index=False), scores, strict=True):
        pool = row.candidate_pool
        raw, cal = hit_probs(logp, row.n_observed, fit)
        raw_probs.append(raw)
        cal_probs.append(cal)
        picks[TOP].append(topk(pool, logp))
        picks[RAW].append(select_cg(pool, raw, cats, logp))
        picks[LLM].append(select_cg(pool, cal, cats, logp))
        picks[POOL_TIE].append(select_cg(pool, cal, cats))
    rows = [focal[KEYS].assign(dataset=args.dataset, seed=SEED, pool_id=POOL, k=K,
                               checkpoint=str(args.sft_checkpoint.resolve()), method=method, level=level,
                               slate=picks[method], latency_ms=np.nan, forward_passes=pd.NA)
            for method, level in HYBRID_LEVELS.items()]
    return pd.concat(rows, ignore_index=True), {
        "uncalibrated": brier_ece(raw_probs, labels), "isotonic": brier_ece(cal_probs, labels),
    }


def paired_table(stored, focal, history, cats, methods, comparisons):
    targets = guide.target_sets(focal)["all"]
    explore = [t.difference(history[u]) for t, u in zip(targets, focal["user_id"], strict=True)]
    scored = guide.score_slates(stored, focal, {"all": targets, "new_explore": explore}, cats)
    records = []
    for metric, (stratum, column) in METRICS.items():
        paired = guide.matrix(scored, column, methods=methods, stratum=stratum, k=K)
        eligible = np.array([bool(t) for t in (explore if stratum == "new_explore" else targets)])
        values = paired.to_numpy(dtype=float)
        if not (np.isfinite(values) == eligible[:, None]).all():
            raise ValueError(f"{metric}: methods do not share matching outcome eligibility")
        if not eligible.any():
            raise ValueError(f"{metric}: no eligible orders in the focal cohort")
        point, draws, n = guide.user_bootstrap(values[eligible], focal.loc[eligible, "user_id"])
        for i, method in enumerate(methods):
            records.append(dict(metric=metric, kind="estimate", method=method, reference=None, n_users=n,
                                **guide.interval(point[i], draws[:, i]), p_holm=None))
        tests = []
        for method, reference in comparisons:
            i, j = methods.index(method), methods.index(reference)
            tests.append(dict(metric=metric, kind="paired_delta", method=method, reference=reference, n_users=n,
                              **guide.interval(point[i] - point[j], draws[:, i] - draws[:, j], test=True)))
        for row, p in zip(tests, guide.holm_bonferroni([r["p_value"] for r in tests]), strict=True):
            records.append(dict(row, p_holm=float(p)))
    return pd.DataFrame(records)


def check_slates(stored, focal, levels):
    if set(REQUIRED_SLATE_COLUMNS) - set(stored):
        raise ValueError("Incomplete stored-slate schema")
    if not stored["level"].eq(stored["method"].map(levels)).fillna(False).all():
        raise ValueError("Stored slate levels mismatch")
    if not stored["k"].eq(K).all() or not stored["slate"].str.len().eq(K).all():
        raise ValueError("Expected exact K=10 stored slates")
    # Guidebook helper calls run_pre_analysis_checks(..., expected_keys=focal).
    return guide.validate_slates(stored, focal, levels, k=K)


def check_orders_and_slates(actual, expected, focal):
    guide.check_slate_cohort(actual, focal, expected["method"].unique())
    for method, rows in expected.groupby("method", sort=False):
        got = align(actual.loc[actual["method"].eq(method)], focal)
        want = align(rows, focal)
        if not got["slate"].map(tuple).eq(want["slate"].map(tuple)).all():
            raise ValueError(f"{method}: stored slate does not match ordered reconstruction")
        if not got["checkpoint"].eq(want["checkpoint"]).all():
            raise ValueError(f"{method}: stored checkpoint does not match reconstruction")


def hybrid_analysis(args, stored, focal, history, cats, base_levels):
    guide.require_metadata(stored, dataset=args.dataset, pool_id=POOL, seed=SEED)
    levels = {**HYBRID_LEVELS, **base_levels}
    checks = check_slates(stored, focal, levels)
    contrasts = [(m, b) for m in (RAW, LLM, POOL_TIE) for b in (TOP, *base_levels)]
    contrasts += [(TOP, b) for b in base_levels] + [(LLM, RAW), (LLM, POOL_TIE)]
    table = paired_table(stored, focal, history, cats, tuple(levels), contrasts)
    return table, dict(n_test_orders=len(focal), n_bootstrap=guide.N_BOOT, bootstrap_seed=guide.BOOT_SEED,
                       n_test_candidates=int(focal["candidate_pool"].str.len().sum()),
                       diagnostics=checks, taxonomy="items.parquet:category_id",
                       tifu_cg_included=TIFU_CG in base_levels)


def publish(staged, dst):
    # Only publish a receipt after all the checked payloads; never replace
    # existing runs. The caller holds a per-run lock.
    for name in (*[key for key in staged if key != "summary"], "summary"):
        path = dst[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        os.link(staged[name], path)


def stage_paths(args, directory):
    return {key: Path(directory) / path.name for key, path in output_paths(args).items()}


def load_receipt(args, paths):
    report = step7()["common"].read_json(paths["summary"])
    if any(report.get(key) != value for key, value in identity(args).items()):
        raise ValueError("Receipt doesn't match the requested probe")
    return report


def compare_table(path, expected):
    expected = expected.where(expected.notna(), np.nan)
    pd.testing.assert_frame_equal(pd.read_csv(path), expected, check_dtype=False, check_exact=False,
                                  rtol=1e-10, atol=1e-12)


def gpu_recommender(args, method, *, fp32=False):
    shared = step7()["common"]
    path, config = shared.checkpoint_config(args, method)
    items, names, sids = shared.catalog(args, need_sids=True, need_names=True)
    rec = shared.load_recommender(method, args, items, names, sids)
    if fp32:
        fig10()["fp32_recommender"](rec)
    elif not config["bf16"]:
        raise ValueError("Expected a frozen BF16 Step 7 adapter")
    return rec, path


def run_hybrid(args, paths, staged, job_id):
    focal, cal = test_focal(args), calibration_focal(args)
    test_hist, cal_hist = histories(args, test=focal, cal=cal)
    optional = tifu_cg_path(args).exists()
    base, base_levels = baseline_slates(args, focal, use_tifu_cg=optional)
    rec, _ = gpu_recommender(args, step7()["PARENT"])
    score = exact_scorer(rec)
    raw = pd.concat([score_rows(args, cal, cal_hist, score, role="calibration"),
                     score_rows(args, focal, test_hist, score, role="test")], ignore_index=True)
    guide.write_artifact(staged["scores"], raw)
    del rec, score, raw
    fit, test_probs, generated = rebuild_hybrid(args, staged, focal, cal)
    guide.write_artifact(staged["slates"], pd.concat([generated, base], ignore_index=True))
    table, evidence = hybrid_analysis(args, pd.read_parquet(staged["slates"]), focal, test_hist,
                                      native_catalog(args), base_levels)
    guide.write_artifact(staged["table"], table)
    guide.write_artifact(staged["summary"], dict(identity(args), **evidence, calibration=fit,
                                                 test_calibration=test_probs, precision="bf16",
                                                 slurm_job_id=job_id))
    publish(staged, paths)


def rebuild_hybrid(args, paths, focal, cal):
    raw = pd.read_parquet(paths["scores"])
    if set(raw["split"]) != {"val", "test"}:
        raise ValueError("Raw probe scores must contain only val and test")
    val_scores, val_labels = validated_scores(args, raw.loc[raw["split"].eq("val")], cal, role="calibration")
    fit = probability_fit(cal, val_scores, val_labels)
    scores, labels = validated_scores(args, raw.loc[raw["split"].eq("test")], focal, role="test")
    generated, test_probs = hybrid_slates(args, focal, scores, labels, fit, native_catalog(args))
    return fit, test_probs, generated


def verify_hybrid(args, paths, report):
    focal, cal = test_focal(args), calibration_focal(args)
    fit, test_probs, generated = rebuild_hybrid(args, paths, focal, cal)
    base, base_levels = baseline_slates(args, focal, use_tifu_cg=report["tifu_cg_included"])
    stored = pd.read_parquet(paths["slates"])
    check_orders_and_slates(stored, pd.concat([generated, base], ignore_index=True), focal)
    test_hist, _ = histories(args, test=focal)
    table, evidence = hybrid_analysis(args, stored, focal, test_hist, native_catalog(args), base_levels)
    compare_table(paths["table"], table)
    if any(report.get(key) != value for key, value in
           dict(evidence, calibration=fit, test_calibration=test_probs, precision="bf16").items()):
        raise ValueError("Hybrid receipt differs from the stored-slate and score evidence")


def cj_args(args):
    view = copy.copy(args)
    view.arms = step7()["DECODER_ARMS"]
    view.fresh_covrl_reference = False
    return view


def cj_analysis(args, stored, focal, test_hist, items, job_id):
    dec = step7()
    shared = dec["common"]
    guide.require_metadata(stored, dataset=args.dataset, pool_id=POOL, seed=SEED,
                           run_tag=args.run_tag, step7_job_id=job_id)
    levels = dec["decoder_levels"](args)
    checks = check_slates(stored, focal, levels)
    for arm in args.arms:
        rows = stored.loc[stored["method"].eq(arm)]
        shared.audit_summary(rows)
        path = args.covrl_checkpoint if arm == dec["ARM_E"] else args.sft_checkpoint
        guide.require_metadata(rows, checkpoint=str(path.resolve()))
    endpoints = dec["endpoint_report"](stored, args, focal)
    slot1 = dec["slot1_report"](stored, focal, args)
    if slot1["slot1_max_abs_score_diff"] != 0.0:
        raise ValueError("CJ slot 1 requires exact C/D score-vector equality, not just Step 7 tolerance")
    metric_inputs = shared.metric_input(args, items)
    table, contrasts = dec["decoder_statistics"](stored, focal, test_hist, metric_inputs, args)
    slots = dec["slot_diagnostics"](stored, focal, test_hist, metric_inputs[0])
    dec["validate_decoder_tables"](table, slots, args, len(focal))
    arm_c, arm_d = dec["ARM_C"], dec["ARM_D"]
    return table, slots, dict(
        **slot1, n_orders=len(focal), diagnostics=checks, endpoint_reproduction=endpoints,
        n_bootstrap=guide.N_BOOT, bootstrap_seed=guide.BOOT_SEED, paired_contrasts=contrasts,
        c_to_d=contrasts[f"{arm_d} - {arm_c}"], taxonomy="items.parquet:category_id",
        covrl_checkpoint=str(args.covrl_checkpoint.resolve()), arms=list(args.arms),
        greedy_infer_batch_size=args.infer_batch_size, precision="bf16",
        latency_scope="Synchronized decoder ms/order (greedy amortized by batch); excludes BCT and offline setup.",
    )


def cj_controls(args, focal):
    dec = step7()
    base = dec["common"].read_base(args, focal, dec["DECODER_BASES"])
    covrl = dec["covrl_reference"](args, focal, args.covrl_checkpoint.resolve())
    return [covrl, base]


def run_cj(args, paths, staged, job_id, torch):
    import gc

    args = cj_args(args)
    dec = step7()
    shared = dec["common"]
    # Historical CJ SFT inference used the frozen checkpoint's batch size 16.
    sft_path, config = shared.checkpoint_config(args, dec["PARENT"])
    covrl_path, _ = shared.checkpoint_config(args, dec["COVRL"])
    if (config["batch_size"] != args.infer_batch_size or
            shared.read_json(ROOT / args.model_dir / "generation_config.json")["repetition_penalty"] != 1.1):
        raise ValueError("Historical Step 7 Arm A batch size or rep=1.1 configuration changed")
    # Use Step 7's exact cohort ordering and batch boundaries for greedy A/B/E.
    focal, _ = dec["decoder_focal"](copy_args(args, max_orders=0))
    if not focal["candidate_pool"].str.len().eq(N).all():
        raise ValueError("CJ Step 7 requires the full N=200 pool for every order")
    items, names, sids = shared.catalog(args, need_sids=True, need_names=True)
    test_hist = shared.histories_for(args, focal)
    inputs = shared.model_inputs(args, focal, test_hist, items)
    controls = cj_controls(args, focal)
    reference = dec["stored_reference"](dec["reference_paths"](args)[0], args, focal,
                                        dec["PARENT"], sft_path)
    generated = []
    audit = dec["Slot1Audit"]()

    def generate(arm, checkpoint, decoder, *, exact=False):
        print(f"CJ {arm}: starting {len(focal):,} orders", flush=True)
        timing_args = copy_args(args, infer_batch_size=1 if exact else args.infer_batch_size)
        return shared.generate_rows(timing_args, arm, str(checkpoint), focal, inputs, decoder,
                                    synchronize=torch.cuda.synchronize)

    a, b, c, d, e = args.arms
    sft = shared.load_recommender(dec["PARENT"], args, items, names, sids)
    arm_a = generate(a, sft_path, dec["greedy_decoder"](sft, 1.1))
    # Fail before the costly Arm C if the historical endpoint doesn't reproduce.
    check_orders_and_slates(arm_a, reference.assign(method=a, checkpoint=str(sft_path)), focal)
    print(f"CJ Arm A: {len(focal):,}/{len(focal):,} historical ordered slates match", flush=True)
    generated += [arm_a, generate(b, sft_path, dec["greedy_decoder"](sft, 1.0))]
    for arm, prefix, callback in ((c, True, audit.record_c), (d, False, audit.compare_d)):
        rows = generate(arm, sft_path, dec["exact_decoder"](sft, keep_prefix=prefix, chunk_size=EXACT_BATCH,
                                                           on_slot1=callback), exact=True)
        if arm == d:
            if audit.c or len(audit.diffs) != len(focal) or any(audit.diffs.values()):
                raise ValueError("CJ requires complete and exactly identical Slot-1 C/D score vectors")
            rows = rows.assign(slot1_abs_score_diff=rows["order_id"].map(audit.diffs))
        generated.append(rows)
    del sft
    gc.collect()
    torch.cuda.empty_cache()
    covrl = shared.load_recommender(dec["COVRL"], args, items, names, sids)
    generated.append(generate(e, covrl_path, dec["greedy_decoder"](covrl, 1.0)))
    del covrl
    rows = pd.concat([*generated, *controls], ignore_index=True).assign(run_tag=args.run_tag, step7_job_id=job_id)
    guide.write_artifact(staged["slates"], rows)
    table, slots, evidence = cj_analysis(args, pd.read_parquet(staged["slates"]), focal, test_hist, items, job_id)
    guide.write_artifact(staged["table"], table)
    guide.write_artifact(staged["slots"], slots)
    guide.write_artifact(staged["summary"], dict(identity(args), **evidence, slurm_job_id=job_id,
                                                 gpu_model=torch.cuda.get_device_name()))
    publish(staged, paths)


def copy_args(args, **fields):
    view = copy.copy(args)
    vars(view).update(fields)
    return view


def verify_cj(args, paths, report):
    args = cj_args(args)
    focal = test_focal(args)
    stored = pd.read_parquet(paths["slates"])
    controls = pd.concat(cj_controls(args, focal), ignore_index=True)
    check_orders_and_slates(stored.loc[stored["method"].isin(controls["method"])], controls, focal)
    shared = step7()["common"]
    test_hist = shared.histories_for(args, focal)
    items = pd.read_parquet(guide.proc_path(ROOT, args.dataset) / "items.parquet")
    table, slots, evidence = cj_analysis(args, stored, focal, test_hist, items, report["slurm_job_id"])
    compare_table(paths["table"], table)
    compare_table(paths["slots"], slots)
    if any(report.get(key) != value for key, value in evidence.items()):
        raise ValueError("CJ decoder receipt differs from stored slate evidence")


def timing_settings(args, gpu_name):
    return dict(n_bench_orders=args.n_bench_orders, warmup_orders=args.warmup_orders,
                gpu_model=gpu_name, precision=args.precision, tf32=False, batch_size=1)


def timing_evidence(args, measured, measurements, settings):
    frames, stats = [], []
    if list(measurements) != list(BENCH_METHODS):
        raise ValueError("Missing or unexpected timing methods")
    for method, entry in measurements.items():
        rows = pd.DataFrame(entry["orders"])
        aligned = align(rows, measured)
        times = aligned["latency_ms"].to_numpy(dtype=float)
        peak = entry["peak_vram_bytes"]
        if not np.isfinite(times).all() or (times <= 0).any() or not isinstance(peak, int) or peak <= 0:
            raise ValueError(f"{method}: incomplete CUDA timing telemetry")
        p50, p95 = np.percentile(times, [50, 95])
        stats.append(dict(method=method, p50_ms=float(p50), p95_ms=float(p95), mean_ms=float(times.mean()),
                          gpu_sec_per_1k_orders=float(times.mean()), peak_vram_mb=peak / 2**20, **settings))
        frames.append(aligned.assign(dataset=args.dataset, seed=SEED, pool_id=POOL, k=K, method=method,
                                     level="L3xL5" if method == BENCH_METHODS[1] else "L5",
                                     checkpoint=str(args.sft_checkpoint.resolve()), forward_passes=pd.NA))
    levels = {m: "L3xL5" if m == BENCH_METHODS[1] else "L5" for m in BENCH_METHODS}
    return pd.DataFrame(stats), check_slates(pd.concat(frames, ignore_index=True), measured, levels)


def keys_records(frame):
    return json.loads(frame[KEYS].to_json(orient="records"))


def run_timing(args, paths, staged, job_id, torch):
    gpu = torch.cuda.get_device_properties(0)
    if "A800" not in gpu.name.upper():
        raise ValueError(f"Fig. 10 parity requires an A800 allocation; got {gpu.name}")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sample, n_full = fig10()["bench_cohort"](args)
    if n_full != SIZES[args.dataset]:
        raise ValueError("Incorrect Fig. 10 full cohort size")
    # Revalidate the frozen pools from disk; preserve Fig. 10's sampled order.
    sample = with_pools(args, sample.drop(columns=["pool_id", "candidate_pool"]))
    cal = calibration_focal(args)
    test_hist, cal_hist = histories(args, test=sample, cal=cal)
    rec, _ = gpu_recommender(args, step7()["PARENT"], fp32=args.precision == "fp32")
    dtypes = sorted({str(p.dtype) for p in rec.model.parameters() if p.is_floating_point()})
    score = exact_scorer(rec)
    cal_scores = score_rows(args, cal, cal_hist, score, role="calibration")
    fit = probability_fit(cal, *validated_scores(args, cal_scores, cal, role="calibration"))
    cats = native_catalog(args)

    def runners():
        score_top = exact_scorer(rec)
        yield lambda h, o, p, _: topk(p, score_top(h, o, p))
        score_cg = exact_scorer(rec)

        def hybrid(h, o, p, _):
            logp = score_cg(h, o, p)
            _, probs = hit_probs(logp, len(o), fit)
            return select_cg(p, probs, cats, logp)

        yield hybrid
        prefix = step7()["exact_decoder"](rec, keep_prefix=True, chunk_size=EXACT_BATCH)
        yield lambda h, o, p, oid: prefix([h], [o], [p], [None], [oid])[0][0]

    sync = torch.cuda.synchronize
    sample_keys = keys_records(sample)
    measured = sample.iloc[args.warmup_orders:]
    measurements = {}
    with torch.inference_mode():
        for method, run in zip(BENCH_METHODS, runners(), strict=True):
            torch.cuda.empty_cache()
            orders = []
            for i, row in enumerate(sample.itertuples(index=False)):
                sync()
                if i == args.warmup_orders:
                    torch.cuda.reset_peak_memory_stats()
                start = perf_counter_ns()
                slate = run(test_hist[row.user_id], list(map(int, row.observed_items)),
                            list(map(int, row.candidate_pool)), row.order_id)
                sync()
                ms = (perf_counter_ns() - start) / 1e6
                if i >= args.warmup_orders:
                    orders.append(dict(sample_keys[i], latency_ms=ms, slate=slate))
            measurements[method] = dict(orders=orders, peak_vram_bytes=torch.cuda.max_memory_allocated())
            print(f"Timing {method}: {len(orders):,} measured orders", flush=True)
    settings = timing_settings(args, gpu.name)
    table, checks = timing_evidence(args, measured, measurements, settings)
    guide.write_artifact(staged["table"], table)
    guide.write_artifact(staged["summary"], dict(
        identity(args), **settings, slurm_job_id=job_id, n_full_orders=n_full, diagnostics=checks,
        torch_version=str(torch.__version__), cuda_version=torch.version.cuda, parameter_dtypes=dtypes,
        gpu_total_memory_bytes=gpu.total_memory, calibration=fit, sample_keys=sample_keys,
        measurements=measurements, benchmark_table=table.to_dict(orient="records"),
        scope="Fig. 10 batch-1 sampled orders; frozen history/pool to returned slate; "
              "includes prompt/tokenization, online decoding/calibration/reranking and synchronization; "
              "excludes model loading and offline calibration fit. GPU-sec/1k is allocated wall time.",
        peak_vram_definition="Peak CUDA bytes allocated during measured orders, including resident model, "
                             "reported in MiB in peak_vram_mb.",
    ))
    publish(staged, paths)


def verify_timing(args, paths, report):
    settings = timing_settings(args, report["gpu_model"])
    if "A800" not in settings["gpu_model"].upper() or any(report.get(k) != v for k, v in settings.items()):
        raise ValueError("Timing hardware or protocol mismatch")
    dtypes = set(report["parameter_dtypes"])
    if ((args.precision == "fp32" and dtypes != {"torch.float32"})
            or (args.precision == "bf16" and "torch.bfloat16" not in dtypes)):
        raise ValueError("Timing parameter precision differs from label")
    full = masks(args, "test")
    sample_keys = pd.DataFrame(report["sample_keys"])
    guide.index_of(sample_keys)
    sample = sample_keys.merge(full, on=KEYS, validate="one_to_one")
    if (len(full) != SIZES[args.dataset] or report["n_full_orders"] != len(full)
            or len(sample) != len(sample_keys) or len(sample) != args.n_bench_orders + args.warmup_orders):
        raise ValueError("Invalid stored timing sample")
    measured = with_pools(args, sample.iloc[args.warmup_orders:])
    fit = report["calibration"]
    if (fit["fit_split"] != "val" or fit["fit_role"] != "calibration"
            or fit["n_fit_orders"] != len(calibration_focal(args)) or not 0 < fit["tau"] <= TAU_LIMITS[1] + 1e-8):
        raise ValueError("Invalid timing calibration provenance")
    table, checks = timing_evidence(args, measured, report["measurements"], settings)
    compare_table(paths["table"], table)
    if report["diagnostics"] != checks or report["benchmark_table"] != table.to_dict(orient="records"):
        raise ValueError("Timing receipt disagrees with per-order evidence")


def main(argv=None):
    args = parse_args(argv)
    paths = output_paths(args)
    with threadpool_limits(limits=int(os.getenv("SLURM_CPUS_PER_TASK", "2"))):
        if args.verify_only:
            report = load_receipt(args, paths)
            if not report.get("slurm_job_id"):
                raise ValueError("Missing Slurm run provenance")
            dispatch = dict(l3xl5_hybrid=verify_hybrid, cj_decoder_decomp=verify_cj, timing_bench=verify_timing)
            dispatch[args.mode](args, paths, report)
            print(f"PASS: verified {paths['summary']}", flush=True)
            return

        job_id = os.getenv("SLURM_JOB_ID")
        if not job_id:
            raise SystemExit("GPU probes require a Slurm compute allocation; use --verify-only for disk checks")
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Expected exactly one allocated CUDA GPU")
        torch.set_num_threads(int(os.getenv("SLURM_CPUS_PER_TASK", "2")))
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("Expected a device with native BF16 support for the frozen Qwen backbone")
        shared = step7()["common"]
        with shared.exclusive(args, args.mode, *paths.values()), TemporaryDirectory(dir=ROOT / "outputs") as tmp:
            staged = stage_paths(args, tmp)
            if args.mode == "l3xl5_hybrid":
                run_hybrid(args, paths, staged, job_id)
            elif args.mode == "cj_decoder_decomp":
                run_cj(args, paths, staged, job_id, torch)
            else:
                run_timing(args, paths, staged, job_id, torch)
        print(f"PASS: {paths['summary']}", flush=True)


if __name__ == "__main__":
    main()
