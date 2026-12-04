"""Stage B1: paired pool-size and nested observed-basket experiments on Slurm."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import copy
from dataclasses import asdict, dataclass, replace
from functools import cache
import json
import os
from pathlib import Path
import re
import runpy
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import FunctionType, SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slate_basket.analysis.guidebook_h1h2 import adjust_rows, interval, user_bootstrap
from slate_basket.calibration.isotonic import HitProbabilityCalibrator, raw_hit_probabilities
from slate_basket.data.masking import build_nested_observed_masks
from slate_basket.data.splits import verify_no_leakage
from slate_basket.data.statistics import build_user_item_history, load_training_statistics
from slate_basket.evaluation.diagnostics import SLATE_KEY_COLUMNS, run_pre_analysis_checks
from slate_basket.evaluation.metrics import (
    catcov_at_k, covered_categories_at_k, ndcg_at_k, recall_at_k,
)
from slate_basket.evaluation.slate_store import load_slates, save_slates
from slate_basket.models.l0_frequency.tifu_knn import TIFUKNNRecommender
from slate_basket.models.l1_independent.bct import BCTRecommender
from slate_basket.models.l3_rerank.coverage_greedy import coverage_greedy_select
from slate_basket.models.l4_generative.ar_gen import ARGenRecommender
from slate_basket.models.l4_generative.tiger_set import TIGERSetRecommender
from slate_basket.models.l5_llm.llm_rerank import _encode
from slate_basket.models.l5_llm.llm_sid_gen import LLMSIDGenConfig, LLMSIDGenRecommender
from slate_basket.models.l5_llm.semantic_ids import load_semantic_ids
from slate_basket.retrieval.ceilings import compute_pool_ceilings
from slate_basket.retrieval.pool_builder import build_candidate_pool_for_order

SEED, MASK_SEED, K, BOOTSTRAPS = 13, 42, 10, 2000
SIZES = (100, 200, 500)
COUNTS = (1, 2, 3)
ORDER_KEYS = ["user_id", "order_id"]
KEYS = list(SLATE_KEY_COLUMNS)
MAIN = "half_basket_main"
PREFIX, TIFU, TIFU_CG = "Pool-prefix@10", "TIFU-KNN", "TIFU-CG"
BCT, CG = "BCT", "Coverage-Greedy"
STATIC, AR, TIGER = "AR-Static", "AR-Gen", "TIGER-Set"
SID, EXACT, EXACT_CG = "LLM-SID-Gen (rep=1.0)", "LLM-Exact4Tok", "LLM-Exact4Tok + CG"
F_TIGER, F_SID = f"{TIGER} [fixed]", f"{SID} [fixed]"
V_TIGER, V_SID = f"{TIGER} [variable]", f"{SID} [variable]"
POOL_METHODS = (PREFIX, TIFU, TIFU_CG, BCT, CG, STATIC, AR, TIGER, SID, EXACT, EXACT_CG)
OBS_METHODS = (TIFU, TIFU_CG, BCT, CG, AR, TIGER, SID, EXACT)
RETRAIN_METHODS = (TIGER, SID, F_TIGER, F_SID, V_TIGER, V_SID)
ARM_METHODS = {"frozen_zero_shot": (TIGER, SID), "fixed_mask": (F_TIGER, F_SID),
               "variable_mask": (V_TIGER, V_SID)}
SID_METHODS = (SID, F_SID, V_SID)
SID_ADAPTER_FILES = ("slate_config.json", "adapter_config.json", "adapter_model.safetensors")
LEVELS = dict(zip(POOL_METHODS, ("Control", "L0", "L3", "L1", "L3", "L4", "L4",
                                "L4", "L5", "L5", "L3xL5"), strict=True))
LEVELS.update({F_TIGER: "L4", V_TIGER: "L4", F_SID: "L5", V_SID: "L5"})
METRICS = ("Recall@10", "NDCG@10", "CatCov@10", "CoveredCategories@10",
           "Explore-Recall@10", "latency_ms")


@cache
def prior_script(name):
    return runpy.run_path(str(ROOT / "scripts" / name))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--dataset", default="instacart")
    p.add_argument("--pool-tag", choices=("main_N200", "nobct_N200"), default="main_N200",
                   help="Retrieval family; nobct_N200 also drops BCT scoring arms and uses pool-order SID fallback")
    p.add_argument("--seed", type=int, choices=(SEED,), default=SEED)
    p.add_argument("--study", choices=("all", "pool", "observed"))
    p.add_argument("--pool-family", choices=("both", "fresh", "prefix"), default="both")
    p.add_argument("--obs-target", choices=("both", "natural", "common"), default="both")
    p.add_argument("--obs-mode", choices=("frozen", "retrain_variable"), default="frozen")
    p.add_argument("--max-orders", type=int, default=2000)
    p.add_argument("--calibration-orders", type=int, default=1000)
    p.add_argument("--tiger-train-samples", type=int, default=0, help="Per-epoch limit; 0 uses all eligible train baskets")
    p.add_argument("--tiger-epochs", type=int, default=12)
    p.add_argument("--sid-train-samples", type=int, default=80000, help="Basket SFT limit; 0 uses all eligible train baskets")
    p.add_argument("--sid-epochs", type=int, default=3)
    p.add_argument("--sid-align-epochs", type=int, default=2)
    p.add_argument("--variable-mask-range", choices=("1..3", "1..B-1"), default="1..3")
    p.add_argument("--batch-size", type=int, default=128, help="BCT/TIFU/AR/TIGER batch size")
    p.add_argument("--sid-batch-size", type=int, default=8)
    p.add_argument("--exact-chunk-size", type=int, choices=range(1, 33), default=32, metavar="1..32")
    p.add_argument("--cohort-file", type=Path, help="Explicit paired test order-key Parquet")
    p.add_argument("--sid-checkpoint", type=Path, help="Frozen seed-13 SID adapter directory")
    p.add_argument("--category-names", type=Path, help="Processed category_id/category_name Parquet")
    p.add_argument("--model-dir", type=Path, default=Path("data/models/Qwen2.5-1.5B-Instruct"))
    p.add_argument("--run-tag", default="main")
    args = p.parse_args(argv)
    args.study = args.study or ("observed" if args.obs_mode == "retrain_variable" else "all")
    if args.obs_mode == "retrain_variable" and args.study != "observed":
        p.error("retrain_variable applies only to the observed study; use frozen for the pool sweep")
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", s) for s in (args.dataset, args.run_tag)):
        p.error("dataset and run-tag must be simple path components")
    if (min(args.max_orders, args.calibration_orders, args.tiger_epochs, args.sid_epochs,
            args.sid_align_epochs, args.batch_size, args.sid_batch_size) < 1
            or min(args.tiger_train_samples, args.sid_train_samples) < 0):
        p.error("order, epoch and batch limits must be positive; training sample limits must be nonnegative")
    return args


def unique_keys(frame, keys):
    if frame.empty or frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError(f"Expected nonempty, unique, non-null keys: {keys}")
    return frame


def require_file(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing required Stage B1 input: {path}")
    return path


def sorted_orders(frame):
    return frame.sort_values(ORDER_KEYS, kind="stable").reset_index(drop=True)


def lock_test_cohort(test_orders, half_masks, manifest_path, limit, *, expected_size=None):
    half = unique_keys(half_masks, ORDER_KEYS)
    if manifest_path is None:
        keys = half[ORDER_KEYS]
    else:
        import pyarrow.parquet as pq

        schema = pq.read_schema(require_file(manifest_path))
        keys = pd.read_parquet(manifest_path, columns=ORDER_KEYS + [
            c for c in ("split", "mask_id") if c in schema.names
        ], filters=[("split", "==", "test")] if "split" in schema.names else None)
        if "split" in keys:
            keys = keys.loc[keys["split"].eq("test")]
        if "mask_id" in keys and not keys["mask_id"].eq(MAIN).all():
            raise ValueError(f"{manifest_path}: expected only test {MAIN} rows after split filtering")
        keys = unique_keys(keys[ORDER_KEYS], ORDER_KEYS)
        if expected_size is not None and len(keys) != expected_size:
            raise ValueError(f"{manifest_path}: expected {expected_size} test keys, got {len(keys)}")
    locked = sorted_orders(keys).head(limit)
    full_keys = pd.MultiIndex.from_frame(keys)
    if (not full_keys.isin(pd.MultiIndex.from_frame(half[ORDER_KEYS])).all()
            or not full_keys.isin(pd.MultiIndex.from_frame(test_orders[ORDER_KEYS])).all()):
        raise ValueError("Manifest contains keys missing from processed test orders or half-basket masks")
    return (locked.merge(half, on=ORDER_KEYS, validate="one_to_one"),
            locked.merge(test_orders, on=ORDER_KEYS, validate="one_to_one"))


def take_calibration(frame, limit):
    unique_keys(frame, ORDER_KEYS)
    if not frame["split"].eq("val").all() or not frame["val_role"].eq("calibration").all():
        raise ValueError("Calibration must use exclusively val / calibration orders")
    frame = sorted_orders(frame)
    if len(frame) > limit:
        frame = sorted_orders(frame.sample(n=limit, random_state=SEED))
    return frame


def check_half_masks(masks, orders):
    aligned = unique_keys(masks, KEYS).merge(
        orders[["split", *ORDER_KEYS, "items"]], on=["split", *ORDER_KEYS], how="inner", validate="one_to_one",
    )
    if len(aligned) != len(masks):
        raise ValueError("Half-basket mask missing its order in the matching split")
    for row in aligned.itertuples(index=False):
        obs, target, basket = map(set, (row.observed_items, row.target_items, row.items))
        if (not obs or not target or not obs.isdisjoint(target) or obs | target != basket
                or len(obs) != len(row.observed_items) or len(target) != len(row.target_items)
                or len(obs) != row.n_observed or len(target) != row.n_target):
            raise ValueError(f"Invalid half-basket mask for order {row.order_id} in {row.split}")


@dataclass(frozen=True)
class Panel:
    name: str
    family: str
    n: int
    test: pd.DataFrame
    cal: pd.DataFrame | None
    methods: tuple[str, ...]
    observed_count: int | None = None


def validate_pool(pool, excluded, n):
    if len(pool) != n or len(set(pool)) != n or not set(pool).isdisjoint(excluded):
        raise ValueError(f"Expected exactly {n} distinct candidates excluding all protected observed items")


def prefix_pool(pool, n):
    validate_pool(pool, (), 500)
    if n not in (100, 200):
        raise ValueError("Frozen prefix size must be 100 or 200")
    return list(pool[:n])


class Retriever:
    def __init__(self, bct, stats, histories, batch_size):
        self.bct, self.stats, self.histories, self.batch_size = bct, stats, histories, batch_size
        self.pop = np.argsort(-stats.item_order_counts, kind="stable").astype(np.int32)

    def build(self, frame, n, *, exclude=None):
        observed = frame["observed_items"].tolist()
        exclude = observed if exclude is None else list(exclude)
        if len(exclude) != len(observed) or not all(set(o) <= set(e) for o, e in zip(observed, exclude)):
            raise ValueError("Pool exclusion mask must include the retrieval context")
        hists = [self.histories[s][u] for s, u in frame[["split", "user_id"]].itertuples(index=False, name=None)]
        top_n = min(n + 50, self.stats.n_items - max(map(len, observed)))
        if top_n < n:
            raise ValueError(f"Catalog too small for exact N={n} observed-excluded pools")
        top, scores = [None] * len(frame), [None] * len(frame)
        if self.bct is not None:
            top, scores = self.bct.topk_catalog_batch(hists, observed, top_n=top_n, batch_size=self.batch_size)
            if (top.shape != (len(frame), top_n) or scores.shape != top.shape
                    or not np.isfinite(scores).all() or np.any(top < 0) or np.any(top >= self.stats.n_items)):
                raise ValueError("Invalid seed-13 BCT retrieval scores")
        result = []
        for h, o, e, items, logits in zip(hists, observed, exclude, top, scores, strict=True):
            if items is not None:
                validate_pool(items, o, top_n)
            blocked = set(e)
            # Use O1 as the only retrieval signal for the common probe; O2/O3
            # are used solely as exclusions. Overfetch before the projection.
            pool = build_candidate_pool_for_order(
                h, o, self.stats, self.pop, pool_size=n + len(blocked.difference(o)),
                bct_top_items=items, bct_top_scores=logits,
            )
            pool = [item for item in pool if item not in blocked][:n]
            validate_pool(pool, e, n)
            result.append(pool)
        return frame.assign(excluded_items=list(map(list, exclude)), candidate_pool=result)


def common_probe(masks, retriever, n):
    anchor = sorted_orders(masks.loc[masks["n_observed"].eq(min(COUNTS))])
    final = sorted_orders(masks.loc[masks["n_observed"].eq(max(COUNTS))])
    if not anchor[ORDER_KEYS].equals(final[ORDER_KEYS]):
        raise ValueError("Unpaired common-target probe keys")
    shared = retriever.build(anchor, n, exclude=final["observed_items"])
    shared = shared[ORDER_KEYS + ["excluded_items", "candidate_pool"]]
    out = masks.merge(shared, on=ORDER_KEYS, validate="many_to_one")
    if len(out) != len(masks):
        raise ValueError("Common pool is missing observed-mask keys")
    for row in out.itertuples(index=False):
        validate_pool(row.candidate_pool, row.excluded_items, n)
        if not set(row.observed_items) <= set(row.excluded_items):
            raise ValueError("Common probe exclusion must cover each observed prefix")
    return out.assign(target_items=out["common_target_items"], n_target=out["common_target_items"].map(len))


def pool_panels(args, test, cal, retriever):
    fresh500 = None
    methods = tuple(m for m in POOL_METHODS if args.pool_tag != "nobct_N200" or m not in (BCT, CG))
    if args.pool_family != "prefix":
        for n in SIZES:
            paired = (retriever.build(test, n), retriever.build(cal, n))
            if n == 500:
                fresh500 = paired
            yield Panel(f"fresh_{n}", "fresh", n, *paired, methods)
    if args.pool_family != "fresh":
        if fresh500 is None:
            fresh500 = (retriever.build(test, 500), retriever.build(cal, 500))
        for n in SIZES[:-1]:
            pair = [f.assign(candidate_pool=f["candidate_pool"].map(lambda pool: prefix_pool(pool, n)))
                    for f in fresh500]
            yield Panel(f"prefix_{n}", "prefix", n, *pair, methods)
        if args.pool_family == "prefix":
            yield Panel("fresh_500", "fresh", 500, *fresh500, methods)


def observed_panels(args, test_orders, cal_orders, retriever):
    test = build_nested_observed_masks(test_orders, COUNTS, seed=MASK_SEED)
    if test.empty:
        raise ValueError("The locked cohort has no test baskets with at least four distinct items")
    methods = RETRAIN_METHODS if args.obs_mode == "retrain_variable" else OBS_METHODS
    if args.pool_tag == "nobct_N200":
        methods = tuple(m for m in methods if m not in (BCT, CG))
    cal = None
    if args.obs_mode == "frozen":
        eligible = cal_orders.loc[cal_orders["items"].map(len).gt(max(COUNTS))]
        eligible = take_calibration(eligible, args.calibration_orders)
        cal = build_nested_observed_masks(eligible, COUNTS, seed=MASK_SEED).merge(
            eligible[["user_id", "val_role"]], on="user_id", validate="many_to_one",
        )
    if args.obs_target != "common":
        for c in COUNTS:
            test_rows = retriever.build(sorted_orders(test.loc[test["n_observed"].eq(c)]), 200)
            cal_rows = (None if cal is None else
                        retriever.build(sorted_orders(cal.loc[cal["n_observed"].eq(c)]), 200))
            yield Panel(f"natural_O{c}", "natural", 200, test_rows, cal_rows, methods, c)
    if args.obs_target != "natural":
        test_common = common_probe(test, retriever, 200)
        cal_anchor = None
        if cal is not None:
            # Freeze the calibration map at O1 as well, so CG's only changing
            # input is the underlying scorer's response to the observed prefix.
            cal_common = common_probe(cal, retriever, 200)
            cal_anchor = sorted_orders(cal_common.loc[cal_common["n_observed"].eq(min(COUNTS))])
        for c in COUNTS:
            yield Panel(f"common_O{c}", "common", 200,
                        sorted_orders(test_common.loc[test_common["n_observed"].eq(c)]),
                        cal_anchor, methods, c)


def checked_scores(scores, pools):
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(pools), len(pools[0])) or not np.isfinite(scores).all():
        raise ValueError("Model returned missing, misaligned or non-finite pool scores")
    return scores


def exact_scorer(rec, chunk_size):
    step7 = prior_script("12_run_l5_ablations.py")
    (space,) = _encode(rec.tokenizer, " ")
    forbidden = {space, rec.tokenizer.eos_token_id, rec.tokenizer.pad_token_id}
    tokens = {}

    def score(history, observed, pool):
        for item in pool:
            if item not in tokens:
                sid = rec.sids[item]
                ids = tuple(_encode(rec.tokenizer, sid))
                if not step7["SID"].fullmatch(sid) or len(ids) != 4 or forbidden.intersection(ids):
                    raise ValueError(f"Expected four atomic non-delimiter SID tokens for item {item}")
                tokens[item] = ids
        ids = [tokens[item] for item in pool]
        if len(set(ids)) != len(pool):
            raise ValueError("Candidate SID tokens are not unique")
        # Raw teacher-forced likelihood, with no repetition penalty or generated prefix.
        return step7["cached_sid_logprobs"](
            rec.model, step7["basket_prompt"](rec, history, observed), ids, chunk_size=chunk_size,
        )

    return score


class Models:
    def __init__(self, args, histories, bct, stats, cats, *, ar=None, tifu=None, tiger=None,
                 sid=None, fixed_tiger=None, fixed_sid=None, variable_tiger=None, variable_sid=None,
                 checkpoint_ids=None, retrain_loaders=None):
        self.args, self.histories, self.stats, self.cats = args, histories, stats, cats
        self.bct, self.ar, self.tifu = bct, ar, tifu
        self.tiger = {TIGER: tiger, F_TIGER: fixed_tiger, V_TIGER: variable_tiger}
        self.sid = {SID: sid, F_SID: fixed_sid, V_SID: variable_sid}
        self.retrain_loaders = retrain_loaders or {}
        self.checkpoint_ids = checkpoint_ids or {}
        self.exact = exact_scorer(sid, args.exact_chunk_size) if args.obs_mode == "frozen" else None

    def hist(self, rows, split):
        return [self.histories[split][u] for u in rows["user_id"]]

    def score(self, method, rows, split, hist, observed, pools):
        bs = self.args.batch_size
        if method == BCT:
            return self.bct.score_batch_candidates(hist, observed, pools, batch_size=bs)
        if method == TIFU:
            return self.tifu[split].score_pools_batch(
                rows["user_id"].astype(str).tolist(), observed, pools, batch_size=bs,
            )[0]
        if method == EXACT:
            return [self.exact(h, o, p) for h, o, p in zip(hist, observed, pools, strict=True)]
        if method == STATIC:
            return self.ar.score_static_batch(hist, observed, pools, batch_size=bs)
        raise ValueError(f"No scorer for {method}")

    @contextmanager
    def resident(self, method):
        # Load outside synchronized inference timing; retain only the active arm's model.
        loader = self.retrain_loaders.get(method)
        if loader is None:
            yield
            return
        registry = self.sid if method in SID_METHODS else self.tiger
        registry[method] = loader()
        try:
            yield
        finally:
            registry[method] = None

    def generate(self, method, hist, obs, pools, bct_scores):
        bs = self.args.batch_size
        if method == AR:
            return self.ar.generate_slates_batch(hist, obs, pools, k=K, beam_width=1, batch_size=bs)[0], None
        if method in self.tiger:
            return self.tiger[method].generate_slates_batch(hist, obs, pools, k=K, batch_size=bs)[0], None
        if method in self.sid:
            if bct_scores is None:
                bct_scores = [np.zeros(len(pool)) for pool in pools]  # Stable ties preserve pool order.
            return self.sid[method].generate_slates_batch(hist, obs, pools, bct_scores, k=K)
        raise ValueError(f"No generator for {method}")


@dataclass
class ProbabilityMap:
    source: str
    fit: dict
    bct_calibrator: HitProbabilityCalibrator | None = None

    def predict(self, scores, count):
        if self.bct_calibrator is None:
            return prior_script("21_run_l3xl5_and_cj_cd_probe.py")["hit_probs"](scores, count, self.fit)[1]
        cal = self.bct_calibrator
        return cal.transform(raw_hit_probabilities(scores, cal.get_expected_m(count)))


def fit_mapping(cal, source, models):
    unique_keys(cal, ORDER_KEYS)
    if (not cal["user_id"].is_unique or not cal["split"].eq("val").all()
            or not cal["val_role"].eq("calibration").all()):
        raise ValueError("Probability fitting requires distinct val/calibration users only")
    obs, pools = cal["observed_items"].tolist(), cal["candidate_pool"].tolist()
    scores = checked_scores(models.score(source, cal, "val", models.hist(cal, "val"), obs, pools), pools)
    labels = np.stack([np.isin(p, t) for p, t in zip(pools, cal["target_items"], strict=True)])
    if not labels.any() or labels.all():
        raise ValueError(f"{source}: calibration needs positive and negative candidates")
    if source == BCT:
        fit = HitProbabilityCalibrator()
        counts = cal["n_observed"].to_numpy()
        fit.fit_expected_m(counts, cal["n_target"].to_numpy())
        raw = np.stack([raw_hit_probabilities(s, fit.get_expected_m(o)) for s, o in zip(scores, counts)])
        report = fit.fit_isotonic(raw.ravel(), labels.ravel())
        return ProbabilityMap(source, {
            **asdict(report), "fit_split": "val", "fit_role": "calibration", "n_fit_orders": len(cal),
            "tau": 1.0, "m_by_observed": fit.expected_m_by_obs_len, "global_m": fit.global_expected_m,
            "isotonic_x": fit.iso.X_thresholds_.tolist(), "isotonic_y": fit.iso.y_thresholds_.tolist(),
        }, fit)
    step21 = prior_script("21_run_l3xl5_and_cj_cd_probe.py")
    fit = step21["probability_fit"](cal, scores, labels)
    probs = [step21["hit_probs"](s, o, fit)[1] for s, o in zip(scores, cal["n_observed"])]
    fit["calibrated_brier"] = float(np.mean((np.stack(probs) - labels) ** 2))
    return ProbabilityMap(source, fit)


def calibrate(panel, models):
    methods = {CG: BCT, TIFU_CG: TIFU, EXACT_CG: EXACT}
    return {m: fit_mapping(panel.cal, score, models) for m, score in methods.items() if m in panel.methods}


def make_slates(args, panel, models, maps, sync):
    frame = panel.test
    hists = models.hist(frame, "test")
    obs, pools = frame["observed_items"].tolist(), frame["candidate_pool"].tolist()
    count = frame["n_observed"].tolist()
    methods = panel.methods
    scores, times, records = {}, {}, []

    def timed(fn, batch_size):
        values, times = [], []
        for lo in range(0, len(frame), batch_size):
            hi = min(lo + batch_size, len(frame))
            sync()
            start = perf_counter()
            value = fn(slice(lo, hi))
            sync()
            elapsed = (perf_counter() - start) * 1000 / (hi - lo)
            values.append(value)
            times.extend([elapsed] * (hi - lo))
        return values, np.asarray(times)

    for source, consumers in {
        BCT: (BCT, CG, *SID_METHODS), TIFU: (TIFU, TIFU_CG), EXACT: (EXACT, EXACT_CG), STATIC: (STATIC,),
    }.items():
        if set(consumers).intersection(methods) and not (source == BCT and args.pool_tag == "nobct_N200"):
            chunks, times[source] = timed(lambda sub: checked_scores(
                models.score(source, frame.iloc[sub], "test", hists[sub], obs[sub], pools[sub]), pools[sub],
            ), 1 if source == EXACT else args.batch_size)
            scores[source] = np.concatenate(chunks)
    pop = models.stats.item_order_counts

    def rank(pool, score, source):
        p = np.asarray(pool)
        if source == TIFU:
            return np.lexsort((p, -pop[p], -score))
        if source == EXACT_CG:
            return np.lexsort((p, -score))
        return np.argsort(-score, kind="stable")

    def ranked(source, sub):
        return [np.asarray(p)[rank(p, s, source)[:K]].tolist()
                for p, s in zip(pools[sub], scores[source][sub], strict=True)]

    def greedy(method, sub):
        mapping = maps[method]
        result = []
        for p, s, c in zip(pools[sub], scores[mapping.source][sub], count[sub], strict=True):
            idx = (slice(None) if method == CG else rank(p, s, TIFU if method == TIFU_CG else EXACT_CG))
            result.append(coverage_greedy_select(np.asarray(p)[idx], mapping.predict(s, c)[idx],
                                                 np.asarray([models.cats[i] for i in p])[idx], k=K))
        return result

    for method in methods:
        audit = None
        if method == PREFIX:
            chunks, elapsed = timed(lambda sub: [list(p[:K]) for p in pools[sub]], args.batch_size)
        elif method in maps:
            chunks, elapsed = timed(lambda sub: greedy(method, sub), args.batch_size)
            elapsed += times[maps[method].source]
        elif method in scores:
            chunks, elapsed = timed(lambda sub: ranked(method, sub), args.batch_size)
            elapsed += times[method]
        else:
            bct = scores.get(BCT)
            with models.resident(method):
                batches, elapsed = timed(lambda sub: models.generate(
                    method, hists[sub], obs[sub], pools[sub], None if bct is None else bct[sub],
                ), args.sid_batch_size if method in SID_METHODS else args.batch_size)
            chunks = [slates for slates, _ in batches]
            if method in SID_METHODS:
                elapsed += times.get(BCT, 0)
                audit = [row for _, batch_audit in batches for row in batch_audit]
        slates = [slate for batch in chunks for slate in batch]
        if len(slates) != len(frame) or (audit is not None and len(audit) != len(frame)):
            raise ValueError(f"{panel.name}/{method}: incomplete inference")
        for i, (key, slate) in enumerate(zip(frame[KEYS].itertuples(index=False, name=None), slates, strict=True)):
            row = dict(zip(KEYS, key), dataset=args.dataset, seed=SEED, condition=panel.name,
                       pool_id=panel.name, method=method, level=LEVELS[method], k=K,
                       checkpoint=models.checkpoint_ids[method], slate=list(map(int, slate)),
                       latency_ms=elapsed[i], forward_passes=None)
            if audit is not None:
                row["fallback_slots"] = audit[i]["fallback_slots"]
            records.append(row)
    return pd.DataFrame.from_records(records)


def validate_stored(stored, focal, panel, dataset):
    unique_keys(focal, KEYS)
    if (set(stored["method"]) != set(panel.methods)
            or not stored["slate"].map(len).eq(K).all()
            or not np.isfinite(stored["latency_ms"]).all() or stored["latency_ms"].lt(0).any()):
        raise ValueError(f"{panel.name}: invalid methods, exact slate lengths or latency")
    for col, value in dict(dataset=dataset, split="test", seed=SEED, k=K, condition=panel.name,
                           pool_id=panel.name).items():
        if not stored[col].eq(value).all():
            raise ValueError(f"{panel.name}: inconsistent stored {col}")
    for row in focal.itertuples(index=False):
        observed, target, excluded = map(set, (row.observed_items, row.target_items, row.excluded_items))
        if (not observed or len(observed) != row.n_observed or not target or len(target) != row.n_target
                or not observed <= excluded or excluded.intersection(target)):
            raise ValueError(f"{panel.name}: corrupt mask at order {row.order_id}")
        validate_pool(row.candidate_pool, excluded, panel.n)
    checks = run_pre_analysis_checks(stored, focal, focal, k_check=K, expected_keys=focal)
    if not all(c["passed"] for c in checks.values()):
        raise ValueError(f"{panel.name}: Appendix C.1 failed: {checks}")
    return checks


def score_stored(stored, focal, histories, cats):
    frame = stored.merge(focal[KEYS + ["target_items"]], on=KEYS, validate="many_to_one")
    results = []
    for row in frame.itertuples(index=False):
        targets = set(row.target_items)
        new = targets.difference(histories[row.user_id])
        results.append((recall_at_k(row.slate, targets, K), ndcg_at_k(row.slate, targets, K),
                        catcov_at_k(row.slate, targets, cats, K),
                        covered_categories_at_k(row.slate, targets, cats, K),
                        recall_at_k(row.slate, new, K) if new else np.nan, row.latency_ms))
    return pd.concat([frame[ORDER_KEYS + ["method"]], pd.DataFrame(results, columns=METRICS)], axis=1)


def contrasts(scored, *, n_resamples=BOOTSTRAPS):
    """Holm families are design × method × metric, across the planned N or |O| pairs."""
    pairs = []
    for family, names in (
        ("fresh_size", [f"fresh_{n}" for n in SIZES]),
        ("prefix_size", ["prefix_100", "prefix_200", "fresh_500"]),
        ("natural_observed", [f"natural_O{c}" for c in COUNTS]),
        ("common_observed", [f"common_O{c}" for c in COUNTS]),
    ):
        if all(n in scored for n in names):
            for i, j in ((0, 1), (1, 2), (0, 2)):
                pairs.extend((family, m, names[i], names[j], m, m)
                             for m in sorted(set(scored[names[i]]["method"])))
    for n in SIZES[:-1]:
        left, right = f"prefix_{n}", f"fresh_{n}"
        if left in scored and right in scored:
            methods = set(scored[left]["method"])
            if methods != set(scored[right]["method"]):
                raise ValueError(f"Unpaired methods in {left} and {right}")
            pairs.extend(("fresh_vs_prefix", m, left, right, m, m) for m in POOL_METHODS if m in methods)
    for name, frame in scored.items():
        if V_TIGER in set(frame["method"]):
            design = name.rsplit("_", 1)[0]
            for frozen, fixed, variable in zip(*ARM_METHODS.values(), strict=True):
                pairs.extend(((f"{design}_retrain", frozen, name, name, frozen, variable),
                              (f"{design}_retrain_vs_fixed", frozen, name, name, fixed, variable)))

    aligned = {(name, m): g.set_index(ORDER_KEYS, verify_integrity=True).sort_index()
               for name, df in scored.items() for m, g in df.groupby("method", sort=False)}
    rows, groups = [], {}
    for design, method, a, b, m_a, m_b in pairs:
        left, right = aligned[a, m_a], aligned[b, m_b]
        if not left.index.equals(right.index):
            raise ValueError(f"Unpaired test cohorts: {a}/{m_a}, {b}/{m_b}")
        for metric in METRICS:
            y, x = right[metric].to_numpy(), left[metric].to_numpy()
            usable = np.isfinite(y) & np.isfinite(x)
            rows.append(dict(family=f"{design}:{method}:{metric}", design=design, method=method,
                             metric=metric, condition_a=a, condition_b=b,
                             method_a=m_a, method_b=m_b, n_users=0, n_orders=int(usable.sum()),
                             estimate=None, ci_low=None, ci_high=None, p_value=None))
            if usable.any():
                users = tuple(left.index.get_level_values("user_id")[usable])
                groups.setdefault(users, []).append((rows[-1], (y - x)[usable]))
    for users, entries in groups.items():
        point, draws, n = user_bootstrap(np.column_stack([x for _, x in entries]), users,
                                        n_resamples=n_resamples)
        for i, (row, _) in enumerate(entries):
            row.update(interval(point[i], draws[:, i], test=True), n_users=n)
    family_sizes = Counter(row["family"] for row in rows)
    if any(size > 3 for size in family_sizes.values()):
        raise ValueError("Stage B1 Holm families allow at most three planned contrasts")
    for row in rows:
        row["family_size"] = family_sizes[row["family"]]
    adjust_rows(rows)
    return pd.DataFrame.from_records(rows)


def run_name(args):
    scope = []
    if args.study in ("pool", "all"):
        scope.append(args.pool_family)
    if args.study in ("observed", "all"):
        scope.extend((args.obs_target, args.obs_mode))
    if args.pool_tag != "main_N200":
        scope.append(args.pool_tag)
    return "_".join((f"seed{SEED}", args.study, *scope, args.run_tag))


def category_names(args, items):
    processed = ROOT / "data/processed" / args.dataset / "category_names.parquet"
    if args.category_names is not None or processed.is_file():
        names = pd.read_parquet(require_file(args.category_names or processed), columns=["category_id", "category_name"])
        col = "category_name"
    elif args.dataset in ("instacart", "complete_journey", "online_retail_ii"):
        return prior_script("09_run_l5_stage.py")["load_category_names"](
            args.dataset, items, ROOT / "data" / "raw",
        )
    else:
        col = next((c for c in ("category_name", "aisle_name", "aisle") if c in items), None)
        if col is None:
            raise ValueError("Provide category_name in items.parquet or use --category-names")
        names = items[["category_id", col]].drop_duplicates()
    if (names[col].isna().any() or not names["category_id"].is_unique
            or not set(items["category_id"]) <= set(names["category_id"])):
        raise ValueError("Processed catalog has incomplete or conflicting category labels")
    return dict(names.itertuples(index=False, name=None))


def tiger_examples(train):
    """Proposal A L4 order/eligibility, without building the unused SASRec sequences."""
    examples = []
    for _, group in train.sort_values(["user_id", "order_seq"]).groupby("user_id", sort=False):
        history = Counter()
        for row in group["items"]:
            basket = list(map(int, row))
            if len(basket) != len(set(basket)):
                raise ValueError("TIGER train baskets must contain distinct items")
            if len(basket) >= 2 and history:
                examples.append((dict(history), basket))
            history.update(basket)
    if not examples:
        raise ValueError("No eligible TIGER training baskets with prior train history")
    return examples


def tiger_tuning_data(train, tuning_masks, tuning_users):
    # Frozen _build_val_tuning_data samples sorted tuning users, then uses masks in file order.
    ids = sorted(tuning_users["user_id"].astype(str))
    if len(ids) > 4000:
        ids = np.random.default_rng(202604).choice(ids, size=4000, replace=False).tolist()
    rows = tuning_masks.loc[tuning_masks["user_id"].astype(str).isin(ids)]
    train_ids = train["user_id"].astype(str)
    keep = train_ids.isin(ids)
    history = build_user_item_history(train.loc[keep, ["split", "items"]].assign(user_id=train_ids[keep]), False)
    return ([history.get(u, {}) for u in rows["user_id"].astype(str)], rows["observed_items"].tolist(),
            rows["target_items"].tolist())


def fit_tiger_variable(rec, train, tuning, mask_range):
    """Reuse TIGER's optimizer/fit locally, changing its existing target-count policy only."""
    native_rng = np.random.default_rng

    class MaskRng:
        def __init__(self, seed):
            self.shared = native_rng(seed)
            self.mask = native_rng(np.random.SeedSequence([seed, MASK_SEED]))
            self.bounds = None

        def __getattr__(self, name):
            return getattr(self.shared, name)

        def target_count(self, n):
            upper = min(3, n - 1) if mask_range == "1..3" else n - 1
            count = n - int(self.mask.integers(1, upper + 1))
            self.bounds = (max(1, n // 2), count)
            return count

        def integers(self, high):
            # Consume exactly the frozen position draw on the shared stream.
            # The variable stream chooses a uniform position in its own target set.
            if self.bounds is None or self.bounds[1] != high:
                raise RuntimeError("TIGER fit no longer draws a position after each training mask")
            fixed, variable = self.bounds
            self.bounds = None
            self.shared.integers(fixed)
            return self.mask.integers(variable)

    class FitNumpy:
        random = SimpleNamespace(default_rng=MaskRng)

        def __getattr__(self, name):
            return getattr(np, name)

    def target_count(n, rng, variable):
        if not variable:
            raise ValueError("Expected TIGER's variable training branch")
        return rng.target_count(n)

    # Scope the private mask seam to this call. Never monkeypatch shared TIGER globals
    # or alter its frozen fit. Shared draws keep row order, permutations and negatives paired.
    fit = TIGERSetRecommender.fit
    local_fit = FunctionType(fit.__code__, dict(fit.__globals__, np=FitNumpy(), _training_target_count=target_count))
    local_fit(rec, train, tuning, SEED, val_role="tuning")


def train_matched_arms(args, frozen_tiger, sid_cfg, items, names, sids, orders, val_masks, users, checkpoints):
    train = orders.loc[orders["split"].eq("train")]
    tuning_users = users.loc[users["val_role"].eq("tuning")]
    tuning_masks = unique_keys(val_masks.loc[val_masks["user_id"].isin(tuning_users["user_id"])], ORDER_KEYS)
    if (not tuning_masks["split"].eq("val").all() or not tuning_masks["mask_id"].eq(MAIN).all()
            or not tuning_masks["val_role"].eq("tuning").all()):
        raise ValueError("Matched training requires Proposal A half-basket masks from val/tuning only")
    check_half_masks(tuning_masks, orders.loc[orders["split"].eq("val")])
    arms = ("fixed_mask", "variable_mask")
    final = {arm: checkpoints / folder / run_name(args) for arm, folder in zip(
        arms, ("stage_b_fixedmask", "stage_b_varmask"), strict=True,
    )}
    tiger_name, sid_name = f"tiger_set_seed{SEED}.pt", f"llm_sid_gen_seed{SEED}"
    report = {"train_split": "train", "validation_split": "val", "validation_role": "tuning",
              "validation_mask": MAIN, "arms": {}}
    checkpoint_ids = {}
    with ExitStack() as claims:
        for path in final.values():
            path.parent.mkdir(parents=True, exist_ok=True)
            claim = path.with_name(f".{path.name}.running")
            with claim.open("x"):
                pass
            claims.callback(claim.unlink)
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"Refusing to overwrite Stage B1 checkpoint bundle: {path}")

        with TemporaryDirectory(prefix=".stage_b1_", dir=checkpoints) as tmp:
            staged = {arm: Path(tmp) / arm for arm in arms}
            training = tiger_examples(train)
            tuning = tiger_tuning_data(train, tuning_masks, tuning_users)
            for arm in arms:
                staged[arm].mkdir()
                variable = arm == "variable_mask"
                cfg = replace(frozen_tiger.cfg, variable_mask_train=variable, epochs=args.tiger_epochs,
                              max_train_samples_per_epoch=args.tiger_train_samples)
                tiger = TIGERSetRecommender(len(items), frozen_tiger.item_to_sid, cfg, "cuda")
                if variable:
                    fit_tiger_variable(tiger, training, tuning, args.variable_mask_range)
                else:
                    tiger.fit(training, tuning, SEED, val_role="tuning")
                tiger.save(staged[arm] / tiger_name)
                per_epoch = min(len(training), cfg.max_train_samples_per_epoch or len(training))
                report["arms"][arm] = dict(
                    methods=list(ARM_METHODS[arm]), mask_policy=args.variable_mask_range if variable else "half_basket",
                    tiger=dict(n_train_examples=len(training), n_train_per_epoch=per_epoch,
                               epochs_limit=cfg.epochs, train_samples_limit=cfg.max_train_samples_per_epoch,
                               n_train_draws=per_epoch * tiger.epochs_run_, epochs_run=tiger.epochs_run_,
                               best_epoch=tiger.best_epoch_, batch_size=cfg.batch_size, seed=SEED,
                               n_tuning_examples=len(tuning[0]), tuning_user_sample_seed=202604,
                               selection="min tuning SID NLL (min_delta=1e-4); restore best",
                               tuning_patience=cfg.patience),
                )
                del tiger
            del training, tuning

            for arm in arms:
                cfg = replace(sid_cfg, variable_mask_train=arm == "variable_mask",
                              variable_mask_range=args.variable_mask_range, sft_examples=args.sid_train_samples,
                              epochs=args.sid_epochs, alignment_epochs=args.sid_align_epochs)
                sid = LLMSIDGenRecommender(items, sids, cfg, category_names=names)
                log = sid.fit(train, tuning_masks, tuning_users, select_best_tuning=True)
                sid.save(staged[arm] / sid_name)
                report["arms"][arm]["sid"] = dict(
                    train_samples_limit=cfg.sft_examples, epochs_limit=cfg.epochs,
                    train_batch_size=cfg.train_batch_size, gradient_accumulation_steps=cfg.gradient_accumulation_steps,
                    alignment_epochs=cfg.alignment_epochs if cfg.use_alignment_stage else 0,
                    alignment_samples_limit=cfg.alignment_examples, alignment_source="catalog metadata and frozen SIDs",
                    n_alignment_examples=log.get("n_alignment_examples", 0), seed=cfg.seed,
                    tuning_user_sample_seed=cfg.seed, selection="min tuning eval_loss; restore best",
                    tuning_patience=1, **log["basket"],
                )
                del sid

            # Verify both bundles are complete before either is published. Renames
            # are on the same filesystem and the claims serialize same-run writers.
            for arm in arms:
                require_file(staged[arm] / tiger_name)
                for name in (*SID_ADAPTER_FILES, "item_sid_mapping.json"):
                    require_file(staged[arm] / sid_name / name)
                if final[arm].exists() or final[arm].is_symlink():
                    raise FileExistsError(f"Refusing to overwrite Stage B1 checkpoint bundle: {final[arm]}")
            for arm in arms:
                staged[arm].rename(final[arm])
                m_tiger, m_sid = ARM_METHODS[arm]
                checkpoint_ids.update({m_tiger: final[arm] / tiger_name, m_sid: final[arm] / sid_name})
    return checkpoint_ids, report


@dataclass
class Experiment:
    test_half: pd.DataFrame
    test_orders: pd.DataFrame
    cal_half: pd.DataFrame
    cal_orders: pd.DataFrame
    models: Models
    retriever: Retriever
    provenance: dict


def load_experiment(args):
    processed = ROOT / "data/processed" / args.dataset
    checkpoints = ROOT / "outputs/checkpoints" / args.dataset
    seed_file = f"_seed{SEED}.pt"
    manifest = args.cohort_file
    default_manifest = manifest is None and args.dataset == "instacart"
    if default_manifest:
        manifest = ROOT / "outputs/slates/instacart/probes/exact4tok_scores_out_of_pilot2k.parquet"
    if manifest is not None:
        require_file(manifest)
    bct_path = checkpoints / f"bct{seed_file}" if args.pool_tag == "main_N200" else None
    if bct_path is not None and not bct_path.is_file():
        raise FileNotFoundError(f"Stage B1 main_N200 retrieval requires {bct_path}; use --pool-tag nobct_N200 for no BCT")
    tiger_path = require_file(checkpoints / f"tiger_set{seed_file}")
    frozen = args.obs_mode == "frozen"
    ar_path = require_file(checkpoints / f"ar_gen{seed_file}") if frozen else None
    variant = "qwen1p5b_pilot2k_full" if args.dataset == "instacart" else "qwen1p5b_full"
    sid_path = args.sid_checkpoint or checkpoints / f"llm_sid_gen_{variant}_seed{SEED}"
    for name in SID_ADAPTER_FILES:
        require_file(sid_path / name)
    model_path = ROOT / args.model_dir
    require_file(model_path / "config.json")
    sid_cfg = LLMSIDGenConfig(**json.loads((sid_path / "slate_config.json").read_text())["config"])
    if sid_cfg.seed != SEED or sid_cfg.variable_mask_train:
        raise ValueError(f"Expected the frozen seed-{SEED} SID adapter: {sid_path}")
    sid_cfg = replace(sid_cfg, model_path=str(model_path), device="cuda")
    sid_map_path = ROOT / "data/semantic_ids" / args.dataset / "semantic_ids.parquet"
    sids, _ = load_semantic_ids(require_file(sid_map_path))
    items = pd.read_parquet(require_file(processed / "items.parquet"))
    if (not items["item_idx"].is_unique or set(items["item_idx"]) != set(range(len(items)))
            or items["category_id"].isna().any() or set(sids) != set(items["item_idx"])):
        raise ValueError("Stage B1 requires a dense catalog with categories and frozen SIDs for all items")
    names = category_names(args, items)
    cats = dict(zip(items["item_idx"], items["category_id"], strict=True))
    stats = load_training_statistics(processed)
    if stats.n_items != len(items):
        raise ValueError("Training statistics and catalog disagree")

    orders = pd.read_parquet(require_file(processed / "orders.parquet"),
                            columns=["split", *ORDER_KEYS, "order_seq", "items"])
    unique_keys(orders, ORDER_KEYS)
    orders = orders.sort_values(["user_id", "order_seq"], kind="stable")
    users = unique_keys(pd.read_parquet(require_file(processed / "users.parquet"),
                                       columns=["user_id", "val_role"]), ["user_id"])
    if not users["val_role"].isin(("tuning", "calibration", "selection")).all():
        raise ValueError("Unknown validation role in processed users")
    verify_no_leakage(orders, users)
    masks = pd.read_parquet(require_file(processed / "masks.parquet"),
                            filters=[("mask_id", "==", MAIN), ("split", "in", ["val", "test"])])
    test_half, test_orders = lock_test_cohort(
        orders.loc[orders["split"].eq("test")], masks.loc[masks["split"].eq("test")],
        manifest, args.max_orders, expected_size=2000 if default_manifest else None,
    )
    check_half_masks(test_half, test_orders)
    val_masks = masks.loc[masks["split"].eq("val")].merge(users, on="user_id", validate="many_to_one")
    cal_half, cal_orders = pd.DataFrame(), pd.DataFrame()
    if frozen and args.study in ("pool", "all"):
        cal_half = take_calibration(val_masks.loc[val_masks["val_role"].eq("calibration")],
                                    args.calibration_orders)
        check_half_masks(cal_half, orders.loc[orders["split"].eq("val")])
    if frozen and args.study in ("observed", "all"):
        cal_orders = orders.loc[orders["split"].eq("val")].merge(users, on="user_id", validate="one_to_one")
        cal_orders = cal_orders.loc[cal_orders["val_role"].eq("calibration")]
        cal_orders = take_calibration(cal_orders.loc[cal_orders["items"].map(len).ge(4)],
                                      args.calibration_orders)
    cal_users = set()
    for frame in (cal_half, cal_orders):
        if not frame.empty:
            cal_users.update(frame["user_id"])
    histories = {
        "test": build_user_item_history(orders.loc[orders["user_id"].isin(test_orders["user_id"])], True),
        "val": build_user_item_history(orders.loc[orders["user_id"].isin(cal_users)], False),
    }
    bct = BCTRecommender.load(bct_path, device="cuda") if bct_path is not None else None
    tiger = TIGERSetRecommender.load(tiger_path, device="cuda" if frozen else "cpu")
    ar = ARGenRecommender.load(ar_path, device="cuda") if frozen else None
    if any(m.seed != SEED or m.n_items != len(items) for m in (bct, tiger, ar) if m is not None):
        raise ValueError("Frozen BCT/AR/TIGER checkpoint does not match seed or catalog")
    if tiger.cfg.variable_mask_train:
        raise ValueError("Frozen TIGER checkpoint was trained with variable masks")
    tifu = None
    provenance = {
        "cohort_file": str(manifest) if manifest is not None else None,
        "cohort_rule": "sorted manifest test keys" if manifest is not None else "sorted processed test half-mask keys",
        "gpu": torch.cuda.get_device_name(),
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "sid_model_dir": str(model_path),
    }
    checkpoint_ids = {
        PREFIX: "pool_order", TIFU: "TIFU-train_plus_prior_val", TIFU_CG: "TIFU-train_plus_prior_val+isotonic",
        BCT: str(bct_path), CG: f"{bct_path}+isotonic", STATIC: str(ar_path), AR: str(ar_path),
        TIGER: str(tiger_path), SID: str(sid_path), EXACT: str(sid_path), EXACT_CG: f"{sid_path}+isotonic",
    }
    retrain_loaders = {}
    if frozen:
        tifu = {}
        for split, allowed in (("val", ("train",)), ("test", ("train", "val"))):
            tifu[split] = TIFUKNNRecommender(stats, len(items), k_neighbors=100)
            tifu[split].fit(orders.loc[orders["split"].isin(allowed)])
    else:
        paths, provenance["training"] = train_matched_arms(
            args, tiger, sid_cfg, items, names, sids, orders, val_masks, users, checkpoints,
        )
        paths.update({TIGER: tiger_path, SID: sid_path})
        checkpoint_ids.update({m: str(path) for m, path in paths.items()})
        tiger = None  # release the CPU copy used to read frozen configuration
    del orders, masks
    penalty_model = prior_script("12_run_l5_ablations.py")["GreedyPenaltyModel"]

    def load_sid(path):
        rec = LLMSIDGenRecommender.load(path, items, sids, category_names=names,
                                       model_path=model_path, device="cuda")
        rec.config.batch_size = args.sid_batch_size
        rec.model.eval()
        return rec

    def greedy_view(rec):
        # Wrap the greedy view only: Exact4Tok needs the raw forward API.
        view = copy.copy(rec)
        view.model = penalty_model(rec.model, 1.0)
        return view

    sid = load_sid(sid_path) if frozen else None
    if not frozen:
        for method, path in paths.items():
            if method in SID_METHODS:
                retrain_loaders[method] = lambda path=path: greedy_view(load_sid(path))
            else:
                retrain_loaders[method] = lambda path=path: TIGERSetRecommender.load(path, device="cuda")
    models = Models(args, histories, bct, stats, cats, ar=ar, tifu=tifu, tiger=tiger,
                    sid=sid, checkpoint_ids=checkpoint_ids, retrain_loaders=retrain_loaders)
    if sid is not None:
        models.sid[SID] = greedy_view(sid)
    return Experiment(test_half, test_orders, cal_half, cal_orders, models,
                      Retriever(bct, stats, histories, args.batch_size), provenance)


def run(args, experiment, slates_dir, tables_dir, sync):
    e = experiment
    slates_dir.mkdir(parents=True, exist_ok=False)
    tables_dir.mkdir(parents=True, exist_ok=False)
    panels = []
    if args.study in ("pool", "all"):
        panels.append(pool_panels(args, e.test_half, e.cal_half, e.retriever))
    if args.study in ("observed", "all"):
        panels.append(observed_panels(args, e.test_orders, e.cal_orders, e.retriever))
    report = dict(dataset=args.dataset, status="ok", seed=SEED, mask_seed=MASK_SEED, k=K,
                  n_bootstrap=BOOTSTRAPS, max_orders=args.max_orders, n_locked_orders=len(e.test_orders),
                  study=args.study, pool_family=args.pool_family, obs_target=args.obs_target, obs_mode=args.obs_mode,
                  pool_tag=args.pool_tag, sid_fallback="pool order" if args.pool_tag == "nobct_N200" else "BCT",
                  sid_repetition_penalty=1.0, exact_chunk_size=args.exact_chunk_size,
                  batch_size=args.batch_size, sid_batch_size=args.sid_batch_size,
                  latency_definition="synchronized inference ms/order (amortized within batch); excludes retrieval, "
                                     "calibration and I/O",
                  calibration_orders_limit=args.calibration_orders,
                  common_pool="O1 retrieval context, O3 exclusions, ordered candidates shared across O1/O2/O3",
                  common_calibration="single O1 mapping per calibrator reused across O1/O2/O3",
                  conditions={}, **e.provenance)
    if args.obs_mode == "retrain_variable":
        report["method_arms"] = {method: arm for arm, methods in ARM_METHODS.items() for method in methods}
        report["variable_mask_policy"] = args.variable_mask_range
    e.test_orders[ORDER_KEYS].to_parquet(slates_dir / "locked_test_cohort.parquet", index=False)
    scores, means, ceilings, maps_by_condition = {}, [], [], {}
    for group in panels:
        for panel in group:
            print(f"Stage B1 {panel.name}: {len(panel.test):,} test orders", flush=True)
            fit_key = "common_O1" if panel.family == "common" else panel.name
            if fit_key not in maps_by_condition:
                maps_by_condition[fit_key] = calibrate(panel, e.models)
            maps = maps_by_condition[fit_key]
            slate_path = slates_dir / f"{panel.name}_slates.parquet"
            pool_path = slates_dir / f"{panel.name}_pools.parquet"
            cal_path = slates_dir / f"{panel.name}_calibration_pools.parquet"
            pool_columns = KEYS + ["observed_items", "target_items", "excluded_items", "candidate_pool",
                                   "n_observed", "n_target"]
            panel.test[pool_columns].to_parquet(pool_path, index=False)
            if panel.cal is not None and fit_key == panel.name:
                panel.cal[pool_columns + ["val_role"]].to_parquet(cal_path, index=False)
            save_slates(make_slates(args, panel, e.models, maps, sync), slate_path)
            stored, focal = load_slates(slate_path), pd.read_parquet(pool_path)
            checks = validate_stored(stored, focal, panel, args.dataset)
            scored = score_stored(stored, focal, e.models.histories["test"], e.models.cats)
            scores[panel.name] = scored
            cond = dict(condition=panel.name, family=panel.family, pool_size=panel.n,
                        observed_count=panel.observed_count)
            for method, rows in scored.groupby("method", sort=False):
                # Same user-clustered estimand used for paired deltas.
                grouped = rows.groupby("user_id")[list(METRICS)].mean()
                means.append(dict(**cond, method=method, n_orders=len(rows), n_users=len(grouped),
                                  n_explore_orders=int(rows["Explore-Recall@10"].count()),
                                  **grouped.mean().to_dict()))
            ceiling_rows = pd.DataFrame([
                compute_pool_ceilings(t, p, e.models.cats, k=K)
                for t, p in focal[["target_items", "candidate_pool"]].itertuples(index=False, name=None)
            ]).assign(user_id=focal["user_id"])
            ceilings.append(dict(**cond, n_orders=len(focal), n_users=focal["user_id"].nunique(),
                                 **ceiling_rows.groupby("user_id").mean().mean().to_dict()))
            report["conditions"][panel.name] = dict(
                **cond, n_orders=len(focal), n_users=int(focal["user_id"].nunique()),
                n_excluded_by_min_basket_size=len(e.test_orders) - len(focal),
                slate_file=slate_path.name, pool_file=pool_path.name,
                calibration_condition=fit_key if maps else None,
                calibration={m: value.fit for m, value in maps.items()} if fit_key == panel.name else {},
                calibration_pool_file=cal_path.name if cal_path.is_file() else None,
                diagnostics=checks,
                fallback_slots=(stored.groupby("method")["fallback_slots"].sum(min_count=1).dropna()
                                .astype(int).to_dict() if "fallback_slots" in stored else {}),
            )
    pd.DataFrame(means).to_csv(tables_dir / "metrics.csv", index=False)
    pd.DataFrame(ceilings).to_csv(tables_dir / "ceilings.csv", index=False)
    paired = contrasts(scores)
    paired.to_csv(tables_dir / "paired_contrasts.csv", index=False)
    report["paired_families"] = paired.groupby("family").size().to_dict()
    report["undefined_explore"] = "excluded from Explore-Recall means and paired contrasts; see n_explore_orders"
    report["contrast_sign"] = "condition_b/method_b minus condition_a/method_a"
    report["artifacts"] = ["metrics.csv", "ceilings.csv", "paired_contrasts.csv"]
    (tables_dir / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main(argv=None):
    args = parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise SystemExit("Run Stage B1 only on a Slurm GPU allocation")
    identity = run_name(args)
    slates = ROOT / "outputs/slates" / args.dataset / "stage_b"
    tables = ROOT / "outputs/tables/stage_b" / args.dataset
    if (slates / identity).exists() or (tables / identity).exists():
        raise FileExistsError(f"Refusing to overwrite existing Stage B1 run {identity}; choose another --run-tag")
    slates.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".stage_b1_", dir=slates) as s, TemporaryDirectory(
        prefix=".stage_b1_", dir=tables,
    ) as t:
        # An exclusive claim prevents two jobs from publishing to the same run.
        claim = tables / f".{identity}.running"
        with claim.open("x"):
            pass
        try:
            if (slates / identity).exists() or (tables / identity).exists():
                raise FileExistsError(f"Stage B1 run already published: {identity}")
            run(args, load_experiment(args), Path(s) / identity, Path(t) / identity, torch.cuda.synchronize)
            (Path(s) / identity).rename(slates / identity)
            (Path(t) / identity).rename(tables / identity)
        finally:
            claim.unlink()
    print(f"Stage B1 PASS: {tables / identity / 'receipt.json'}", flush=True)


if __name__ == "__main__":
    main()
