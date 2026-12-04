"""Step 9 H3 mechanisms; compute modes run only in a Slurm allocation."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import runpy
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("instacart", "online_retail_ii", "complete_journey")
TRAIN_VARIANTS = ("ar_cat", "ar_no_o", "ar_no_h", "ar_fixed")
EVAL_MODES = ("table9a_eval", "table9b_tost", "fig8_frontiers", "fig9_dependence")
K, SEED, POOL, MASK = 10, 13, "main_N200", "half_basket_main"
KEYS = ["split", "user_id", "order_id", "mask_id"]
ORDER_KEYS = ["user_id", "order_id"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=("train_ablations", *EVAL_MODES, "verify-only"))
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--variant", choices=(*TRAIN_VARIANTS, "all"), default="all")
    p.add_argument("--seed", type=int, choices=(SEED,), default=SEED, help="Step 9 freezes seed 13")
    p.add_argument("--device", choices=("cpu", "cuda"), help="Default: CUDA for model runs, CPU for Fig. 9")
    p.add_argument("--receipt-for", choices=("train_ablations", *EVAL_MODES, "eval"),
                   help="Verification scope (default: all four evaluation modes)")
    args = p.parse_args(argv)
    if args.receipt_for is not None and args.mode != "verify-only":
        p.error("--receipt-for requires --mode verify-only")
    if args.mode not in {"train_ablations", "verify-only"} and args.variant != "all":
        p.error("--variant applies only to training/checking its receipt")
    if args.dataset == "complete_journey" and args.mode == "train_ablations":
        p.error("CJ is supported for Panel B, Fig. 8 and Fig. 9, not retraining")
    return args


class Paths:
    def __init__(self, dataset):
        self.dataset = dataset
        self.proc = ROOT / "data" / "processed" / dataset
        self.pool = ROOT / "data" / "pools" / dataset / f"pools_{POOL}.parquet"
        self.ckpt = ROOT / "outputs" / "checkpoints" / dataset
        self.slates = ROOT / "outputs" / "slates" / dataset / "step9"
        self.tables = ROOT / "outputs" / "tables" / dataset
        self.figs = ROOT / "outputs" / "figures" / dataset
        self.frozen = self.slates.parent / f"slates_phase2_{POOL}_seed{SEED}.parquet"
        self.panel = self.slates.parent / f"slates_phase2_panel_b_{POOL}_seed{SEED}.parquet"
        self.ar = self.ckpt / f"ar_gen_seed{SEED}.pt"
        self.bct = self.ckpt / f"bct_seed{SEED}.pt"

    def table(self, stem, ext="csv"):
        return self.tables / f"{stem}_{self.dataset}.{ext}"

    def figure(self, stem, ext="png"):
        return self.figs / f"{stem}_{self.dataset}.{ext}"

    def checkpoint(self, variant):
        return self.ckpt / "step9" / f"{variant}_seed{SEED}.pt"

    def stored(self, stem):
        return self.slates / f"{stem}_seed{SEED}.parquet"

    def receipt(self, mode):
        return self.slates / f"receipt_{mode}_seed{SEED}.json"


def output_files(paths, mode):
    return {
        "table9a_eval": [
            paths.table("table9a_ablations"), paths.stored("table9a"),
        ],
        "table9b_tost": [
            paths.table("table9b_stability_tost"), paths.table("table9b_stability_tost", "json"),
            paths.table("table9b_nested_sampling"), paths.table("table9b_crossfit_utility"),
            paths.stored("table9b"), paths.stored("table9b_exact"),
        ],
        "fig8_frontiers": [
            paths.figure("fig8_frontiers"), paths.figure("fig8_frontiers", "csv"), paths.stored("fig8"),
        ],
        "fig9_dependence": [
            paths.figure("fig9_dependence"), paths.figure("fig9_dependence", "csv"),
            paths.stored("fig9"), paths.stored("fig9_lift_scores"),
        ],
    }[mode]


def json_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_suffix(f".{os.getpid()}.tmp")
    stage.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    stage.replace(path)


def artifact_stats(files):
    stats = {}
    for path in files:
        info = path.stat()
        if not info.st_size:
            raise ValueError(f"empty artifact: {path}")
        stats[str(path.relative_to(ROOT))] = {"bytes": info.st_size, "mtime_ns": info.st_mtime_ns}
    return stats


def write_receipt(paths, mode, files, evidence):
    json_write(paths.receipt(mode), {
        "mode": mode, "dataset": paths.dataset, "seed": SEED, "pool": POOL,
        "slurm_job_id": os.environ["SLURM_JOB_ID"], "artifacts": artifact_stats(files), "evidence": evidence,
    })


def check_table9b_receipt(paths):
    with paths.table("table9b_stability_tost").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    pairs = {(row["method_a"], row["method_b"]) for row in rows}
    if len(rows) != 5 or len(pairs) != 5:
        raise ValueError("Table 9B requires five unique contrast rows")
    for row in rows:
        p_low, p_high, p_max = (float(row[key]) for key in ("tost_p_lower", "tost_p_upper", "tost_p_max"))
        lo95, lo90, hi90, hi95 = (float(row[key]) for key in ("ci95_low", "ci90_low", "ci90_high", "ci95_high"))
        delta = float(row["SESOI_CatCov"])
        equiv = row["tost_equivalent_at_1pp"]
        if (delta != .01 or int(row["n_resamples"]) != 2000 or int(row["draws"]) != 256
                or not 0 <= p_low <= 1 or not 0 <= p_high <= 1 or p_max != max(p_low, p_high)
                or not -1 <= lo95 <= lo90 <= hi90 <= hi95 <= 1
                or equiv not in {"True", "False"}
                or (equiv == "True") != (p_max < .05 and -delta < lo90 <= hi90 < delta)
                or not math.isfinite(float(row["CoveredCategories@10"]))):
            raise ValueError("Table 9B contains invalid uncertainty or equivalence results")


def verify_receipts(paths, scope, variant):
    modes = (EVAL_MODES[1:] if paths.dataset == "complete_journey" else EVAL_MODES) if scope == "eval" else (scope,)
    if scope == "train_ablations":
        modes = TRAIN_VARIANTS if variant == "all" else (variant,)
    expected_job = os.environ.get("EXPCTL_SLURM_JOB_ID")
    for mode in modes:
        receipt = json.loads(paths.receipt(mode).read_text(encoding="utf-8"))
        files = [paths.checkpoint(mode)] if mode in TRAIN_VARIANTS else output_files(paths, mode)
        identity = (receipt["mode"], receipt["dataset"], receipt["seed"], receipt["pool"])
        if identity != (mode, paths.dataset, SEED, POOL) or not receipt["slurm_job_id"]:
            raise ValueError(f"receipt identity mismatch: {mode}")
        if expected_job and receipt["slurm_job_id"] != expected_job:
            raise ValueError(f"{mode} receipt belongs to another Slurm allocation")
        stats = artifact_stats(files)
        evidence = receipt["evidence"]
        if stats != receipt["artifacts"]:
            raise ValueError(f"changed artifact: {mode}")
        if mode in TRAIN_VARIANTS:
            if evidence["val_role"] != "tuning" or evidence["train_examples"] < 1 or evidence["tuning_examples"] < 1:
                raise ValueError(f"training receipt lacks a valid train/tuning split: {mode}")
        else:
            diagnostics = evidence["appendix_c1"]
            counts = {"table9a_eval": 10, "table9b_tost": 21, "fig8_frontiers": 24, "fig9_dependence": 5}
            if len(diagnostics) != counts[mode] or not all(d["passed"] for d in diagnostics.values()):
                raise ValueError(f"{mode} does not pass complete Appendix C.1")
            if mode == "table9b_tost" and (
                evidence["exact_max_solver_gap"] != 0.0 or not evidence["exact_c1_passed"]
                or evidence["contrast_count"] != 5
            ):
                raise ValueError("Table 9B missing exact-optimum or pre-specified contrast evidence")
            if mode == "table9b_tost":
                check_table9b_receipt(paths)
        print(f"PASS {paths.dataset} {mode}: {len(stats)} artifacts, Slurm {receipt['slurm_job_id']}")


# Keep help and the expctl callback usable without loading torch, pandas or data.
CLI = parse_args() if __name__ == "__main__" else None
if CLI is not None and CLI.mode == "verify-only":
    verify_receipts(Paths(CLI.dataset), CLI.receipt_for or "eval", CLI.variant)
    sys.exit()
if CLI is not None and not os.environ.get("SLURM_JOB_ID"):
    sys.exit("Compute modes require a Slurm allocation; use --mode verify-only on the login node.")

sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
import torch

from slate_basket.analysis.study3_h3_mechanisms import (
    ALPHAS, BEAMS, CONTRASTS, DEPENDENCE_CONTRASTS, DRAW_COUNTS, GROUPS, LIFT_LABEL, N_BOOTSTRAP,
    PANEL_SEED, SECOND_DRAW_SEED, SESOI, WEIGHTS, TrainingLift, assign_lift_deciles, coverage_count,
    draw_bitsets, exact_joint_coverage, plot_dependence, plot_frontiers, tost_equivalence,
    user_cluster_bootstrap, weighted_coverage_select,
)
from slate_basket.calibration.isotonic import HitProbabilityCalibrator, raw_hit_probabilities
from slate_basket.data.statistics import build_user_item_history
from slate_basket.evaluation.diagnostics import run_pre_analysis_checks
from slate_basket.evaluation.inference import holm_bonferroni
from slate_basket.evaluation.metrics import catcov_at_k, covered_categories_at_k, recall_at_k
from slate_basket.evaluation.slate_store import load_slates, save_slates
from slate_basket.models.l1_independent.bct import BCTRecommender
from slate_basket.models.l2_diversity.mmr import mmr_select
from slate_basket.models.l3_rerank.coverage_greedy import coverage_greedy_select
from slate_basket.models.l4_generative.ar_diagnostics import (
    ar_joint_coverage_select, ar_marginal_coverage_select, ar_marginal_topk_select,
)
from slate_basket.models.l4_generative.ar_gen import ARGenRecommender
from slate_basket.models.l4_generative.ar_variants import ARVariant, VARIANTS, constrained_decode

METRICS = ["Recall@10", "CatCov@10", "CoveredCategories@10"]
SELECTORS = {
    "AR-Marginal-TopK": lambda pool, cats, draws: ar_marginal_topk_select(pool, draws, k=K),
    "AR-Marginal-Coverage": lambda pool, cats, draws: ar_marginal_coverage_select(pool, cats, draws, k=K),
    "AR-Joint-Coverage": lambda pool, cats, draws: ar_joint_coverage_select(pool, cats, draws, k=K),
}
BASE_AR = "AR-Gen"
NO_OBS = "AR-Gen (-O at inference)"
COVERAGE_AR = "AR-Gen (Coverage-weighted decoding)"


def catalog(paths):
    items = pd.read_parquet(paths.proc / "items.parquet", columns=["item_idx", "category_id"])
    mapping = {int(i): int(c) for i, c in items.itertuples(index=False, name=None)}
    if len(mapping) != len(items) or set(mapping) != set(range(len(items))):
        raise ValueError("item catalog must be unique and dense")
    return mapping


def read_orders(paths, splits):
    return pd.read_parquet(paths.proc / "orders.parquet", columns=["user_id", "order_seq", "split", "items"],
                           filters=[("split", "in", list(splits))])


def train(paths, args):
    # Reuse the read-only Phase 2 example/role/seed builders; no duplicated
    # split logic, and frozen checkpoint is the source of the hyperparameter budget.
    helpers = runpy.run_path(str(ROOT / "scripts" / "03_train_models.py"))
    frozen = ARGenRecommender.load(paths.ar, device="cpu")
    cats = catalog(paths)
    if frozen.seed != SEED or frozen.n_items != len(cats):
        raise ValueError("frozen AR checkpoint does not match seed/catalog")
    cfg = frozen.cfg
    del frozen
    orders = read_orders(paths, ("train",))
    users = pd.read_parquet(paths.proc / "users.parquet")
    masks = pd.read_parquet(paths.proc / "masks.parquet", filters=[("split", "==", "val"), ("mask_id", "==", MASK)])
    examples, seq_examples = helpers["_build_incremental_train_examples"](orders)
    del seq_examples
    tuning, seq_tuning = helpers["_build_val_tuning_data"](orders, users, masks)
    del seq_tuning, orders, masks, users
    for variant in (TRAIN_VARIANTS if args.variant == "all" else (args.variant,)):
        print(f"Training {VARIANTS[variant]} on {len(examples):,} chronological examples", flush=True)
        helpers["seed_everything"](SEED)
        rec = ARVariant(len(cats), variant, cfg, args.device or "cuda", cats)
        rec.fit(examples, tuning, SEED, val_role="tuning")
        path = paths.checkpoint(variant)
        rec.save(path)
        write_receipt(paths, variant, [path], {"val_role": "tuning", "train_examples": len(examples),
                      "tuning_examples": len(tuning[0]), "ar_config": asdict(cfg)})
        print(f"Saved {path}", flush=True)
        del rec


class StudyData:
    def __init__(self, paths, *, calibration=False, history=True, panel=False):
        self.paths = paths
        self.cats = catalog(paths)
        masks = pd.read_parquet(paths.proc / "masks.parquet", filters=[
            ("mask_id", "==", MASK), ("split", "in", ["val", "test"] if calibration else ["test"]),
        ])
        pools = pd.read_parquet(paths.pool, columns=[*KEYS, "candidate_pool"], filters=[
            ("mask_id", "==", MASK), ("split", "in", ["val", "test"] if calibration else ["test"]),
        ])
        focal = masks.loc[masks["split"].eq("test")].sort_values(ORDER_KEYS)
        if panel:
            if paths.dataset == "instacart":
                focal = focal.sample(n=5000, random_state=PANEL_SEED).sort_values(ORDER_KEYS)
            manifest = pd.read_parquet(paths.panel, columns=KEYS,
                                       filters=[("method", "==", "AR-Joint-Coverage")])
            self.assert_keys(manifest, focal)
        self.focal = self.join(focal, pools)
        if history:
            orders = read_orders(paths, ("train", "val"))
            self.test_hist = build_user_item_history(orders, include_val=True)
        if calibration:
            users = pd.read_parquet(paths.proc / "users.parquet", columns=["user_id", "val_role"])
            cal_users = set(users.loc[users["val_role"].eq("calibration"), "user_id"])
            val = masks.loc[masks["split"].eq("val") & masks["user_id"].isin(cal_users)]
            self.calibration = self.join(val, pools)
            self.train_hist = build_user_item_history(orders, include_val=False)

    @staticmethod
    def assert_keys(actual, expected):
        a = pd.MultiIndex.from_frame(actual[KEYS])
        b = pd.MultiIndex.from_frame(expected[KEYS])
        if not a.is_unique or not b.is_unique or len(a) != len(b) or not a.sort_values().equals(b.sort_values()):
            raise ValueError("stored slates do not match the exact frozen cohort keys")

    @staticmethod
    def join(masks, pools):
        frame = masks.merge(pools, on=KEYS, how="left", validate="one_to_one")
        if frame.empty or frame["candidate_pool"].isna().any():
            raise ValueError("empty cohort or missing frozen pools")
        for row in frame.itertuples(index=False):
            pool = set(row.candidate_pool)
            if len(pool) < K or len(pool) != len(row.candidate_pool) or not pool.isdisjoint(row.observed_items):
                raise ValueError("frozen pool must have >=10 unique legal items")
        return frame

    def frozen_slates(self, methods):
        stored = pd.read_parquet(self.paths.frozen, filters=[
            ("split", "==", "test"), ("mask_id", "==", MASK), ("method", "in", list(methods)),
        ]).merge(self.focal[KEYS], on=KEYS, validate="many_to_one")
        for method in methods:
            group = stored.loc[stored["method"].eq(method)]
            self.assert_keys(group, self.focal)
            checkpoint = {"BCT": self.paths.bct.stem, "Coverage-Greedy": f"{self.paths.bct.stem}+iso",
                          "Pairwise-Greedy": f"{self.paths.bct.stem}+lift"}.get(method, self.paths.ar.stem)
            if not group["checkpoint"].eq(checkpoint).all() or not group["k"].ge(K).all():
                raise ValueError(f"frozen control checkpoint or slate budget mismatch: {method}")
        if not stored["seed"].eq(SEED).all() or not stored["pool_id"].eq(POOL).all():
            raise ValueError("frozen Phase 2 controls are not from the configured seed and pool")
        return stored

    def record(self, r, method, slate, *, checkpoint, level="L4", k=K, **measurements):
        return dict(dataset=self.paths.dataset, split=r.split, user_id=r.user_id, order_id=r.order_id,
                    mask_id=r.mask_id, method=method, seed=SEED, pool_id=POOL, k=k,
                    slate=list(slate), checkpoint=checkpoint, level=level,
                    **({"latency_ms": None, "forward_passes": None} | measurements))

    def store_and_check(self, frame, stem, *, k=K, exact_pool=None):
        path = self.paths.stored(stem)
        save_slates(frame, path)
        stored = load_slates(path)
        pool = self.focal if exact_pool is None else exact_pool
        checks = run_pre_analysis_checks(stored, self.focal, pool, k_check=k, expected_keys=self.focal)
        if not checks or not all(c["passed"] for c in checks.values()):
            raise ValueError(f"{stem} Appendix C.1 failed: {checks}")
        return stored, checks

    def score(self, stored):
        joined = stored.merge(self.focal[[*KEYS, "target_items"]], on=KEYS, validate="many_to_one")
        metric_rows = []
        for r in joined.itertuples(index=False):
            target = set(r.target_items)
            metric_rows.append((recall_at_k(r.slate, target, K), catcov_at_k(r.slate, target, self.cats, K),
                                covered_categories_at_k(r.slate, target, self.cats, K)))
        return pd.concat([joined.drop(columns=["target_items", "slate"]), pd.DataFrame(metric_rows, columns=METRICS)], axis=1)


def load_bct(data, device):
    bct = BCTRecommender.load(data.paths.bct, device=device)
    if bct.seed != SEED or bct.n_items != len(data.cats):
        raise ValueError("frozen BCT checkpoint does not match seed/catalog")
    cal = data.calibration.copy()
    cal["width"] = cal["candidate_pool"].map(len)
    calibrator = HitProbabilityCalibrator()
    calibrator.fit_expected_m(cal["n_observed"].to_numpy(), cal["n_target"].to_numpy())
    raw, labels = [], []
    for _, group in cal.groupby("width", sort=False):
        logits = bct.score_batch_candidates(
            [data.train_hist.get(u, {}) for u in group["user_id"]], group["observed_items"].tolist(),
            group["candidate_pool"].tolist(), batch_size=1024,
        )
        for row, scores in zip(group.itertuples(index=False), logits, strict=True):
            raw.append(raw_hit_probabilities(scores, calibrator.get_expected_m(row.n_observed)))
            labels.append(np.isin(row.candidate_pool, row.target_items))
    report = calibrator.fit_isotonic(np.concatenate(raw), np.concatenate(labels))
    if not np.isfinite([report.raw_brier, report.calibrated_brier]).all():
        raise ValueError("calibration Brier scores are not finite")
    return bct, calibrator, asdict(report)


class PanelAR(ARGenRecommender):
    """Observe the frozen sampler's real forward calls without altering its decisions."""
    observer = None

    def _pool_logits(self, base, prefix, embeddings, bias):
        if self.observer is not None:
            self.observer(tuple(prefix.shape))
        return super()._pool_logits(base, prefix, embeddings, bias)


def load_ar(data, device):
    ar = PanelAR.load(data.paths.ar, device=device)
    if ar.seed != SEED or ar.n_items != len(data.cats):
        raise ValueError("frozen AR checkpoint does not match seed/catalog")
    return ar


class Benchmark:
    """Synchronized single-order latency, exact encoder calls and forwarded rows.

    Includes scoring and selection, CPU orchestration, host transfers; excludes
    one-time checkpoint load, isotonic fit and warmups. A beam/draw tile can
    forward multiple trajectories within a single encoder invocation.
    """
    def __init__(self, device, bf16):
        self.device = torch.device(device)
        self.protocol = {
            "hardware": torch.cuda.get_device_name(self.device) if self.device.type == "cuda"
            else os.uname().machine + " CPU",
            "device": str(self.device), "precision": "bf16 autocast (fp32 parameters)" if bf16 else "fp32",
            "batch_size": 1, "torch_threads": torch.get_num_threads(),
        }
        self.calls = self.rows = 0

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def hook(self, _model, args, _out):
        self.calls += 1
        self.rows += len(args[0])

    def generate(self, data, cohort, method, fn, models, checkpoint, level, **settings):
        records = []
        hooks = [m.model.encoder.register_forward_hook(self.hook) for m in models]
        try:
            for row in cohort.head(3).itertuples(index=False):
                fn(row, data.test_hist.get(row.user_id, {}), -1)
            self.sync()
            for i, row in enumerate(cohort.itertuples(index=False)):
                hist = data.test_hist.get(row.user_id, {})
                self.calls = self.rows = 0
                self.sync()
                start = time.perf_counter()
                slate, audit = fn(row, hist, i)
                self.sync()
                elapsed = 1000 * (time.perf_counter() - start)
                records.append(data.record(row, method, slate, checkpoint=checkpoint, level=level,
                                           latency_ms=elapsed, forward_passes=self.calls, forward_rows=self.rows,
                                           fallback_count=len(audit), fallback_audit=json.dumps([asdict(x) for x in audit]),
                                           **settings))
        finally:
            for hook in hooks:
                hook.remove()
        print(f"{method}: {len(records):,} orders", flush=True)
        return records


def bct_scores(bct, row, h):
    scores = bct.score_batch_candidates([h], [row.observed_items], [row.candidate_pool], batch_size=1)[0]
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite BCT logits")
    return scores


def bct_probs(calibrator, scores, row):
    return calibrator.transform(raw_hit_probabilities(scores, calibrator.get_expected_m(row.n_observed)))


def summarize_benchmark(scored):
    rows = []
    for method, grp in scored.groupby("method", sort=False):
        row = {"method": method, "n_orders": len(grp), "n_users": grp["user_id"].nunique()}
        row.update(grp.groupby("user_id")[METRICS].mean().mean().to_dict())
        row.update(p50_latency_ms=float(grp["latency_ms"].quantile(.5)),
                   p95_latency_ms=float(grp["latency_ms"].quantile(.95)),
                   mean_forward_passes=float(grp["forward_passes"].mean()),
                   min_forward_passes=int(grp["forward_passes"].min()),
                   max_forward_passes=int(grp["forward_passes"].max()),
                   mean_forward_rows=float(grp["forward_rows"].mean()),
                   fallback_count=int(grp["fallback_count"].sum()),
                   orders_with_fallback=int(grp["fallback_count"].gt(0).sum()))
        for key in ("panel", "family", "parameter", "value"):
            if key in grp:
                row[key] = grp[key].iloc[0]
        rows.append(row)
    return pd.DataFrame(rows)


def table9a(paths, args):
    data = StudyData(paths, calibration=True)
    ar = load_ar(data, args.device or "cuda")
    bct, cal, report = load_bct(data, str(ar.device))
    if ar._use_bf16 != bct._use_amp():
        raise ValueError("BCT and AR must use the same autocast protocol")
    bench = Benchmark(ar.device, ar._use_bf16)
    rows = []

    def add(name, fn, models, ckpt, level="L4"):
        rows.extend(bench.generate(data, data.focal, name, fn, models, ckpt, level))

    for variant in TRAIN_VARIANTS:
        rec = ARVariant.load(paths.checkpoint(variant), device=str(ar.device))
        if rec.variant != variant or rec.n_items != ar.n_items or rec.seed != SEED or rec.cfg != ar.cfg:
            raise ValueError(f"checkpoint mismatch: {variant}")
        if variant == "ar_cat":
            loaded_cats = {i: rec.categories[c] for i, c in enumerate(rec._item_categories)}
            if loaded_cats != data.cats:
                raise ValueError("AR-Cat category vocabulary does not match the frozen catalog")
            add(rec.name, lambda r, h, _: rec.decode_categories(
                h, r.observed_items, r.candidate_pool, bct_scores(bct, r, h), K,
            ), [bct, rec], f"{paths.checkpoint(variant).stem}+{paths.bct.stem}")
        else:
            add(rec.name, lambda r, h, _: (constrained_decode(
                rec, h, r.observed_items, r.candidate_pool, data.cats, k=K,
            ), []), [rec], paths.checkpoint(variant).stem)
        del rec

    for method, alpha, omit in ((BASE_AR, 0., False), (NO_OBS, 0., True), (COVERAGE_AR, 1., False)):
        add(method, lambda r, h, _: (constrained_decode(
            ar, h, r.observed_items, r.candidate_pool, data.cats, k=K, alpha=alpha, omit_observed=omit,
        ), []), [ar], paths.ar.stem)

    def static(r, h, _):
        scores = ar.score_static_batch([h], [r.observed_items], [r.candidate_pool], batch_size=1)[0]
        return r.candidate_pool[np.argsort(-scores, kind="stable")[:K]].tolist(), []

    add("AR-Static", static, [ar], paths.ar.stem)
    add("BCT", lambda r, h, _: (r.candidate_pool[np.argsort(-bct_scores(bct, r, h), kind="stable")[:K]].tolist(), []),
        [bct], paths.bct.stem, "L1")
    add("Coverage-Greedy", lambda r, h, _: (coverage_greedy_select(
        r.candidate_pool, bct_probs(cal, bct_scores(bct, r, h), r),
        np.array([data.cats[i] for i in r.candidate_pool]), k=K,
    ), []), [bct], f"{paths.bct.stem}+iso", "L3")
    stored, checks = data.store_and_check(pd.DataFrame(rows), "table9a")
    summary = summarize_benchmark(data.score(stored)).assign(**bench.protocol)
    summary["coverage_bonus_alpha"] = np.where(summary["method"].eq(COVERAGE_AR), 1., np.nan)
    paths.tables.mkdir(parents=True, exist_ok=True)
    summary.to_csv(paths.table("table9a_ablations"), index=False)
    write_receipt(paths, args.mode, output_files(paths, args.mode), {
        "appendix_c1": checks, "calibration": report, "benchmark": bench.protocol,
    })


def sample_panel(ar, cohort, history, seed):
    """Reproduce Panel B batching and account for each order's actual calls/rows."""
    batch_size, tile, max_steps = 512, 16, 16
    group_size = batch_size // tile
    n_tiles = DRAW_COUNTS[-1] // tile
    n_groups = (len(cohort) + group_size - 1) // group_size
    calls = np.zeros((n_groups, n_tiles), dtype=int)
    group_ix, tile_ix = 0, -1

    def observe(shape):
        nonlocal tile_ix, group_ix
        orders, draws, step = shape
        if step == 0:
            tile_ix += 1
            if tile_ix == n_tiles:
                group_ix += 1
                tile_ix = 0
        if draws != tile or orders != min(group_size, len(cohort) - group_ix * group_size):
            raise ValueError("frozen sampler batching changed; update Step 9 accounting")
        calls[group_ix, tile_ix] += 1

    ar.observer = observe
    try:
        samples = ar.sample_missing_sets_batch(
            [history.get(u, {}) for u in cohort["user_id"]], cohort["observed_items"].tolist(),
            cohort["candidate_pool"].tolist(), n_samples=DRAW_COUNTS[-1], max_steps=max_steps,
            seed=seed, batch_size=batch_size,
        )
    finally:
        ar.observer = None
    if (len(samples) != len(cohort) or any(len(x) != DRAW_COUNTS[-1] for x in samples)
            or np.any(calls == 0) or np.any(calls > max_steps)):
        raise ValueError("incomplete frozen sampler trace")
    return samples, {m: np.repeat(calls[:, :m // tile].sum(axis=1), group_size)[:len(cohort)] for m in DRAW_COUNTS}


def selection_id(method, batch, m):
    return method if (batch, m) == (1, 256) else f"{method} | batch={batch} M={m}"


def paired_metrics(scored):
    paired = scored.pivot(index=ORDER_KEYS, columns="method", values=METRICS)
    if paired.empty or paired.isna().any().any():
        raise ValueError("paired comparison requires complete, common order keys")
    return paired


def primary_contrasts(paired):
    out = []
    for a, b in CONTRASTS:
        row = {"method_a": a, "method_b": b, "n_orders": len(paired), "n_resamples": N_BOOTSTRAP,
               "draws": DRAW_COUNTS[-1], "SESOI_CatCov": SESOI}
        users = paired.index.get_level_values("user_id")
        for metric in METRICS:
            va, vb = paired[metric][a], paired[metric][b]
            result, cluster = user_cluster_bootstrap(users, va - vb)
            row[metric] = result["mean"]  # Signed A-B effect, with explicit arm means below.
            row[f"{metric}_a"] = float(va.groupby(level="user_id").mean().mean())
            row[f"{metric}_b"] = float(vb.groupby(level="user_id").mean().mean())
            row.update({f"{metric}_{key}": value for key, value in result.items()})
            if metric == "CatCov@10":
                row.update(result)
                row.update(tost_equivalence(cluster, result["ci90_low"], result["ci90_high"]))
        out.append(row)
    result = pd.DataFrame(out)
    for metric in METRICS:
        result[f"{metric}_p_holm"] = holm_bonferroni(result[f"{metric}_p_two_sided"].tolist())
    result["tost_p_holm"] = holm_bonferroni(result["tost_p_max"].tolist())
    result["tost_equivalent_holm_at_1pp"] = result["tost_equivalent_at_1pp"] & result["tost_p_holm"].lt(.05)
    return result


def table9b(paths, args):
    data = StudyData(paths, panel=True)
    base = data.frozen_slates(["BCT", "AR-Static", "AR-Gen"])
    ar = load_ar(data, args.device or "cuda")
    first, first_calls = sample_panel(ar, data.focal, data.test_hist, PANEL_SEED)
    print("Table 9B Batch 1 finished", flush=True)
    second, second_calls = sample_panel(ar, data.focal, data.test_hist, SECOND_DRAW_SEED)
    print("Table 9B Batch 2 finished", flush=True)
    records, exact, subpools = [], [], []
    for i, r in enumerate(data.focal.itertuples(index=False)):
        pool, cats = r.candidate_pool, data.cats
        bitsets = (draw_bitsets(pool, first[i]), draw_bitsets(pool, second[i]))
        for method, selector in SELECTORS.items():
            for batch, draws, counts in ((1, first[i], first_calls), (2, second[i], second_calls)):
                for m in DRAW_COUNTS:
                    slate = selector(pool, cats, draws[:m])
                    holdout = coverage_count(slate, cats, bitsets[2 - batch]) / DRAW_COUNTS[-1]
                    train_draws = bitsets[batch - 1] if m == DRAW_COUNTS[-1] else draw_bitsets(pool, draws[:m])
                    within = coverage_count(slate, cats, train_draws) / m
                    calls = int(counts[m][i])
                    records.append(data.record(
                        r, selection_id(method, batch, m), slate, checkpoint=paths.ar.stem,
                        rule=method, draw_batch=batch, draws=m, forward_passes=calls, forward_rows=calls * 16,
                        utility_in_sample=within, utility_out_of_sample=holdout,
                    ))
        if len(pool) < 40:
            raise ValueError("Table 9B exact check requires 40 frozen candidates per order")
        sub = pool[:40]
        subpools.append({**{key: getattr(r, key) for key in KEYS}, "candidate_pool": sub})
        optimum = exact_joint_coverage(sub, cats, first[i], k=5)
        greedy = ar_joint_coverage_select(sub, cats, first[i], k=5, max_swap_passes=0)
        shared_rule = ar_joint_coverage_select(sub, cats, first[i], k=5)
        if optimum.optimality_gap != 0:
            raise ValueError("nonzero exact-solver gap")
        for label, slate in (("exact", optimum.slate), ("greedy", greedy), ("greedy+swaps", shared_rule)):
            objective = coverage_count(slate, cats, bitsets[0])
            if objective > optimum.objective_count:
                raise ValueError("heuristic exceeded the exact certificate")
            exact.append(data.record(
                r, label, slate, checkpoint=paths.ar.stem, k=5,
                draw_batch=1, draws=256, objective_count=objective, exact_count=optimum.objective_count,
                upper_bound_count=optimum.upper_bound_count, solver_gap=optimum.optimality_gap,
                expected_covered_categories=objective / 256,
                out_of_sample_covered_categories=coverage_count(slate, cats, bitsets[1]) / 256,
                regret=(optimum.objective_count - objective) / 256,
            ))
    generated = pd.DataFrame(records).drop(columns=["latency_ms"])
    stored, checks = data.store_and_check(pd.concat([base, generated], ignore_index=True), "table9b")
    exact_stored, exact_checks = data.store_and_check(pd.DataFrame(exact), "table9b_exact", k=5,
                                                      exact_pool=pd.DataFrame(subpools))
    scored = data.score(stored)
    primary = scored.loc[scored["method"].isin({m for pair in CONTRASTS for m in pair})]
    contrasts = primary_contrasts(paired_metrics(primary))
    paths.tables.mkdir(parents=True, exist_ok=True)
    contrasts.to_csv(paths.table("table9b_stability_tost"), index=False)
    nested = []
    for (rule, m), grp in scored.loc[scored["draw_batch"].eq(1)].groupby(["rule", "draws"]):
        reference = primary.loc[primary["method"].eq(rule), [*ORDER_KEYS, *METRICS]]
        paired = grp.merge(reference, on=ORDER_KEYS, validate="one_to_one", suffixes=("", "_m256"))
        row = {"rule": rule, "draws": int(m), "n_orders": len(grp)}
        for metric in METRICS:
            values = paired[metric]
            row[metric] = float(values.groupby(paired["user_id"]).mean().mean())
            stats, _ = user_cluster_bootstrap(paired["user_id"], values - paired[f"{metric}_m256"])
            row.update({f"{metric}_vs_M256_{key}": value for key, value in stats.items()})
        nested.append(row)
    pd.DataFrame(nested).to_csv(paths.table("table9b_nested_sampling"), index=False)
    utility = []
    fields = ["utility_in_sample", "utility_out_of_sample"]
    for (rule, m), grp in stored.dropna(subset=["rule"]).groupby(["rule", "draws"]):
        avg = grp.groupby(["draw_batch", "user_id"])[fields].mean().groupby(level=0).mean()
        wide = grp.pivot(index=ORDER_KEYS, columns="draw_batch", values="utility_out_of_sample")
        stats, _ = user_cluster_bootstrap(wide.index.get_level_values("user_id"), wide[1] - wide[2])
        utility.append({"rule": rule, "draws": int(m), "n_orders": len(wide),
                        "B1_selected_B1_eval_in_sample": avg.loc[1, fields[0]],
                        "B2_selected_B2_eval_in_sample": avg.loc[2, fields[0]],
                        "B1_selected_B2_eval": avg.loc[1, fields[1]], "B2_selected_B1_eval": avg.loc[2, fields[1]],
                        **{f"crossfit_delta_{key}": value for key, value in stats.items()}})
    pd.DataFrame(utility).to_csv(paths.table("table9b_crossfit_utility"), index=False)
    evidence = {
        "dataset": paths.dataset, "seed": SEED, "n_orders": len(data.focal),
        "n_users": int(data.focal["user_id"].nunique()), "contrast_count": len(contrasts),
        "panel_key_source": paths.panel.name, "fixed_controls_source": paths.frozen.name,
        "draw_seeds": [PANEL_SEED, SECOND_DRAW_SEED], "nested_counts": list(DRAW_COUNTS),
        "batch_size_trajectories": 512, "rollout_cap": 16,
        "nested_sampling_csv": paths.table("table9b_nested_sampling").name,
        "crossfit_utility_csv": paths.table("table9b_crossfit_utility").name,
        "utility": "expected number of covered categories; assess each selection on the other full 256-draw batch",
        "inference": "equal-weight user clusters; 2000 paired percentile resamples, centered two-sided p; "
                     "Holm over the five contrasts per metric; t-TOST with strict 90% bootstrap CI gate",
        "exact_subpool": "first 40 by frozen pool rank, K=5; project full-pool Batch 1 draws "
                         "for optimization and Batch 2 for holdout evaluation (no subpool resampling)",
        "exact_max_solver_gap": float(exact_stored["solver_gap"].max()),
        "exact_c1_passed": all(v["passed"] for v in exact_checks.values()),
        "exact_results": exact_stored.groupby("method").agg(
            mean_expected_covered_categories=("expected_covered_categories", "mean"),
            mean_out_of_sample_covered_categories=("out_of_sample_covered_categories", "mean"),
            mean_regret=("regret", "mean"), max_regret=("regret", "max"),
            fraction_optimal=("regret", lambda s: float(s.eq(0).mean())),
        ).to_dict("index"),
        "appendix_c1": checks,
    }
    contrasts_path = paths.table("table9b_stability_tost", "json")
    json_write(contrasts_path, evidence | {"contrasts": contrasts.to_dict("records")})
    write_receipt(paths, args.mode, output_files(paths, args.mode), evidence)


def fig8(paths, args):
    data = StudyData(paths, calibration=True, panel=True)
    ar = load_ar(data, args.device or "cuda")
    bct, cal, report = load_bct(data, str(ar.device))
    if ar._use_bf16 != bct._use_amp():
        raise ValueError("BCT and AR must use the same autocast protocol")
    emb = bct.get_normalized_item_embeddings()
    bench, rows = Benchmark(ar.device, ar._use_bf16), []

    def add(panel, family, parameter, value, fn, models, ckpt, level):
        label = family if parameter == "reference" else f"{family} ({parameter}={value:g})"
        rows.extend(bench.generate(data, data.focal, label, fn, models, ckpt, level,
                                   panel=panel, family=family, parameter=parameter, value=value))

    def coverage(r, h, weight):
        probs = bct_probs(cal, bct_scores(bct, r, h), r)
        cats = np.array([data.cats[i] for i in r.candidate_pool])
        if weight == 1:
            return coverage_greedy_select(r.candidate_pool, probs, cats, k=K), []
        return weighted_coverage_select(r.candidate_pool, probs, cats, weight=weight, k=K), []

    def decode(r, h, *, beam=1, alpha=0.):
        return constrained_decode(ar, h, r.observed_items, r.candidate_pool, data.cats, beam=beam, alpha=alpha), []

    for w in WEIGHTS:
        add("8a", "MMR", "lambda", w, lambda r, h, _: (
            mmr_select(r.candidate_pool, bct_scores(bct, r, h), emb, k=K, lam=w), [],
        ), [bct], f"{paths.bct.stem}+mmr", "L2")
        add("8a", "Coverage-Greedy", "weight", w, lambda r, h, _: coverage(r, h, w),
            [bct], f"{paths.bct.stem}+iso", "L3")
    for alpha in ALPHAS:
        add("8a", BASE_AR, "alpha", alpha, lambda r, h, _: decode(r, h, alpha=alpha), [ar], paths.ar.stem, "L4")
    for beam in BEAMS:
        add("8b", BASE_AR, "beam", beam, lambda r, h, _: decode(r, h, beam=beam), [ar], paths.ar.stem, "L4")
    for m in DRAW_COUNTS:
        def joint(r, h, i):
            draws = ar.sample_missing_sets_batch(
                [h], [r.observed_items], [r.candidate_pool], n_samples=m, max_steps=16,
                seed=PANEL_SEED + i, batch_size=16,
            )[0]
            return ar_joint_coverage_select(r.candidate_pool, data.cats, draws, k=K), []
        add("8b", "AR-Joint-Coverage", "M", m, joint, [ar], paths.ar.stem, "L4")
    add("8b", "Coverage-Greedy", "reference", 1., lambda r, h, _: coverage(r, h, 1.),
        [bct], f"{paths.bct.stem}+iso", "L3")
    add("8b", "BCT", "reference", 1., lambda r, h, _: (
        r.candidate_pool[np.argsort(-bct_scores(bct, r, h), kind="stable")[:K]].tolist(), [],
    ), [bct], paths.bct.stem, "L1")
    stored, checks = data.store_and_check(pd.DataFrame(rows), "fig8")
    summary = summarize_benchmark(data.score(stored)).assign(**bench.protocol)
    for (panel, family), g in summary.groupby(["panel", "family"], sort=False):
        idx = g.sort_values("value").index
        # Keep sweeps in numeric parameter order for the rendered lines.
        summary.loc[idx, "sweep_order"] = np.arange(len(idx))
    summary = summary.sort_values(["panel", "family", "sweep_order"], kind="stable").drop(columns="sweep_order")
    paths.figs.mkdir(parents=True, exist_ok=True)
    summary.to_csv(paths.figure("fig8_frontiers", "csv"), index=False)
    plot_frontiers(summary, paths.figure("fig8_frontiers"))
    write_receipt(paths, args.mode, output_files(paths, args.mode), {
        "appendix_c1": checks, "calibration": report, "benchmark": bench.protocol,
        "timing": "synchronized end-to-end, after 3 warmups per arm; one order per API call, "
                  "up to 16 within-order simultaneous draws",
        "draw_seed": "PANEL_SEED + sorted cohort position; reset across M for nested prefixes",
    })


def fig9(paths, args):
    verify_receipts(paths, "table9b_tost", "all")
    data = StudyData(paths, history=False, panel=True)
    lift = TrainingLift(
        read_orders(paths, ("train",)), data.cats, {i for obs in data.focal["observed_items"] for i in obs},
        min_support=5, laplace=1.,
    )
    scores = [lift.score(r.observed_items, r.candidate_pool) for r in data.focal.itertuples(index=False)]
    strata = data.focal[KEYS].copy()
    strata["lift_group"] = assign_lift_deciles(scores, list(strata[ORDER_KEYS].itertuples(index=False, name=None)))
    strata["training_log_lift"] = [s.log_lift for s in scores]
    strata["lift_order"] = [s.order for s in scores]
    strata["supported_queries"] = [s.supported_queries for s in scores]
    strata.to_parquet(paths.stored("fig9_lift_scores"), index=False)
    strata = pd.read_parquet(paths.stored("fig9_lift_scores"))
    # Scoring starts only after the outcome-free groups have been persisted.
    shared = pd.read_parquet(paths.stored("table9b"), filters=[
        ("method", "in", ["AR-Gen", "AR-Joint-Coverage", "AR-Marginal-Coverage"]),
    ])
    frozen = data.frozen_slates(["Coverage-Greedy", "Pairwise-Greedy"])
    stored, checks = data.store_and_check(pd.concat([shared, frozen], ignore_index=True), "fig9")
    paired = paired_metrics(data.score(stored))
    groups = strata.set_index(ORDER_KEYS)["lift_group"].reindex(paired.index)
    if groups.isna().any() or set(paired["CatCov@10"].columns) != {m for pair in DEPENDENCE_CONTRASTS for m in pair}:
        raise ValueError("Fig. 9 needs every method on the same Panel B cohort")
    rows = []
    for a, b in DEPENDENCE_CONTRASTS:
        for group in GROUPS:
            effects = (paired["CatCov@10"][a] - paired["CatCov@10"][b]).loc[groups.eq(group)]
            stats = dict(mean=np.nan, ci95_low=np.nan, ci95_high=np.nan, n_users=0)
            if len(effects):
                stats, _ = user_cluster_bootstrap(effects.index.get_level_values("user_id"), effects)
            rows.append(dict(contrast=f"{a} - {b}", lift_group=group, axis_label=LIFT_LABEL, n_orders=len(effects),
                             n_resamples=N_BOOTSTRAP, **stats))
    frame = pd.DataFrame(rows)
    paths.figs.mkdir(parents=True, exist_ok=True)
    frame.to_csv(paths.figure("fig9_dependence", "csv"), index=False)
    plot_dependence(frame, paths.figure("fig9_dependence"))
    write_receipt(paths, args.mode, output_files(paths, args.mode), {
        "appendix_c1": checks, "train_baskets": len(lift.baskets), "minimum_support": 5, "laplace": 1.0,
        "groups": strata["lift_group"].value_counts().to_dict(), "lift_orders": strata["lift_order"].value_counts().to_dict(),
        "lift_definition": "mean log[P(C|A,B)/P(C)]; back off to P(C|A)/P(C) if no pair has "
                           "support; C is a pool category not represented in O",
        "interpretation": "Training co-occurrence lift, not Proposition 2 conditional dependence",
        "population": "exact Panel B cohort so all three paired curves share the same stratum membership",
    })


def main(args):
    paths = Paths(args.dataset)
    if args.dataset == "complete_journey" and args.mode == "table9a_eval":
        raise ValueError("Table 9A retraining/evaluation is pre-specified for IC and OR2")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    {
        "train_ablations": train, "table9a_eval": table9a, "table9b_tost": table9b,
        "fig8_frontiers": fig8, "fig9_dependence": fig9,
    }[args.mode](paths, args)


if __name__ == "__main__":
    main(CLI)
