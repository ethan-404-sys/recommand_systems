#!/usr/bin/env python3
"""CPU-only Proposition 2 probe on canonical TIFU-KNN pool scores."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from threadpoolctl import threadpool_limits

from slate_basket.analysis import guidebook_h1h2 as g
from slate_basket.calibration.isotonic import HitProbabilityCalibrator
from slate_basket.data.splits import verify_no_leakage
from slate_basket.data.statistics import build_user_item_history, load_training_statistics
from slate_basket.models.l0_frequency.tifu_knn import TIFUKNNRecommender
from slate_basket.models.l3_rerank.coverage_greedy import coverage_greedy_select

ROOT = Path(__file__).resolve().parents[1]
N, K, BATCH = 200, 10, 128
TIFU = "TIFU-KNN"
UNCAL = "TIFU-CG (uncalibrated m-formula)"
ISO_TIFU = "TIFU-CG (isotonic, tifu_tie)"
ISO_POOL = "TIFU-CG (isotonic, pool_tie)"
ARMS = (TIFU, UNCAL, ISO_TIFU, ISO_POOL)
PREFIX = "Pool-prefix@10"
REFERENCES = (TIFU, "BCT", "Coverage-Greedy", PREFIX)
TEST_METHODS = (*REFERENCES, *ARMS[1:])
CONTRASTS = tuple((m, ref) for m in ARMS[1:] for ref in REFERENCES) + (
    (ISO_TIFU, ISO_POOL), (ISO_TIFU, UNCAL),
)
METRICS = {
    "Recall@10": ("all", "recall"),
    "CatCov@10": ("all", "catcov"),
    "CoveredCategories@10": ("all", "covered_categories"),
    "Hits@10": ("all", "hits"),
    "Explore-Recall@10": ("new_explore", "recall"),
}
CANDIDATE_SETS = {"L0-L3": g.L03, "L0-L4": g.L04, "All 18": g.FORMAL}
ADDITIONS = {"baseline": (), "uncalibrated_only": (UNCAL,), "isotonic_tifu_tie_only": (ISO_TIFU,),
             "both": (UNCAL, ISO_TIFU)}
COHORTS = {"val_selection": "val", "test": "test"}
HISTORIES = {"val_calibration": "train-only", "val_selection": "train-only", "test": "train+val"}
PROBABILITY_MAPS = ("uncalibrated_m_formula", "isotonic")
SLATE_COLS = [*g.KEYS, "method", "k", "slate", "dataset", "seed", "pool_id"]


def destinations(root, dataset):
    tables = root / "outputs/tables" / dataset
    return {
        "slates": root / "outputs/slates" / dataset / "probes" / f"slates_tifu_cg_{dataset}.parquet",
        "metrics": tables / f"probe_tifu_cg_{dataset}.csv",
        "table7": tables / f"probe_tifu_cg_table7_{dataset}.csv",
        "summary": tables / f"probe_tifu_cg_summary_{dataset}.json",
    }


def load_cohorts(root, dataset, cats):
    proc = g.proc_path(root, dataset)
    users = pd.read_parquet(proc / "users.parquet", columns=["user_id", "val_role"])
    orders = g.read_orders(proc)
    order_keys = ["split", "user_id", "order_id", "order_seq"]
    test_keys = pd.read_parquet(proc / "orders.parquet", columns=order_keys,
                                filters=[("split", "==", "test")])
    verify_no_leakage(pd.concat([orders[order_keys], test_keys], ignore_index=True), users)
    masks = proc / "masks.parquet"
    val = g.parquet_rows(masks, split="val", masks=[g.MAIN]).merge(
        users, on="user_id", validate="many_to_one", how="left")
    test = g.parquet_rows(masks, split="test", masks=[g.MAIN]).assign(val_role=None)
    if val["val_role"].isna().any() or set(test["user_id"]) != set(users["user_id"]):
        raise ValueError("Unknown validation roles or incomplete test cohort")
    cohorts = {}
    for name, focal, legal in (
        ("val_calibration", val.loc[val["val_role"].eq("calibration")], orders.loc[orders["split"].eq("val")]),
        ("val_selection", val.loc[val["val_role"].eq("selection")], orders.loc[orders["split"].eq("val")]),
        ("test", test, test_keys),
    ):
        keys = ["split", "user_id", "order_id"]
        if (focal.empty or not focal["user_id"].is_unique
                or not pd.MultiIndex.from_frame(focal[keys]).isin(pd.MultiIndex.from_frame(legal[keys])).all()):
            raise ValueError(f"{name}: invalid native order keys")
        # Frozen pools only. A missing key must never trigger a rebuilt or target-injected pool.
        focal = g.attach_pools(focal.sort_values(g.KEYS).reset_index(drop=True), g.pool_path(root, dataset))
        for row in focal.itertuples(index=False):
            obs, target, pool = (set(items) for items in
                                 (row.observed_items, row.target_items, row.candidate_pool))
            if (not obs or not target or obs & target or obs & pool
                    or len(obs) != row.n_observed or len(obs) != len(row.observed_items)
                    or len(target) != row.n_target or len(target) != len(row.target_items)
                    or len(pool) != N or len(row.candidate_pool) != N or not (obs | target | pool) <= cats.keys()):
                raise ValueError(f"{name}: invalid mask or pool for {row.order_id}")
        cohorts[name] = focal
    if not set(cohorts["val_calibration"]["user_id"]).isdisjoint(cohorts["val_selection"]["user_id"]):
        raise ValueError("Calibration and selection users overlap")
    return orders, cohorts


def fit_scoring_bank(orders, stats, *, test):
    allowed = ("train", "val") if test else ("train",)
    bank = TIFUKNNRecommender(stats, stats.n_items, k_neighbors=100)
    bank.fit(orders.loc[orders["split"].isin(allowed)].sort_values(["user_id", "order_seq"]))
    return bank


def fit_train_m(orders):
    """Reuse the audit's conditional-mean estimator with train-only half-mask counts."""
    sizes = orders.loc[orders["split"].eq("train"), "items"].str.len().to_numpy(dtype=int)
    sizes = sizes[sizes >= 2]
    if not len(sizes):
        raise ValueError("No eligible training baskets to estimate expected target size")
    targets = sizes // 2  # half_basket_main: hiding floor(0.5 * |B|) leaves the remaining items observed
    estimator = HitProbabilityCalibrator()
    estimator.fit_expected_m(sizes - targets, targets)
    return estimator, len(sizes)


def expected_m(rows, estimator):
    return np.fromiter(map(estimator.get_expected_m, rows["n_observed"]), dtype=np.float64, count=len(rows))


def candidate_labels(rows):
    labels = np.empty((len(rows), N), dtype=bool)
    for i, row in enumerate(rows.itertuples(index=False)):
        target = set(row.target_items)
        labels[i] = [item in target for item in row.candidate_pool]
    return labels


def m_probabilities(centered_scores, m_hat, log_tau):
    """Exact m-formula on row-centered scores; no tie-breaking perturbation."""
    q = np.exp(centered_scores * np.exp(-log_tau))
    q /= q.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore"):
        return -np.expm1(m_hat[:, None] * np.log1p(-q))


def score_batches(rows, bank):
    for start in range(0, len(rows), BATCH):
        batch = rows.iloc[start:start + BATCH]
        scores, latency = bank.score_pools_batch(batch["user_id"].tolist(), batch["observed_items"].tolist(),
                                                  batch["candidate_pool"].tolist(), batch_size=BATCH)
        raw = np.stack(scores)
        if raw.shape != (len(batch), N) or not np.isfinite(raw).all():
            raise ValueError("Invalid TIFU scores or missing candidate alignment")
        yield batch, raw, latency


def fit_probability_mapping(cal, bank, estimator):
    g.require_metadata(cal, split="val", val_role="calibration", mask_id=g.MAIN)
    if cal.empty or not cal["user_id"].is_unique:
        raise ValueError("Probability fit requires unique calibration orders only")
    raw = np.concatenate([scores for _, scores, _ in score_batches(cal, bank)]).astype(np.float64)
    centered = raw - raw.max(axis=1, keepdims=True)
    del raw
    m_hat, labels = expected_m(cal, estimator), candidate_labels(cal)

    def brier(log_tau):
        error = m_probabilities(centered, m_hat, log_tau) - labels
        return float(np.square(error, out=error).mean())

    # Search in log-temperature, from effectively winner-only to nearly uniform.
    # Refine every strict grid basin; the mixture of orders need not be unimodal.
    gaps = -centered[centered < 0.0]
    if gaps.size:
        grid = np.linspace(np.log(gaps.min() / 50), np.log(gaps.max() * 1e4), 25)
    else:
        grid = np.array([0.0])
    del gaps
    loss = np.array([brier(t) for t in grid])
    best = int(np.argmin(loss))
    log_tau, fit_brier = float(grid[best]), float(loss[best])
    for j in range(1, len(grid) - 1):
        if loss[j] <= min(loss[j - 1], loss[j + 1]) and loss[j] < max(loss[j - 1], loss[j + 1]):
            opt = minimize_scalar(brier, method="bounded", bounds=(grid[j - 1], grid[j + 1]),
                                  options={"xatol": 1e-4})
            if not opt.success:
                raise ValueError(f"Temperature search failed: {opt.message}")
            if opt.fun < fit_brier:
                log_tau, fit_brier = float(opt.x), float(opt.fun)

    raw_p = m_probabilities(centered, m_hat, log_tau)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-7, y_max=1.0 - 1e-7)
    iso.fit(raw_p.ravel(), labels.ravel())
    return log_tau, iso, {
        "tau": float(np.exp(log_tau)), "temperature_search_tau_bounds": np.exp(grid[[0, -1]]).tolist(),
        "temperature_at_search_boundary": len(grid) > 1 and log_tau in (grid[0], grid[-1]),
        "calibration_uncalibrated_brier": fit_brier, "n_calibration_candidates": int(labels.size),
    }


class Reliability:
    """Candidate-weighted Brier and 10 equal-width ECE bins, accumulated out of sample."""

    def __init__(self):
        self.edges = np.linspace(0, 1, 11)
        self.count = np.zeros(10, dtype=np.int64)
        self.pred = np.zeros(10)
        self.hits = np.zeros(10)
        self.sse = 0.0

    def update(self, probs, labels):
        p, y = probs.ravel(), labels.ravel()
        if p.shape != y.shape or not ((p >= 0) & (p <= 1)).all():
            raise ValueError("Invalid out-of-sample candidate probabilities")
        bins = np.minimum(np.searchsorted(self.edges, p, side="right") - 1, 9)
        self.count += np.bincount(bins, minlength=10)
        self.pred += np.bincount(bins, weights=p, minlength=10)
        self.hits += np.bincount(bins, weights=y, minlength=10)
        self.sse += float(np.square(p - y).sum())

    def report(self):
        n = int(self.count.sum())
        if not n:
            raise ValueError("No reliability candidates")
        return dict(n_candidates=n, brier=self.sse / n, ece=float(np.abs(self.pred - self.hits).sum() / n),
                    bins=[dict(lo=float(self.edges[i]), hi=float(self.edges[i + 1]), n=int(c),
                               mean_p=float(self.pred[i] / c) if c else None,
                               hit_rate=float(self.hits[i] / c) if c else None)
                          for i, c in enumerate(self.count)])


def matched_slates(pool, raw, p_uncal, p_iso, cats, popularity, k=K):
    # np.argmax in Coverage-Greedy takes the first exact gain maximum. Pre-ordering
    # is a lexicographic tie-break at every step, without changing p or strict gains.
    rank = np.lexsort((pool, -popularity[pool], -raw))
    ranked_pool, ranked_cats = pool[rank], cats[rank]
    return {
        TIFU: ranked_pool[:k].tolist(),
        UNCAL: coverage_greedy_select(ranked_pool, p_uncal[rank], ranked_cats, k=k),
        ISO_TIFU: coverage_greedy_select(ranked_pool, p_iso[rank], ranked_cats, k=k),
        ISO_POOL: coverage_greedy_select(pool, p_iso, cats, k=k),
    }


def generate_slates(focal, bank, m_estimator, log_tau, iso, cats, dataset, seed):
    reliability = {key: Reliability() for key in PROBABILITY_MAPS}
    plans, latencies = {name: [] for name in ARMS}, {name: [] for name in ARMS}
    category_array = np.array([cats[i] for i in range(bank.n_items)], dtype=np.int64)
    for batch, raw, score_latency in score_batches(focal, bank):
        start = time.perf_counter()
        centered = raw.astype(np.float64) - raw.max(axis=1, keepdims=True)
        p_uncal = m_probabilities(centered, expected_m(batch, m_estimator), log_tau)
        p_iso = iso.predict(p_uncal.ravel()).reshape(p_uncal.shape)
        pools = np.stack(batch["candidate_pool"])
        pool_cats = category_array[pools]
        for pool, s, u, p, c in zip(pools, raw, p_uncal, p_iso, pool_cats, strict=True):
            for method, slate in matched_slates(pool, s, u, p, c, bank.stats.item_order_counts).items():
                plans[method].append(slate)
        total_ms = (time.perf_counter() - start) * 1000 / len(batch)
        for method in ARMS:
            latencies[method].extend(score_latency if method == TIFU else [x + total_ms for x in score_latency])
        labels = candidate_labels(batch)
        for key, probs in zip(PROBABILITY_MAPS, (p_uncal, p_iso), strict=True):
            reliability[key].update(probs, labels)
    stored = pd.concat([
        focal[[*g.KEYS, "val_role", "pool_id"]].assign(
            dataset=dataset, method=method, level="L0" if method == TIFU else "L3", seed=seed,
            k=K, checkpoint="tifu_knn", slate=plans[method], forward_passes=1,
            latency_ms=latencies[method])
        for method in ARMS
    ], ignore_index=True)
    return stored, {key: value.report() for key, value in reliability.items()}


def read_formal(root, dataset, seed, focal, methods, *, selection):
    folder = root / "outputs/slates" / dataset
    split = "val" if selection else "test"
    l04 = [m for m in methods if m in g.L04]
    l5 = [m for m in methods if m in g.L5]
    parts = []
    if l04:
        path = g.base_path(root, dataset)
        base = g.parquet_rows(path, split=split, masks=[g.MAIN], methods=l04, columns=SLATE_COLS)
        parts.append(base.loc[base["user_id"].isin(focal["user_id"])] if selection else base)
    if l5:
        if selection:
            path = folder / "step8" / f"slates_l5_selection_{dataset}.parquet"
            # Read the whole artifact: filtering on val would hide mislabeled rows.
            stored = pd.read_parquet(path, columns=[*SLATE_COLS, "val_role"])
            g.check_slate_cohort(stored, focal, g.L5, selection=True)
            sidecar = path.with_name(f"pools_l5_selection_{dataset}.parquet")
            frozen = pd.read_parquet(sidecar).set_index(g.KEYS, verify_integrity=True)
            native = focal.set_index(g.KEYS, verify_integrity=True)
            if (len(frozen) != len(native) or not frozen.index.isin(native.index).all()
                    or not frozen["pool_id"].eq(g.POOL).all()
                    or any(not np.array_equal(a, b) for a, b in zip(
                        frozen["candidate_pool"], native.loc[frozen.index, "candidate_pool"], strict=True))):
                raise ValueError("Step 8 L5 selection does not use the same frozen validation pools")
            parts.append(stored.loc[stored["method"].isin(l5)])
        else:
            paths = (["slates_phase4_l5_qwen1p5b_full108k.parquet"] if dataset == "instacart" else [
                f"slates_l5_{tag}qwen1p5b_full_{g.POOL}_seed{seed}.parquet" for tag in ("", "covrl_")
            ])
            parts.extend(g.parquet_rows(folder / path, split=split, masks=[g.MAIN], methods=l5, columns=SLATE_COLS)
                         for path in paths)
    slates = pd.concat(parts, ignore_index=True)
    g.require_metadata(slates, dataset=dataset, seed=seed, pool_id=g.POOL)
    g.check_slate_cohort(slates, focal, methods, selection=selection)
    return slates


def canonical_overlap(generated, canonical, focal):
    index = g.index_of(focal)
    arrays = [rows.loc[rows["method"].eq(TIFU)].set_index(g.KEYS, verify_integrity=True).loc[index, "slate"]
              for rows in (generated, canonical)]
    ordered, shared = 0, 0
    for actual, expected in zip(*arrays, strict=True):
        if len(actual) != K or len(expected) < K:
            raise ValueError("Canonical TIFU overlap requires complete top-10 slates")
        ordered += np.array_equal(actual, expected[:K])
        shared += len(set(actual).intersection(expected[:K]))
    n = len(index)
    report = dict(n_orders=n, exact_ordered_matches=int(ordered), exact_ordered_rate=float(ordered / n),
                  mean_top10_item_overlap=float(shared / (K * n)))
    if ordered != n:
        raise ValueError(f"Canonical TIFU-KNN did not reproduce by order: {report}")
    return report


def pool_prefix(root, dataset, seed, focal):
    path = root / "outputs/slates" / dataset / "sec6" / f"slates_pool_prefix_{dataset}.parquet"
    rows = g.parquet_rows(path, split="test", masks=[g.MAIN], methods=[PREFIX], columns=SLATE_COLS)
    g.require_metadata(rows, dataset=dataset, seed=seed, pool_id=g.POOL)
    g.check_slate_cohort(rows, focal, [PREFIX])
    aligned = rows.set_index(g.KEYS).loc[g.index_of(focal), "slate"]
    if any(not np.array_equal(slate[:K], pool[:K]) for slate, pool in
           zip(aligned, focal["candidate_pool"], strict=True)):
        raise ValueError("Stored Pool-prefix@10 differs from the native pool sequence")
    return rows, str(path.relative_to(root))


def select_table7(val_scored, n_selection):
    rows = []
    for label, originals in CANDIDATE_SETS.items():
        scores = {metric: g.matrix(val_scored, metric, (*originals, UNCAL, ISO_TIFU)).mean()
                  for metric in ("recall", "catcov")}
        baseline = {metric: means[list(originals)].idxmax() for metric, means in scores.items()}
        for case, added in ADDITIONS.items():
            methods = [*originals, *added]
            result = dict(candidate_set=label, expansion=case, n_methods=len(methods), val_role="selection",
                          n_selection_orders=n_selection)
            for metric, means in scores.items():
                chosen = means[methods].idxmax()
                result.update({f"chosen_by_val_{metric}": chosen, f"baseline_val_{metric}": baseline[metric],
                               f"changed_vs_baseline_{metric}": chosen != baseline[metric],
                               f"winning_val_{metric}": float(means[chosen])})
            result["selection_disagrees"] = result["chosen_by_val_catcov"] != result["chosen_by_val_recall"]
            rows.append(result)
    return pd.DataFrame(rows)


def test_inference(scored, users, *, n_resamples=g.N_BOOT):
    """Shared paired draws; Explore-Recall is conditional on a nonempty novel target set."""
    rows = []
    for stratum in ("all", "new_explore"):
        fields = [(metric, field) for metric, (s, field) in METRICS.items() if s == stratum]
        values = np.concatenate([g.matrix(scored, field, TEST_METHODS, stratum=stratum).to_numpy()
                                 for _, field in fields], axis=1)
        valid = np.isfinite(values)
        if np.isinf(values).any() or not (valid == valid[:, :1]).all():
            raise ValueError(f"Unpaired metric eligibility for {stratum}")
        keep = valid[:, 0]
        if stratum == "all" and not keep.all():
            raise ValueError("Incomplete test cohort")
        if keep.any():
            point, draws, n_users = g.user_bootstrap(values[keep], np.asarray(users)[keep], n_resamples)
        else:
            point, draws, n_users = np.full(values.shape[1], np.nan), np.empty((0, values.shape[1])), 0
        for offset, (metric, _) in enumerate(fields):
            common = dict(cohort="test", metric=metric, n_users=n_users, n_orders=int(keep.sum()),
                          n_resamples=n_resamples, inference=g.BOOT)
            cols = {m: offset * len(TEST_METHODS) + i for i, m in enumerate(TEST_METHODS)}
            for method, i in cols.items():
                rows.append(dict(**common, kind="method", method=method, **g.interval(point[i], draws[:, i])))
            pairs = []
            for method, reference in CONTRASTS:
                i, j = cols[method], cols[reference]
                pairs.append(dict(**common, kind="contrast", method=method, reference=reference,
                                  family=f"probe_contrasts_{metric}",
                                  **g.interval(point[i] - point[j], draws[:, i] - draws[:, j], test=True)))
            g.adjust_rows(pairs)
            rows.extend(pairs)
    return rows


def run(root, dataset, seed):
    paths = destinations(root, dataset)
    proc = g.proc_path(root, dataset)
    cats = pd.read_parquet(proc / "items.parquet", columns=["item_idx", "category_id"]).set_index(
        "item_idx", verify_integrity=True)["category_id"].to_dict()
    stats = load_training_statistics(proc)
    if len(cats) != stats.n_items or set(cats) != set(range(stats.n_items)):
        raise ValueError("Training statistics and catalog disagree")
    orders, cohorts = load_cohorts(root, dataset, cats)
    cal, selection, test = (cohorts[key] for key in ("val_calibration", *COHORTS))
    m_estimator, n_train = fit_train_m(orders)
    # Fit and freeze the probability map before creating the test-history scorer.
    bank = fit_scoring_bank(orders, stats, test=False)
    print(f"{dataset}: fitting temperature and isotonic on {len(cal):,} calibration orders", flush=True)
    log_tau, iso, fit = fit_probability_mapping(cal, bank, m_estimator)
    print(f"{dataset}: generating {len(selection):,} selection orders", flush=True)
    val_rows, val_reliability = generate_slates(selection, bank, m_estimator, log_tau, iso, cats, dataset, seed)
    del bank
    bank = fit_scoring_bank(orders, stats, test=True)
    print(f"{dataset}: generating {len(test):,} test orders", flush=True)
    test_rows, test_reliability = generate_slates(test, bank, m_estimator, log_tau, iso, cats, dataset, seed)
    del bank
    histories = build_user_item_history(orders, include_val=True)
    targets = g.target_sets(test, histories, stats)
    del histories, orders

    # All slate metrics are evaluated on the published lists, with exact focal-key C.1 gates.
    g.write_artifact(paths["slates"], pd.concat([val_rows, test_rows], ignore_index=True))
    del val_rows, test_rows
    stored = pd.read_parquet(paths["slates"])
    val_rows, test_rows = (stored.loc[stored["split"].eq(split)] for split in COHORTS.values())
    g.require_metadata(stored, dataset=dataset, seed=seed, pool_id=g.POOL, mask_id=g.MAIN, k=K)
    g.require_metadata(val_rows, val_role="selection")
    if len(stored) != len(val_rows) + len(test_rows) or test_rows["val_role"].notna().any():
        raise ValueError("Unexpected stored split or validation role")
    c1 = {name: g.validate_slates(rows, focal, ARMS)
          for name, rows, focal in (("val_selection", val_rows, selection), ("test", test_rows, test))}
    val_formal = read_formal(root, dataset, seed, selection, g.FORMAL, selection=True)
    g.validate_slates(val_formal, selection, g.FORMAL)
    overlap = {"val_selection": canonical_overlap(val_rows, val_formal, selection)}
    val_scored = g.score_slates(pd.concat([val_formal.loc[val_formal["method"].ne(TIFU)], val_rows],
                                        ignore_index=True), selection, g.target_sets(selection), cats)
    table7 = select_table7(val_scored, len(selection))
    val_metrics = [
        dict(cohort="val_selection", kind="method", method=method, metric=label,
             n_users=len(selection), n_orders=len(selection), estimate=estimate)
        for label, field in (("Recall@10", "recall"), ("CatCov@10", "catcov"))
        for method, estimate in g.matrix(val_scored, field, methods=ARMS).mean().items()
    ]
    del val_formal, val_scored

    chosen_columns = ["chosen_by_val_catcov", "chosen_by_val_recall"]
    needed = set(table7[chosen_columns].to_numpy().ravel()) | set(REFERENCES)
    formal_test = tuple(m for m in g.FORMAL if m in needed)
    canonical = read_formal(root, dataset, seed, test, formal_test, selection=False)
    g.validate_slates(canonical, test, formal_test)
    overlap["test"] = canonical_overlap(test_rows, canonical, test)
    prefix, prefix_source = pool_prefix(root, dataset, seed, test)
    g.validate_slates(prefix, test, [PREFIX])
    comparison = pd.concat([canonical.loc[canonical["method"].ne(TIFU)], test_rows, prefix], ignore_index=True)
    scored = g.score_slates(comparison, test, {key: targets[key] for key in ("all", "new_explore")}, cats)
    for criterion in ("catcov", "recall"):
        for metric in ("catcov", "recall"):
            means = g.matrix(scored, metric, methods=tuple(dict.fromkeys(table7[f"chosen_by_val_{criterion}"]))).mean()
            table7[f"test_{metric}_of_{criterion}_selected"] = table7[f"chosen_by_val_{criterion}"].map(means)
    table7.insert(0, "dataset", dataset)
    table7.insert(1, "seed", seed)
    rows = val_metrics + test_inference(scored, test["user_id"])
    reliability = {"val_selection": val_reliability, "test": test_reliability}
    for name, reports in reliability.items():
        for method, info in reports.items():
            for metric in ("brier", "ece"):
                rows.append(dict(cohort=name, kind="reliability", method=method, metric=metric.upper(),
                                 estimate=info[metric], n_candidates=info["n_candidates"]))
    metrics = pd.DataFrame(rows).assign(dataset=dataset, seed=seed)
    g.write_artifact(paths["metrics"], metrics)
    g.write_artifact(paths["table7"], table7)
    g.write_artifact(paths["summary"], {
        "dataset": dataset, "seed": seed, "mask_id": g.MAIN, "pool_id": g.POOL, "pool_size": N, "k": K,
        "n_resamples": g.N_BOOT, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "n_orders": {name: len(rows) for name, rows in cohorts.items()},
        "history": HISTORIES,
        "calibration": dict(fit, split="val", val_role="calibration", m_source="train",
                            n_train_half_baskets=n_train, global_expected_m=m_estimator.global_expected_m,
                            expected_m_by_obs_len=m_estimator.expected_m_by_obs_len),
        "tie_breaking": {UNCAL: "raw score, training popularity, item id", ISO_TIFU: "same as uncalibrated",
                         ISO_POOL: "frozen pool order"},
        "latency_note": "TIFU latency is scoring only; CG latency also includes shared generation of all four arms",
        "canonical_tifu_overlap": overlap, "appendix_c1": c1, "pool_prefix_source": prefix_source,
        "reliability": reliability,
        "explore_recall_scope": "test orders with at least one target absent from the user's train+val history",
        "artifacts": {name: stamp(root, paths[name], count) for name, count in
                      (("slates", len(stored)), ("metrics", len(metrics)), ("table7", len(table7)))},
    })


def stamp(root, path, count):
    stat = path.stat()
    return dict(path=str(path.relative_to(root)), size=stat.st_size, mtime_ns=stat.st_mtime_ns, rows=count)


def verify(root, dataset, seed):
    """Check the run receipt and artifact shapes without rescoring or loading slate rows."""
    import pyarrow.parquet as pq

    paths = destinations(root, dataset)
    receipt = json.loads(paths["summary"].read_text(encoding="utf-8"))
    for key, value in dict(dataset=dataset, seed=seed, k=K, pool_id=g.POOL, mask_id=g.MAIN,
                           pool_size=N, n_resamples=g.N_BOOT).items():
        if receipt[key] != value:
            raise ValueError(f"{dataset}: invalid receipt {key}")
    n = receipt["n_orders"]
    fit = receipt["calibration"]
    if (set(n) != set(HISTORIES) or min(n.values()) <= 0 or receipt["history"] != HISTORIES
            or (fit["split"], fit["val_role"], fit["m_source"]) != ("val", "calibration", "train")
            or fit["n_calibration_candidates"] != n["val_calibration"] * N
            or not np.isfinite(fit["tau"]) or fit["tau"] <= 0):
        raise ValueError("Invalid calibration provenance")
    for name in COHORTS:
        c1 = receipt["appendix_c1"][name]
        overlap = receipt["canonical_tifu_overlap"][name]
        reports = receipt["reliability"][name]
        if (set(c1) != set(ARMS) or not all(r["passed"] and r["n_slates"] == n[name] for r in c1.values())
                or overlap["n_orders"] != n[name] or overlap["exact_ordered_matches"] != n[name]
                or overlap["exact_ordered_rate"] != 1 or overlap["mean_top10_item_overlap"] != 1
                or set(reports) != set(PROBABILITY_MAPS)
                or any(r["n_candidates"] != n[name] * N or not (0 <= r["brier"] <= 1 and 0 <= r["ece"] <= 1)
                       for r in reports.values())):
            raise ValueError(f"{dataset}: invalid {name} C.1, canonical overlap, or reliability receipt")
    expected_names = {"slates", "metrics", "table7"}
    if set(receipt["artifacts"]) != expected_names:
        raise ValueError("Missing or extra artifacts in receipt")
    for name, record in receipt["artifacts"].items():
        if stamp(root, paths[name], record["rows"]) != record:
            raise ValueError(f"{paths[name]} does not match its receipt")
    counts = {
        "slates": len(ARMS) * sum(n[x] for x in COHORTS),
        "metrics": (len(METRICS) * (len(TEST_METHODS) + len(CONTRASTS)) + 2 * len(ARMS)
                    + 2 * len(COHORTS) * len(PROBABILITY_MAPS)),
        "table7": len(CANDIDATE_SETS) * len(ADDITIONS),
    }
    parquet = pq.ParquetFile(paths["slates"])
    if not set([*SLATE_COLS, "val_role"]) <= set(parquet.schema_arrow.names):
        raise ValueError("Missing stored slate columns")
    actual = {"slates": parquet.metadata.num_rows}
    for name in ("metrics", "table7"):
        frame = pd.read_csv(paths[name])
        g.require_metadata(frame, dataset=dataset, seed=seed)
        actual[name] = len(frame)
        if name == "metrics":
            test = frame.loc[frame["cohort"].eq("test") & frame["kind"].isin(("method", "contrast"))]
            defined = ~frame["metric"].eq("Explore-Recall@10") | frame["n_orders"].gt(0)
            if (not test["n_resamples"].eq(g.N_BOOT).all()
                    or not np.isfinite(frame.loc[defined, "estimate"]).all()
                    or not np.isfinite(test.loc[test["n_orders"].gt(0), ["ci_low", "ci_high"]]).all().all()):
                raise ValueError("Missing or invalid metric estimates")
        else:
            keys = list(zip(frame["candidate_set"], frame["expansion"], strict=True))
            expected = {(name, case) for name in CANDIDATE_SETS for case in ADDITIONS}
            numbers = [c for c in frame if c.startswith(("test_", "winning_val_"))]
            if (set(keys) != expected or len(numbers) != 6
                    or not np.isfinite(frame[numbers]).all().all()
                    or not frame["val_role"].eq("selection").all()
                    or not frame["n_selection_orders"].eq(n["val_selection"]).all()):
                raise ValueError("Missing or invalid Table 7 scenarios")
    if actual != counts or any(receipt["artifacts"][name]["rows"] != count for name, count in counts.items()):
        raise ValueError(f"Unexpected artifact row counts: {actual} != {counts}")
    print(f"TIFU_CG_VERIFY_PASSED dataset={dataset} seed={seed} orders={n}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("all", *g.DATASETS), default="all")
    parser.add_argument("--seed", type=int, choices=[g.SEED], default=g.SEED,
                        help="The canonical All 18 inputs exist for seed 13")
    parser.add_argument("--verify-only", action="store_true", help="Check existing artifact receipts without fitting")
    args = parser.parse_args(argv)
    if not args.verify_only and not os.environ.get("SLURM_JOB_ID"):
        parser.error("Run the full dataset probe on a Slurm compute node")
    for dataset in g.DATASETS if args.dataset == "all" else (args.dataset,):
        if not args.verify_only:
            # Many small dense neighbor gathers: don't start a BLAS thread team per order.
            with threadpool_limits(limits=1, user_api="blas"):
                run(ROOT, dataset, args.seed)
        verify(ROOT, dataset, args.seed)


if __name__ == "__main__":
    main()
