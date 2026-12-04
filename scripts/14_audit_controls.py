"""Step 6: frozen-pool position controls and three-arm calibration audit."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slate_basket.data.registry import get_dataset_spec

COUNTS = {name: get_dataset_spec(name).frozen_test_users
          for name in ("complete_journey", "online_retail_ii", "instacart")}
MODES = ("pool_prefix", "rerank_perm", "calibration_arms")
MASK, POOL, N, K, SEED = "half_basket_main", "main_N200", 200, 10, 13
KEYS = ["split", "user_id", "order_id", "mask_id"]
METRICS = ("recall", "catcov", "repeat_recall", "explore_recall")
N_BOOTSTRAP, BOOTSTRAP_SEED = 2000, 202602
MODEL = "Qwen2.5-1.5B-Instruct"
RERANK, PREFIX = "LLM-Rerank", "Pool-prefix@10"
PRESENTATIONS = ("original", "shuffled", "reversed")
ARMS = ("raw_bct_sigmoid", "uncalibrated_m_formula", "calibrated_isotonic")
TIE_CONTROL_ARMS = ("calibrated_isotonic_bct_tie", "calibrated_isotonic_random_tie")
ALL_CAL_ARMS = (*ARMS, *TIE_CONTROL_ARMS)
FIT_LABELS = {"val_calibration": "in_sample", "val_selection": "out_of_sample_selection",
              "test": "out_of_sample_test"}
AUDIT = ("raw_valid_count", "invalid_or_dup_count", "fallback_slots")
AUDITED_PREFIX_CATCOV = {"complete_journey": 0.1444, "online_retail_ii": 0.2155}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--dataset", choices=("all", *COUNTS), help="Default: all for pool_prefix, instacart for calibration_arms")
    p.add_argument("--seed", type=int, default=SEED, help="Shuffle seed; frozen inputs always use seed 13")
    p.add_argument("--max-orders", type=int, help="Optional rerank_perm cap; 2000 on Instacart uses the stored pilot")
    p.add_argument("--pilot-from-slates", action="store_true", help="Use the exact stored Instacart 2k pilot keys")
    p.add_argument("--infer-batch-size", type=int, default=8, help="LLM inference batch size (rerank_perm)")
    p.add_argument("--refresh-from-stored", action="store_true",
                   help="Pure-CPU rerank_perm refresh: attach stored LLM-Rerank (original) to existing perm slates")
    p.add_argument("--verify-only", action="store_true", help="Check Step 6 receipts and artifact presence without scoring")
    p.add_argument("--expected-job-id", default=os.environ.get("EXPCTL_SLURM_JOB_ID"))
    a = p.parse_args(argv)
    if a.dataset is None:
        a.dataset = {"pool_prefix": "all", "calibration_arms": "instacart"}.get(a.mode)
    if a.mode == "rerank_perm":
        if a.dataset not in COUNTS:
            p.error("rerank_perm requires one explicit dataset")
        if a.pilot_from_slates and (a.dataset != "instacart" or a.max_orders not in (None, 2000)):
            p.error("--pilot-from-slates requires Instacart and no conflicting --max-orders")
        if a.max_orders is not None and not 1 <= a.max_orders <= COUNTS[a.dataset]:
            p.error("--max-orders must be within the selected dataset's cohort")
    elif a.max_orders is not None or a.pilot_from_slates or a.seed != SEED or a.infer_batch_size != 8:
        p.error("permutation options apply only to rerank_perm")
    if a.infer_batch_size < 1 or a.seed < 0:
        p.error("batch size must be positive and seed non-negative")
    return a


def use_pilot(args):
    return args.mode == "rerank_perm" and args.dataset == "instacart" and (
        args.pilot_from_slates or args.max_orders == 2000)


def expected_orders(args, dataset):
    return 2000 if use_pilot(args) else args.max_orders or COUNTS[dataset]


def source_slates(dataset, *, pilot=False):
    if pilot:
        name = "slates_l5_qwen1p5b_pilot2k_full_main_N200_seed13_n2000.parquet"
    elif dataset == "instacart":
        name = "slates_phase4_l5_qwen1p5b_full108k.parquet"
    else:
        name = "slates_l5_qwen1p5b_full_main_N200_seed13.parquet"
    return ROOT / "outputs" / "slates" / dataset / name


def artifact_paths(mode, dataset):
    tables = ROOT / "outputs" / "tables" / dataset
    slates = ROOT / "outputs" / "slates" / dataset / "sec6"
    table, summary = {
        "pool_prefix": ("table5_pool_prefix.csv", f"pool_prefix_summary_{dataset}.json"),
        "rerank_perm": (f"table5_rerank_perm_{dataset}.csv", f"rerank_perm_summary_{dataset}.json"),
        "calibration_arms": ("table11_calibration_arms.csv", "calibration_arms_summary.json"),
    }[mode]
    paths = {"table": tables / table, "summary": tables / summary,
             "slates": slates / f"slates_{mode}_{dataset}.parquet"}
    if mode == "calibration_arms":
        paths["reliability"] = tables / "brier_heldout_reliability.csv"
    return paths


def parquet_rows(path, split, columns=None, extra=()):
    import pandas as pd

    return pd.read_parquet(path, columns=columns,
                           filters=[("split", "==", split), ("mask_id", "==", MASK), *extra])


def test_cohort(proc, dataset):
    import pandas as pd

    users = pd.read_parquet(proc / "users.parquet", columns=["user_id", "val_role"])
    masks = parquet_rows(proc / "masks.parquet", "test")
    if (len(users) != COUNTS[dataset] or users["user_id"].isna().any() or not users["user_id"].is_unique
            or not users["val_role"].isin({"tuning", "calibration", "selection"}).all()
            or masks[KEYS].isna().any().any() or not masks["user_id"].is_unique
            or set(masks["user_id"]) != set(users["user_id"])):
        raise ValueError(f"{dataset}: expected one focal test order per eligible user")
    return masks.sort_values(KEYS).reset_index(drop=True), users


def stored_rerank(path, dataset):
    rows = parquet_rows(path, "test", extra=[("method", "==", RERANK)])
    expected = dict(dataset=dataset, seed=SEED, pool_id=POOL, k=K, level="L5")
    # Step 2 logs the model name; the sharded full108k run logs its resolved path.
    checkpoints = {MODEL, str((ROOT / "data" / "models" / MODEL).resolve())}
    if (rows.empty or rows[KEYS].isna().any().any() or not rows["user_id"].is_unique
            or not rows["checkpoint"].isin(checkpoints).all()
            or any(not rows[key].eq(value).all() for key, value in expected.items())):
        raise ValueError(f"Missing, duplicate, or mismatched frozen LLM-Rerank rows: {path}")
    from slate_basket.evaluation.slate_store import REQUIRED_SLATE_COLUMNS

    return rows[[*REQUIRED_SLATE_COLUMNS, *AUDIT]]


def select_pilot(test, stored):
    if len(stored) != 2000:
        raise ValueError("Expected exactly 2,000 stored pilot users")
    focal = test.merge(stored[KEYS], on=KEYS, validate="one_to_one")
    if len(focal) != len(stored):
        raise ValueError("Stored pilot keys do not match the focal test cohort")
    return focal


def with_pools(path, masks, catalog):
    import pandas as pd

    cols = [*KEYS, "pool_id", "candidate_pool"]
    pools = pd.concat([parquet_rows(path, split, cols) for split in masks["split"].unique()], ignore_index=True)
    rows = masks.merge(pools, on=KEYS, how="left", validate="one_to_one", sort=False)
    if rows.empty or not rows["pool_id"].eq(POOL).all():
        raise ValueError(f"Missing or mislabeled frozen pools in {path}")
    for r in rows.itertuples(index=False):
        observed, pool = set(r.observed_items), set(r.candidate_pool)
        if len(observed) != r.n_observed or not observed <= catalog:
            raise ValueError(f"Invalid observed items for {r.order_id}")
        if len(r.candidate_pool) != N or len(pool) != N or pool & observed or not pool <= catalog:
            raise ValueError(f"Expected {N} distinct, legal frozen candidates for {r.order_id}")
    return rows


def load_histories(proc, test_users, val_users=()):
    """Stream only legal pre-focal history into feature maps."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    test, val = ({user: {} for user in users} for users in (test_users, val_users))
    for batch in pq.ParquetFile(proc / "orders.parquet").iter_batches(columns=["split", "user_id", "items"]):
        legal = batch.filter(pc.or_(pc.equal(batch[0], "train"), pc.equal(batch[0], "val")))
        for split, user, items in zip(*(col.to_pylist() for col in legal.columns), strict=True):
            if user in test:
                h = test[user]
                for item in items:
                    h[item] = h.get(item, 0) + 1
            if split == "train" and user in val:
                h = val[user]
                for item in items:
                    h[item] = h.get(item, 0) + 1
    if any(not h for source in (test, val) for h in source.values()):
        raise ValueError("Missing pre-focal history")
    return test, val


def slate_rows(focal, dataset, method, level, checkpoint, slates, **extra):
    return focal[KEYS].assign(dataset=dataset, method=method, level=level, checkpoint=checkpoint,
                              seed=SEED, pool_id=POOL, k=K, slate=slates, latency_ms=None,
                              forward_passes=None, **extra)


def prefix_rows(focal, dataset, method, pools):
    slates, times = [], []
    for pool in pools:
        before = perf_counter()
        slates.append(list(pool[:K]))
        times.append((perf_counter() - before) * 1000)
    return slate_rows(focal, dataset, method, "Control", POOL, slates).assign(latency_ms=times)


def copy_rates(slate, presented, k=K):
    """Exact ordered equality and fraction of the reference prefix recovered."""
    actual, prefix = list(slate[:k]), list(presented[:k])
    return actual == prefix, len(set(actual).intersection(prefix)) / len(prefix)


def permutation_indices(size, seed, order_id, presentation):
    import numpy as np

    if presentation == "original":
        return np.arange(size)
    if presentation == "reversed":
        return np.arange(size - 1, -1, -1)
    if presentation == "shuffled":
        # IDs can be strings. Use stable UTF-8 bytes rather than process-dependent hash().
        rng = np.random.default_rng(np.random.SeedSequence([seed, *str(order_id).encode("utf-8")]))
        return rng.permutation(size)
    raise ValueError(f"Unknown presentation: {presentation}")


def paired_metrics(data, users, methods, contrasts, *, n_bootstrap=N_BOOTSTRAP):
    """Compute macro-order means; resample complete users with shared draws."""
    import numpy as np
    import pandas as pd

    eligible = np.isfinite(data)
    if np.isinf(data).any() or not eligible[:, :, :2].all() or not (eligible == eligible[:, :1]).all():
        raise ValueError("Invalid or unpaired metric eligibility")
    codes, unique_users = pd.factorize(np.asarray(users), sort=False)
    if len(unique_users) == 0 or (codes < 0).any() or n_bootstrap < 1:
        raise ValueError("Bootstrap requires nonempty user clusters and positive resamples")
    n = len(unique_users)
    totals = np.zeros((n, len(methods) * len(METRICS)))
    valid = np.zeros((n, len(METRICS)))
    np.add.at(totals, codes, np.nan_to_num(data).reshape(len(data), -1))
    np.add.at(valid, codes, eligible[:, 0])
    n_users = (valid > 0).sum(axis=0)

    def means(sums, counts):
        sums = sums.reshape(-1, len(methods), len(METRICS))
        counts = counts[:, None, :]
        return np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)

    point = means(totals.sum(axis=0), valid.sum(axis=0, keepdims=True))[0]
    draws = np.empty((n_bootstrap, len(methods), len(METRICS)))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for start in range(0, n_bootstrap, 32):
        size = min(32, n_bootstrap - start)
        weights = np.stack([np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(size)]).astype(float)
        draws[start:start + size] = means(weights @ totals, weights @ valid)

    def summarize(estimates, samples):
        result = {}
        for j, metric in enumerate(METRICS):
            sample = samples[:, j]
            sample = sample[np.isfinite(sample)]
            low, high = map(float, np.quantile(sample, [.025, .975])) if len(sample) else (None, None)
            result[metric] = {"mean": float(estimates[j]) if n_users[j] else None,
                              "ci_low": low, "ci_high": high, "n_users": int(n_users[j])}
        return result

    points = {m: summarize(point[i], draws[:, i]) for i, m in enumerate(methods)}
    pairs = []
    for m, ref in contrasts:
        i, j = methods.index(m), methods.index(ref)
        pairs.append({"method": m, "reference": ref,
                      "metrics": summarize(point[i] - point[j], draws[:, i] - draws[:, j])})
    return points, pairs


def evaluate(stored_path, focal, histories, cats, methods, contrasts, presentation=None):
    import numpy as np
    import pandas as pd
    from slate_basket.evaluation.diagnostics import run_pre_analysis_checks
    from slate_basket.evaluation.metrics import recall_at_k, catcov_at_k

    rows = pd.read_parquet(stored_path)
    checks = run_pre_analysis_checks(rows, focal, focal, k_check=K, expected_keys=focal)
    if set(checks) != set(methods) or any(not r["passed"] for r in checks.values()):
        raise ValueError(f"Appendix C.1 failed: {checks}")
    data = np.empty((len(focal), len(methods), len(METRICS)))
    targets = []
    for r in focal.itertuples(index=False):
        t = set(r.target_items)
        if not t or len(t) != r.n_target or not t <= cats.keys() or not t.isdisjoint(r.observed_items):
            raise ValueError(f"Invalid targets for {r.order_id}")
        repeat = t.intersection(histories[r.user_id])
        targets.append((t, repeat, t - repeat))

    details = {}
    for i, method in enumerate(methods):
        grp = focal[KEYS].merge(rows.loc[rows["method"].eq(method)], on=KEYS, validate="one_to_one")
        for j, (slate, (t, rep, new)) in enumerate(zip(grp["slate"], targets, strict=True)):
            data[j, i] = (recall_at_k(slate, t, K), catcov_at_k(slate, t, cats, K),
                           recall_at_k(slate, rep, K) if rep else np.nan,
                           recall_at_k(slate, new, K) if new else np.nan)
        detail = details[method] = {}
        if grp["latency_ms"].notna().any():
            times = grp["latency_ms"].to_numpy(dtype=float)
            if not np.isfinite(times).all() or (times < 0).any():
                raise ValueError(f"Invalid latency for {method}")
            detail["p50_latency_ms"] = float(np.median(times))
        if "fallback_slots" in grp and grp["fallback_slots"].notna().any():
            a = grp[list(AUDIT)].to_numpy(dtype=float)
            if (not np.isfinite(a).all() or (a < 0).any() or (a != np.floor(a)).any()
                    or not (np.minimum(a[:, 0], K) + a[:, 2] == K).all()):
                raise ValueError(f"Invalid model audit counts for {method}")
            detail.update(fallback_rate=float(a[:, 2].mean() / K),
                          orders_with_fallback_rate=float((a[:, 2] > 0).mean()))
        if presentation is not None:
            for label, pools in (("original", focal["candidate_pool"]), ("presented", presentation[method])):
                exact, overlap = np.mean([copy_rates(s, p) for s, p in zip(grp["slate"], pools, strict=True)], axis=0)
                detail.update({f"exact_order_copy_rate_vs_{label}": float(exact),
                               f"set_overlap_at_10_vs_{label}": float(overlap)})
            if method.startswith(PREFIX):
                detail.update(fallback_rate=0.0, orders_with_fallback_rate=0.0)
    points, pairs = paired_metrics(data, focal["user_id"], methods, contrasts)
    return {"methods": points, "contrasts": pairs, "diagnostics": checks, "order_controls": details}


def load_bct(dataset, n_items, device):
    from slate_basket.models.l1_independent.bct import BCTRecommender

    path = ROOT / "outputs" / "checkpoints" / dataset / f"bct_seed{SEED}.pt"
    model = BCTRecommender.load(path, device=device)
    if model.seed != SEED or model.n_items != n_items:
        raise ValueError("Frozen BCT seed/checkpoint does not match the catalog")
    return model


def score_batches(rows, histories, bct, batch_size=512):
    import numpy as np

    for start in range(0, len(rows), batch_size):
        batch = rows.iloc[start:start + batch_size]
        h = [histories[u] for u in batch["user_id"]]
        o = batch["observed_items"].tolist()
        p = batch["candidate_pool"].tolist()
        scores = np.asarray(bct.score_batch_candidates(h, o, p))
        if scores.shape != (len(batch), N) or not np.isfinite(scores).all():
            raise ValueError("Malformed or nonfinite BCT scores")
        yield batch, scores


def generate_permuted(args, focal, items, histories):
    import numpy as np
    import pandas as pd
    import torch
    from slate_basket.models.l5_llm.llm_rerank import LLMRerankConfig, LLMRerankRecommender, _ensure_model

    if not torch.cuda.is_available():
        raise RuntimeError("rerank_perm requires a CUDA GPU")
    bct = load_bct(args.dataset, len(items), "cuda")
    scores = np.concatenate([score for _, score in score_batches(focal, histories, bct)])
    del bct
    torch.cuda.empty_cache()
    torch.manual_seed(SEED)
    rec = LLMRerankRecommender(
        items.set_index("item_idx")["product_name"].fillna("").to_dict(),
        LLMRerankConfig(model_path=str(ROOT / "data" / "models" / MODEL), device="cuda",
                        batch_size=args.infer_batch_size, include_history_counts=False),
    )
    _ensure_model(rec)
    original = np.stack(focal["candidate_pool"])
    h = [histories[u] for u in focal["user_id"]]
    o = focal["observed_items"].tolist()
    chunks, presented, contrasts = [], {}, []
    original_name = f"{PREFIX} (original)"
    for kind in PRESENTATIONS:
        indices = np.stack([permutation_indices(N, args.seed, order_id, kind) for order_id in focal["order_id"]])
        pools = np.take_along_axis(original, indices, axis=1)
        prefix = f"{PREFIX} ({kind})"
        chunks.append(prefix_rows(focal, args.dataset, prefix, pools).assign(presentation=kind))
        presented[prefix] = pools
        if kind == "original":
            continue
        # Indexed answers map to the presented items. Align BCT logits to those
        # same positions; the unchanged fallback breaks equal logits by presented order.
        aligned_scores = np.take_along_axis(scores, indices, axis=1)
        slates, audits, latencies = [], [], []
        for start in range(0, len(focal), args.infer_batch_size):
            batch = slice(start, start + args.infer_batch_size)
            torch.cuda.synchronize()
            before = perf_counter()
            out, audit = rec.generate_slates_batch(h[batch], o[batch], pools[batch], aligned_scores[batch], k=K)
            torch.cuda.synchronize()
            if len(out) != len(h[batch]) or len(audit) != len(out):
                raise ValueError(f"Incomplete {kind} inference batch")
            latencies.extend([(perf_counter() - before) * 1000 / len(out)] * len(out))
            slates.extend(out)
            audits.extend(audit)
        method = f"{RERANK} ({kind})"
        rows = slate_rows(focal, args.dataset, method, "L5", MODEL, slates,
                          presentation=kind, **{key: [a[key] for a in audits] for key in AUDIT})
        chunks.append(rows.assign(latency_ms=latencies))
        presented[method] = pools
        contrasts.extend([(method, prefix), (method, original_name)])
    return pd.concat(chunks, ignore_index=True), list(presented), contrasts, presented


def validation_cohorts(proc, users):
    roles = users.loc[users["val_role"].isin(("calibration", "selection"))]
    validation = parquet_rows(proc / "masks.parquet", "val").merge(roles, on="user_id", validate="one_to_one")
    return {f"val_{role}": validation.loc[validation["val_role"].eq(role)].sort_values(KEYS).reset_index(drop=True)
            for role in ("calibration", "selection")}


def m_probabilities(logits, observed_sizes, calibrator):
    import numpy as np
    from slate_basket.calibration.isotonic import raw_hit_probabilities

    return np.stack([raw_hit_probabilities(row, calibrator.get_expected_m(size))
                     for row, size in zip(logits, observed_sizes, strict=True)])


def probability_arms(logits, observed_sizes, calibrator):
    import numpy as np
    from scipy.special import expit

    if not calibrator.is_fitted:
        raise ValueError("Fit the calibration-only model before scoring probability arms")
    raw_m = m_probabilities(logits, observed_sizes, calibrator)
    return dict(zip(ARMS, (expit(np.asarray(logits, dtype=np.float64)), raw_m,
                          calibrator.transform(raw_m.ravel()).reshape(raw_m.shape)), strict=True))


def candidate_labels(rows, cats):
    import numpy as np

    labels = np.empty((len(rows), N), dtype=bool)
    for i, r in enumerate(rows.itertuples(index=False)):
        target = set(r.target_items)
        if not target or len(target) != r.n_target or not target <= cats.keys() or not target.isdisjoint(r.observed_items):
            raise ValueError(f"Invalid targets for {r.order_id}")
        labels[i] = [item in target for item in r.candidate_pool]
    return labels


def fit_calibrator(cal, histories, bct, cats):
    import numpy as np
    from slate_basket.calibration.isotonic import HitProbabilityCalibrator

    if (cal.empty or not cal["user_id"].is_unique or not cal["split"].eq("val").all()
            or not cal["mask_id"].eq(MASK).all() or not cal["val_role"].eq("calibration").all()):
        raise ValueError("Fit requires unique main validation rows from the calibration role only")
    fitted = HitProbabilityCalibrator()
    fitted.fit_expected_m(cal["n_observed"].to_numpy(), cal["n_target"].to_numpy())
    logits = np.concatenate([score for _, score in score_batches(cal, histories, bct)])
    raw = m_probabilities(logits, cal["n_observed"], fitted)
    fitted.fit_isotonic(raw.ravel(), candidate_labels(cal, cats).ravel())
    return fitted, logits


class Reliability:
    """Candidate-weighted Brier/ECE with exact ties measured within each order."""

    def __init__(self):
        import numpy as np

        self.edges = np.linspace(0, 1, 11)
        self.count = np.zeros(10, dtype=np.int64)
        self.pred = np.zeros(10)
        self.hits = np.zeros(10)
        self.squared_error = 0.0
        self.n_orders = self.tied_orders = self.tied_slots = 0

    def update(self, probs, labels):
        import numpy as np

        probs, labels = np.asarray(probs, dtype=float), np.asarray(labels)
        if (probs.ndim != 2 or not probs.size or probs.shape != labels.shape
                or not ((probs >= 0) & (probs <= 1)).all() or not ((labels == 0) | (labels == 1)).all()):
            raise ValueError("Invalid reliability inputs")
        bins = np.minimum(np.searchsorted(self.edges, probs.ravel(), side="right") - 1, 9)
        self.count += np.bincount(bins, minlength=10)
        self.pred += np.bincount(bins, weights=probs.ravel(), minlength=10)
        self.hits += np.bincount(bins, weights=labels.ravel(), minlength=10)
        self.squared_error += float(np.square(probs - labels).sum())
        ties = np.diff(np.sort(probs, axis=1), axis=1) == 0
        tied = np.pad(ties, ((0, 0), (0, 1))) | np.pad(ties, ((0, 0), (1, 0)))
        self.tied_slots += int(tied.sum())
        self.tied_orders += int(ties.any(axis=1).sum())
        self.n_orders += len(probs)

    def report(self):
        import numpy as np

        n = int(self.count.sum())
        if not n:
            raise ValueError("Missing probability observations")
        bins = [{"bin": i + 1, "bin_low": float(self.edges[i]), "bin_high": float(self.edges[i + 1]),
                 "count": int(c), "mean_prediction": float(self.pred[i] / c) if c else None,
                 "empirical_hit_rate": float(self.hits[i] / c) if c else None}
                for i, c in enumerate(self.count)]
        return {"n_orders": self.n_orders, "n_candidates": n, "brier": self.squared_error / n,
                "ece": float(np.abs(self.pred - self.hits).sum() / n),
                "plateau_tie_rate": self.tied_slots / n,
                "orders_with_probability_ties_rate": self.tied_orders / self.n_orders, "bins": bins}


def coverage_greedy_select_audited(pool_items, item_probs, item_cats, k=K, tie_key=None):
    """Exact Coverage-Greedy selection with active top-K tie counting and pluggable tie-breaker."""
    import numpy as np

    n = len(pool_items)
    selected, picked = [], np.zeros(n, dtype=bool)
    cat_uncovered = {}
    tied_slots = 0
    for _ in range(min(k, n)):
        gains = np.empty(n, dtype=np.float64)
        for i in range(n):
            if picked[i]:
                gains[i] = -1.0
            else:
                gains[i] = item_probs[i] * cat_uncovered.get(int(item_cats[i]), 1.0)
        max_gain = gains.max()
        tied = np.flatnonzero((~picked) & (gains >= max_gain - 1e-12))
        if len(tied) > 1:
            tied_slots += 1
        if tie_key is None or len(tied) <= 1:
            best = int(tied[0]) if len(tied) else int(np.argmax(gains))
        else:
            best = int(tied[int(np.argmax(tie_key[tied]))])
        picked[best] = True
        selected.append(int(pool_items[best]))
        c = int(item_cats[best])
        cat_uncovered[c] = cat_uncovered.get(c, 1.0) * (1.0 - float(item_probs[best]))
    return selected, tied_slots


def refresh_permuted_from_stored(args, dataset, focal, stored_orig):
    import numpy as np
    import pandas as pd

    perm_path = artifact_paths("rerank_perm", dataset)["slates"]
    if not perm_path.is_file():
        raise ValueError(f"{dataset}: missing stored rerank_perm slates for --refresh-from-stored: {perm_path}")
    existing = pd.read_parquet(perm_path)
    keep_methods = [f"{PREFIX} ({p})" for p in PRESENTATIONS] + [f"{RERANK} ({p})" for p in PRESENTATIONS[1:]]
    existing = existing.loc[existing["method"].isin(keep_methods)].copy()
    orig_name = f"{RERANK} (original)"
    orig_rows = stored_orig.merge(focal[KEYS], on=KEYS, how="inner", validate="one_to_one").copy()
    if len(orig_rows) != len(focal):
        raise ValueError(f"{dataset}: stored LLM-Rerank (original) keys do not match focal cohort")
    orig_rows["method"] = orig_name
    orig_rows["presentation"] = "original"
    rows = pd.concat([existing, orig_rows], ignore_index=True)
    original = np.stack(focal["candidate_pool"])
    presented = {}
    for kind in PRESENTATIONS:
        indices = np.stack([permutation_indices(N, args.seed, order_id, kind) for order_id in focal["order_id"]])
        pools = np.take_along_axis(original, indices, axis=1)
        presented[f"{PREFIX} ({kind})"] = pools
        presented[f"{RERANK} ({kind})"] = pools
    methods = [f"{PREFIX} (original)", orig_name]
    contrasts = [(orig_name, f"{PREFIX} (original)")]
    for kind in PRESENTATIONS[1:]:
        p_name, m_name = f"{PREFIX} ({kind})", f"{RERANK} ({kind})"
        methods.extend([p_name, m_name])
        contrasts.extend([(m_name, p_name), (m_name, f"{PREFIX} (original)"), (m_name, orig_name)])
    return rows, methods, contrasts, presented


def generate_calibration(dataset, cohorts, test_hist, val_hist, cats):
    import numpy as np
    import pandas as pd

    bct = load_bct(dataset, len(cats), "cpu")
    cal = cohorts["val_calibration"]
    fitted, cal_logits = fit_calibrator(cal, val_hist, bct, cats)
    reliability, chunks = {}, []
    methods = ["BCT", *ALL_CAL_ARMS]
    active_ties = dict.fromkeys(ALL_CAL_ARMS, 0)
    total_selected_slots = 0
    cat_array = np.empty(len(cats), dtype=np.int64)
    for item, category in cats.items():
        cat_array[item] = category
    for split, rows in cohorts.items():
        print(f"{dataset}: scoring {split} ({len(rows):,} orders)", flush=True)
        accum = {arm: Reliability() for arm in ARMS}
        batches = ((cal.iloc[i:i + 512], cal_logits[i:i + 512]) for i in range(0, len(cal), 512)) if (
            split == "val_calibration") else score_batches(rows, test_hist if split == "test" else val_hist, bct)
        for batch, logits in batches:
            probs = probability_arms(logits, batch["n_observed"], fitted)
            if split == "test":
                pools = np.stack(batch["candidate_pool"])
                ranks = np.argsort(-logits, axis=1, kind="stable")[:, :K]
                chunks.append(slate_rows(batch, dataset, "BCT", "L1", f"bct_seed{SEED}",
                                         np.take_along_axis(pools, ranks, axis=1).tolist()))
                pool_cats = cat_array[pools]
                total_selected_slots += len(pools) * K
                for arm, values in probs.items():
                    slates = []
                    for p, v, c in zip(pools, values, pool_cats, strict=True):
                        s, t = coverage_greedy_select_audited(p, v, c, k=K, tie_key=None)
                        slates.append(s)
                        active_ties[arm] += t
                    chunks.append(slate_rows(batch, dataset, arm, "L3", f"bct_seed{SEED}", slates))
                cal_vals = probs["calibrated_isotonic"]
                bct_slates, rand_slates = [], []
                for oid, p, v, c, lg in zip(batch["order_id"], pools, cal_vals, pool_cats, logits, strict=True):
                    s_bct, t_bct = coverage_greedy_select_audited(p, v, c, k=K, tie_key=lg)
                    bct_slates.append(s_bct)
                    active_ties["calibrated_isotonic_bct_tie"] += t_bct
                    rng = np.random.default_rng(np.random.SeedSequence([SEED + 99, *str(oid).encode("utf-8")]))
                    s_rnd, t_rnd = coverage_greedy_select_audited(p, v, c, k=K, tie_key=rng.random(len(p)))
                    rand_slates.append(s_rnd)
                    active_ties["calibrated_isotonic_random_tie"] += t_rnd
                chunks.append(slate_rows(batch, dataset, "calibrated_isotonic_bct_tie", "L3", f"bct_seed{SEED}", bct_slates))
                chunks.append(slate_rows(batch, dataset, "calibrated_isotonic_random_tie", "L3", f"bct_seed{SEED}", rand_slates))
            labels = candidate_labels(batch, cats)
            for arm, values in probs.items():
                accum[arm].update(values, labels)
        reliability[split] = {"sample": FIT_LABELS[split], "arms": {a: r.report() for a, r in accum.items()}}
    contrasts = (
        [(a, "BCT") for a in ALL_CAL_ARMS]
        + [(a, "calibrated_isotonic") for a in ALL_CAL_ARMS if a != "calibrated_isotonic"]
        + [(a, "uncalibrated_m_formula") for a in TIE_CONTROL_ARMS]
    )
    active_top10_tie_rates = {a: active_ties[a] / max(1, total_selected_slots) for a in ALL_CAL_ARMS}
    fit = {"split": "val", "val_role": "calibration", "mask_id": MASK, "n_users": len(cal),
           "global_expected_m": fitted.global_expected_m, "expected_m_by_obs_len": fitted.expected_m_by_obs_len,
           "tie_breaking": "frozen pool order for base arms; BCT logit and seeded random tie-break controls added for calibrated_isotonic",
           "active_top10_tie_rates": active_top10_tie_rates,
           "test_scope": "test orders are unseen by the calibrator; all test users are included",
           "plateau_tie_rate_definition": "fraction of candidate slots sharing an exactly equal probability within order"}
    return pd.concat(chunks, ignore_index=True), methods, contrasts, {"fit": fit, "reliability": reliability}


def report_rows(summary):
    for method, metrics in summary["methods"].items():
        row = {"method": method, "reference": None, "comparison": "method",
               "n_orders": summary["n_orders"], "appendix_c1": "PASS", **summary["order_controls"][method]}
        row.update(metric_fields(metrics))
        yield row
    for contrast in summary["contrasts"]:
        yield {"method": contrast["method"], "reference": contrast["reference"], "comparison": "paired_difference",
               "n_orders": summary["n_orders"], "appendix_c1": "PASS", **metric_fields(contrast["metrics"])}


def metric_fields(metrics):
    return {metric if name == "mean" else f"{metric}_{name}": value
            for metric, data in metrics.items() for name, value in data.items()}


def reliability_rows(dataset, summary):
    for split, group in summary["reliability"].items():
        for arm, metrics in group["arms"].items():
            common = {"dataset": dataset, "split": split, "sample": group["sample"], "arm": arm}
            common.update({key: value for key, value in metrics.items() if key != "bins"})
            yield from ({**common, **row} for row in metrics["bins"])


def artifact_stat(path):
    stat = path.stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def run(args, dataset, job_id):
    import pandas as pd
    from slate_basket.evaluation.slate_store import save_slates

    proc = ROOT / "data" / "processed" / dataset
    pool_path = ROOT / "data" / "pools" / dataset / "pools_main_N200.parquet"
    ceiling_path = pool_path.with_name(f"ceilings_{POOL}.json")
    pool_meta = json.loads(ceiling_path.read_text(encoding="utf-8")) if ceiling_path.is_file() else {}
    if "retriever_bct_seed" in pool_meta and pool_meta["retriever_bct_seed"] != SEED:
        raise ValueError(f"{dataset}: frozen pool declares a retriever BCT seed other than {SEED}")
    items = pd.read_parquet(proc / "items.parquet")
    cats = items.set_index("item_idx", verify_integrity=True)["category_id"].astype(int).to_dict()
    if set(cats) != set(range(len(cats))):
        raise ValueError("Expected a contiguous catalog")
    focal, users = test_cohort(proc, dataset)
    source = None
    if args.mode == "pool_prefix" or use_pilot(args) or args.refresh_from_stored:
        source = source_slates(dataset, pilot=use_pilot(args))
        stored = stored_rerank(source, dataset)
        if use_pilot(args):
            focal = select_pilot(focal, stored)
    if args.mode == "rerank_perm" and args.max_orders and not use_pilot(args):
        focal = focal.iloc[:args.max_orders]
    if len(focal) != expected_orders(args, dataset):
        raise ValueError(f"{dataset}: unexpected focal cohort count")
    focal = with_pools(pool_path, focal, cats.keys())
    val_cohorts = ({s: with_pools(pool_path, rows, cats.keys()) for s, rows in validation_cohorts(proc, users).items()}
                   if args.mode == "calibration_arms" else {})
    val_users = (u for rows in val_cohorts.values() for u in rows["user_id"])
    histories, val_hist = load_histories(proc, focal["user_id"], val_users)
    print(f"{dataset}: {args.mode}, {len(focal):,} test orders", flush=True)

    extra, presentation = {}, None
    if args.mode == "pool_prefix":
        methods, contrasts = [PREFIX, RERANK], [(RERANK, PREFIX)]
        pools = focal["candidate_pool"]
        presentation = dict.fromkeys(methods, pools)
        rows = pd.concat([prefix_rows(focal, dataset, PREFIX, pools), stored], ignore_index=True)
    elif args.mode == "rerank_perm":
        if args.refresh_from_stored:
            rows, methods, contrasts, presentation = refresh_permuted_from_stored(args, dataset, focal, stored)
        else:
            rows, methods, contrasts, presentation = generate_permuted(args, focal, items, histories)
        extra.update(permutation_seed=args.seed, infer_batch_size=args.infer_batch_size, pilot_from_slates=use_pilot(args),
                     refresh_from_stored=bool(args.refresh_from_stored),
                     fallback_tie_breaking="same LLM-Rerank rule: stable presented pool order at equal BCT logits",
                     latency_scope="prefix slice or amortized LLM generation, excluding shared BCT scoring and model load")
    else:
        rows, methods, contrasts, extra = generate_calibration(dataset, {**val_cohorts, "test": focal},
                                                               histories, val_hist, cats)
    paths = artifact_paths(args.mode, dataset)
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=paths["slates"].parent) as temp, TemporaryDirectory(dir=paths["table"].parent) as ttab:
        staged = {key: (Path(temp) if key == "slates" else Path(ttab)) / path.name for key, path in paths.items()}
        save_slates(rows.assign(step6_job_id=job_id), staged["slates"])
        del rows
        results = evaluate(staged["slates"], focal, histories, cats, methods, contrasts, presentation)
        if args.mode == "pool_prefix" and dataset in AUDITED_PREFIX_CATCOV:
            measured = results["methods"][PREFIX]["catcov"]["mean"]
            reference = AUDITED_PREFIX_CATCOV[dataset]
            if round(measured, 4) != reference:
                raise ValueError(f"{dataset}: Pool-prefix@10 CatCov {measured:.6f} does not reproduce audit {reference:.4f}")
            extra["audit_reference_prefix_catcov"] = reference
        summary = {"mode": args.mode, "dataset": dataset, "seed": SEED, "mask_id": MASK, "pool_id": POOL,
                   "k": K, "slurm_job_id": job_id, "n_orders": len(focal), "n_users": len(focal),
                   "pool_path": str(pool_path), "retriever_bct_seed_in_metadata": pool_meta.get("retriever_bct_seed"),
                   "source_slates": str(source) if source is not None else None,
                   "cohort_strata": users.loc[users["user_id"].isin(focal["user_id"]), "val_role"].value_counts().to_dict(),
                   "bootstrap_resamples": N_BOOTSTRAP, "bootstrap_seed": BOOTSTRAP_SEED,
                   "bootstrap_unit": "paired user clusters", **extra, **results}
        pd.DataFrame(report_rows(summary)).to_csv(staged["table"], index=False)
        if "reliability" in staged:
            pd.DataFrame(reliability_rows(dataset, summary)).to_csv(staged["reliability"], index=False)
        summary["artifact_stats"] = {key: artifact_stat(path) for key, path in staged.items() if key != "summary"}
        staged["summary"].write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        # Publish the verified slate and tables before making the receipt visible.
        for key in ("slates", "table", "reliability", "summary"):
            if key in paths:
                staged[key].replace(paths[key])


def verify_outputs(args, dataset, expected_job):
    paths = artifact_paths(args.mode, dataset)
    if any(not p.is_file() or not p.stat().st_size for p in paths.values()):
        raise ValueError(f"{dataset}: missing Step 6 artifacts")
    report = json.loads(paths["summary"].read_text(encoding="utf-8"))
    n = expected_orders(args, dataset)
    expected = dict(mode=args.mode, dataset=dataset, seed=SEED, pool_id=POOL, mask_id=MASK, k=K,
                    n_orders=n, n_users=n, bootstrap_resamples=N_BOOTSTRAP, bootstrap_seed=BOOTSTRAP_SEED)
    if args.mode == "rerank_perm":
        expected.update(permutation_seed=args.seed, infer_batch_size=args.infer_batch_size, pilot_from_slates=use_pilot(args))
    if expected_job is not None:
        expected["slurm_job_id"] = expected_job
    if (not report.get("slurm_job_id") or any(report.get(k) != v for k, v in expected.items())
            or report.get("artifact_stats") != {key: artifact_stat(path) for key, path in paths.items() if key != "summary"}):
        raise ValueError(f"{dataset}: stale or mismatched Step 6 receipt")
    rerank_methods = ({f"{PREFIX} ({p})" for p in PRESENTATIONS}
                      | {f"{RERANK} ({p})" for p in (PRESENTATIONS if args.refresh_from_stored else PRESENTATIONS[1:])})
    methods = {
        "pool_prefix": {PREFIX, RERANK},
        "rerank_perm": rerank_methods,
        "calibration_arms": {"BCT", *ALL_CAL_ARMS},
    }[args.mode]
    with paths["table"].open(newline="", encoding="utf-8") as f:
        table = list(csv.DictReader(f))
    if (set(report["methods"]) != methods or set(report["diagnostics"]) != methods
            or {r["method"] for r in table if r["comparison"] == "method"} != methods
            or len(table) != len(methods) + len(report["contrasts"])
            or any(r["passed"] is not True or r["n_slates"] != n for r in report["diagnostics"].values())):
        raise ValueError(f"{dataset}: incomplete methods or failed Appendix C.1")
    if args.mode == "calibration_arms":
        if (report["fit"]["val_role"] != "calibration" or report["fit"]["split"] != "val"
                or set(report["reliability"]) != set(FIT_LABELS)):
            raise ValueError(f"{dataset}: incomplete calibration split evidence")
        with paths["reliability"].open(newline="", encoding="utf-8") as f:
            rel = list(csv.DictReader(f))
        if len(rel) != len(FIT_LABELS) * len(ARMS) * 10:
            raise ValueError(f"{dataset}: incomplete reliability table")
        for split, label in FIT_LABELS.items():
            split_report = report["reliability"][split]
            if split_report["sample"] != label or set(split_report["arms"]) != set(ARMS):
                raise ValueError(f"{dataset}: incorrect arms or sample label for {split}")
            for r in split_report["arms"].values():
                if (not all(0 <= r[key] <= 1 for key in ("brier", "ece", "plateau_tie_rate"))
                        or r["n_candidates"] != r["n_orders"] * N
                        or r["n_candidates"] <= 0 or len(r["bins"]) != 10
                        or sum(b["count"] for b in r["bins"]) != r["n_candidates"]):
                    raise ValueError(f"{dataset}: invalid Brier/reliability evidence for {split}")
    return {"dataset": dataset, "mode": args.mode, "n_orders": n, "appendix_c1": "PASS",
            "slurm_job_id": report["slurm_job_id"], "summary": str(paths["summary"])}


def main(argv=None):
    args = parse_args(argv)
    job = os.environ.get("SLURM_JOB_ID")
    if not args.verify_only and not job:
        raise SystemExit("Run scoring through Slurm; only --help and --verify-only are login-node operations.")
    reports = []
    for dataset in COUNTS if args.dataset == "all" else (args.dataset,):
        if not args.verify_only:
            run(args, dataset, job)
        reports.append(verify_outputs(args, dataset, args.expected_job_id if args.verify_only else job))
    print(json.dumps({"step6_audit": reports}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
