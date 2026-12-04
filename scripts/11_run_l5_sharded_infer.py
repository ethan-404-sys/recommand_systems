"""Step 4: infer one deterministic L5 shard, reduce all shards, or check a receipt.

All experiment modes run inside Slurm. Importing this module or checking a
receipt never loads weights. A run tag is write-once; the summary commits the
merged artifacts only after validation and scoring from stored slates.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import gc
import importlib.util
import json
import math
import os
import re
import sys
import time
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(ROOT / "src"))

DATASETS = ("instacart", "complete_journey", "online_retail_ii")
METHODS = ("LLM-Rerank", "LLM-Cat->Item", "LLM-SID-Gen", "LLM-SID-Gen+CovRL")
BASE_LEVELS = {
    "Pop": "L0", "GP-TopFreq": "L0", "TIFU-KNN": "L0", "SASRec": "L1", "BCT": "L1",
    "MMR": "L2", "DPP": "L2", "Coverage-Greedy": "L3", "Pairwise-Greedy": "L3",
    "Type-then-Item": "L3", "TIGER-Set": "L4", "DMSG-H": "L4", "DDBC-H": "L4",
    "AR-Static": "L4", "AR-Gen": "L4",
}
MASK = "half_basket_main"
KEYS = ["split", "mask_id", "user_id", "order_id"]
TEST_FILTER = [("split", "==", "test"), ("mask_id", "==", MASK)]
K = 10
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 202602
AUDIT = ("raw_valid_count", "invalid_or_dup_count", "out_of_pool_or_observed_count", "fallback_slots")
METRICS = ("recall", "catcov", "repeat_recall", "explore_recall")
POINT_METRICS = ("hits", "covered_categories", "complete_le_k", "complete", "hr", "ndcg", "revcov")
VIOLATIONS = ("pool_violations", "obs_leak_violations", "dup_violations", "prefix_mono_violations")
CHECKPOINT_OPTIONS = dict(zip(METHODS[1:], ("cat_checkpoint", "sft_checkpoint", "covrl_checkpoint")))


@lru_cache
def stage():
    spec = importlib.util.spec_from_file_location("l5_step2", SCRIPT_DIR / "09_run_l5_stage.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def arg_parser(description):
    p = argparse.ArgumentParser(description=description, allow_abbrev=False)
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--run-tag", required=True, help="Fresh, write-once experiment namespace")
    p.add_argument("--pool-tag", default="main_N200")
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--model-dir", type=Path, default=Path("data/models/Qwen2.5-1.5B-Instruct"))
    p.add_argument("--infer-batch-size", type=int, default=8)
    p.add_argument("--sft-checkpoint", type=Path, help="Locked Step 2 SID adapter directory")
    p.add_argument("--verify-only", action="store_true")
    return p


def validate_common(p, args):
    if (args.seed < 0 or args.infer_batch_size < 1
            or not all(re.fullmatch(r"[A-Za-z0-9_-]+", s) for s in (args.run_tag, args.pool_tag))):
        p.error("Invalid seed, batch size or artifact tag")


def proc_dir(args):
    return ROOT / "data" / "processed" / args.dataset


def baseline_path(args):
    return ROOT / "outputs" / "slates" / args.dataset / f"slates_phase3_l4_{args.pool_tag}_seed{args.seed}.parquet"


def paths(args):
    out = ROOT / "outputs"
    tag = args.run_tag
    return (
        out / "slates" / args.dataset / f"slates_phase4_l5_{tag}.parquet",
        out / "tables" / args.dataset / f"table5_phase4_l5_{tag}_{args.dataset}.csv",
        out / "tables" / args.dataset / f"l5_sharded_summary_{tag}_{args.dataset}.json",
    )


def shard_path(args, idx):
    return paths(args)[0].parent / "shards" / args.run_tag / f"shard_{idx}_of_{args.num_shards}.parquet"


def identity(args):
    return dict(dataset=args.dataset, seed=args.seed, pool_tag=args.pool_tag, run_tag=args.run_tag,
                mask_id=MASK, k=K)


def read_json(path):
    def bad(value):
        raise ValueError(f"Non-finite JSON value: {value}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=bad)


@contextmanager
def exclusive(args, label, *outputs):
    logs = ROOT / "outputs" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / f"step4-{args.dataset}-{args.run_tag}-{label}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(path.exists() or path.is_symlink() for path in outputs):
            raise FileExistsError(f"{label}: output already exists; do not overwrite a run artifact")
        yield


def atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        write(staged)
        # Atomic publication without overwriting even if another writer ignores the lock.
        os.link(staged, path)


def eligible_cohort(args):
    import pandas as pd

    users = pd.read_parquet(proc_dir(args) / "users.parquet", columns=["user_id", "val_role"])
    masks = pd.read_parquet(proc_dir(args) / "masks.parquet", filters=TEST_FILTER)
    if not users["user_id"].is_unique or masks[KEYS].isna().any().any():
        raise ValueError("Invalid eligible users or focal keys")
    focal = stage().select_test_cohort(masks, users, 0)
    return focal, users


def shard_slice(focal, count, idx):
    if not 1 <= count <= len(focal) or not 0 <= idx < count:
        raise ValueError("Invalid shard count/index for the eligible cohort")
    return focal.iloc[idx::count].reset_index(drop=True)


def with_pools(args, focal, *, subset=False):
    import pandas as pd

    filters = [*TEST_FILTER, ("user_id", "in", focal["user_id"].tolist())] if subset else TEST_FILTER
    pools = pd.read_parquet(ROOT / "data" / "pools" / args.dataset / f"pools_{args.pool_tag}.parquet",
                            columns=[*KEYS, "candidate_pool", "pool_id"], filters=filters)
    result = focal.merge(pools, on=KEYS, how="left", validate="one_to_one", sort=False)
    if not result["pool_id"].eq(args.pool_tag).all():
        raise ValueError("Missing or mislabeled frozen test pools")
    for r in result.itertuples(index=False):
        observed, target, pool = set(r.observed_items), set(r.target_items), set(r.candidate_pool)
        if len(target) != r.n_target or not target or target & observed or len(pool - observed) < K:
            raise ValueError(f"Invalid focal mask or undersized pool for order {r.order_id}")
    return result


def histories_for(args, focal, *, subset=False):
    """Stream row groups to avoid materializing the entire orders parquet."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    histories = {user: {} for user in focal["user_id"]}
    orders = pq.ParquetFile(proc_dir(args) / "orders.parquet")
    user_set = pa.array(focal["user_id"], type=orders.schema_arrow.field("user_id").type) if subset else None
    for batch in orders.iter_batches(columns=["split", "user_id", "items"]):
        batch = batch.filter(pc.or_(pc.equal(batch[0], "train"), pc.equal(batch[0], "val")))
        if subset:
            batch = batch.filter(pc.is_in(batch[1], value_set=user_set))
        for user, items in zip(batch[1].to_pylist(), batch[2].to_pylist(), strict=True):
            if (counts := histories.get(user)) is not None:
                for item in items:
                    counts[item] = counts.get(item, 0) + 1
    if any(not counts for counts in histories.values()):
        raise ValueError("Missing pre-test history for an eligible user")
    return histories


def catalog(args, *, need_sids, need_names):
    import pandas as pd
    from slate_basket.models.l5_llm.semantic_ids import load_semantic_ids

    items = pd.read_parquet(proc_dir(args) / "items.parquet")
    names = stage().load_category_names(args.dataset, items, ROOT / "data" / "raw") if need_names else None
    sids = None
    if need_sids:
        path = ROOT / "data" / "semantic_ids" / args.dataset / "semantic_ids.parquet"
        sids, _ = load_semantic_ids(path)
        if sids.keys() != set(items["item_idx"]):
            raise ValueError("Frozen SID mapping does not match the catalog")
    return items, names, sids


def model_inputs(args, focal, histories, items):
    import torch
    from slate_basket.models.l1_independent.bct import BCTRecommender

    histories = [histories[u] for u in focal["user_id"]]
    observed = [list(map(int, x)) for x in focal["observed_items"]]
    pools = [list(map(int, x)) for x in focal["candidate_pool"]]
    path = ROOT / "outputs" / "checkpoints" / args.dataset / f"bct_seed{args.seed}.pt"
    bct = BCTRecommender.load(path, device="cuda")
    if bct.seed != args.seed or bct.n_items != len(items):
        raise ValueError("Frozen BCT checkpoint differs from this seed/catalog")
    # BCT expects rectangular input. Group short pools by length, without
    # adding padding candidates or changing any order's frozen pool order.
    indices = {}
    for i, pool in enumerate(pools):
        indices.setdefault(len(pool), []).append(i)
    scores = [None] * len(focal)
    for group in indices.values():
        for start in range(0, len(group), 512):
            batch = group[start:start + 512]
            values = bct.score_batch_candidates(*([data[i] for i in batch] for data in (histories, observed, pools)))
            for i, score in zip(batch, values, strict=True):
                scores[i] = score
    del bct
    torch.cuda.empty_cache()
    return histories, observed, pools, scores


def checkpoint_config(args, method):
    """Validate provenance before letting .load() override a local model path."""
    option = CHECKPOINT_OPTIONS[method]
    arg = getattr(args, option)
    if arg is None:
        raise ValueError(f"--{option.replace('_', '-')} is required for {method}")
    path = (ROOT / arg).resolve(strict=True)
    for name in ("adapter_config.json", "adapter_model.safetensors", "slate_config.json"):
        if not (path / name).is_file():
            raise ValueError(f"Incomplete adapter: {path / name}")
    meta = read_json(path / "slate_config.json")
    config = meta["config"]
    if (config["seed"] != args.seed
            or (ROOT / config["model_path"]).resolve() != (ROOT / args.model_dir).resolve()):
        raise ValueError(f"{method} adapter backbone or seed does not match this run")
    if method == METHODS[3] and not meta.get("sft_parent"):
        raise ValueError("Expected a Step 3 CovRL adapter with a Step 2 parent")
    if method in METHODS[2:]:
        if not config["use_item_text"] or not config["use_alignment_stage"]:
            raise ValueError("The reference SID adapter must use item text and alignment")
        if method == METHODS[2] and "sft_parent" in meta:
            raise ValueError("Expected the Step 2 SID SFT adapter, not CovRL")
        if method == METHODS[3] and args.sft_checkpoint is not None:
            if (ROOT / meta["sft_parent"]).resolve() != (ROOT / args.sft_checkpoint).resolve():
                raise ValueError("CovRL adapter does not descend from the supplied SID SFT adapter")
    if method in METHODS[1:3]:
        training = read_json(path / "l5_training.json")
        if (training["val_role"] != "tuning"
                or any(config.get(key) != value for key, value in training["config"].items())):
            raise ValueError("Expected a completed Step 2 tuning-only training receipt")
    return path, config


def checkpoint_ids(args):
    """Stable checkpoint identities used in every record (paths, not content digests)."""
    return {
        method: str((ROOT / (args.model_dir if method == METHODS[0]
                            else getattr(args, CHECKPOINT_OPTIONS[method]))).resolve())
        for method in args.methods
    }


def load_recommender(method, args, items, names, sids):
    from slate_basket.models.l5_llm import llm_cat_item, llm_covrl, llm_rerank, llm_sid_gen

    options = dict(model_path=str(ROOT / args.model_dir), device="cuda")
    if method == METHODS[0]:
        rec = llm_rerank.LLMRerankRecommender(
            items.set_index("item_idx")["product_name"].fillna("").to_dict(),
            llm_rerank.LLMRerankConfig(**options, include_history_counts=args.include_history_counts),
        )
    else:
        path, _ = checkpoint_config(args, method)
        cls, inputs = {
            METHODS[1]: (llm_cat_item.LLMCatItemRecommender, (items,)),
            METHODS[2]: (llm_sid_gen.LLMSIDGenRecommender, (items, sids)),
            METHODS[3]: (llm_covrl.LLMCovRLRecommender, (items, sids)),
        }[method]
        rec = cls.load(path, *inputs, category_names=names, **options)
    rec.config.batch_size = args.infer_batch_size
    llm_rerank._ensure_model(rec)
    rec.model.eval()
    return rec


def normal_generator(method, rec):
    # Cat->Item's audited API is needed; its convenience batch API drops audit rows.
    fn = rec.generate_slates_with_audit if method == METHODS[1] else rec.generate_slates_batch

    def generate(histories, observed, pools, scores, order_ids):
        slates, audits = fn(histories, observed, pools, scores, k=K)
        return slates, [{
            "raw_valid_count": a.get("constrained_generated_count", a.get("raw_valid_count")),
            "invalid_or_dup_count": a.get("invalid_or_dup_count", 0),
            "out_of_pool_or_observed_count": 0,
            "fallback_slots": a["fallback_slots"],
        } for a in audits]

    return generate


def generate_rows(args, method, checkpoint, focal, inputs, generator, *, synchronize):
    import pandas as pd

    slates, audit, times = [], [], []
    orders = focal["order_id"].tolist()
    for start in range(0, len(focal), args.infer_batch_size):
        batch = slice(start, start + args.infer_batch_size)
        synchronize()
        before = time.perf_counter()
        generated, counts = generator(*(x[batch] for x in inputs), orders[batch])
        synchronize()
        if not len(generated) == len(counts) == len(orders[batch]):
            raise ValueError(f"{method} returned an incomplete batch")
        times.extend([(time.perf_counter() - before) * 1000 / len(generated)] * len(generated))
        slates.extend(generated)
        audit.extend(counts)
    return focal[KEYS].assign(
        dataset=args.dataset, method=method, level="L5", checkpoint=checkpoint,
        seed=args.seed, pool_id=args.pool_tag, k=K, run_tag=args.run_tag, slate=slates, latency_ms=times,
        forward_passes=pd.array([pd.NA] * len(focal), dtype="Int64"),
        **{name: [row[name] for row in audit] for name in AUDIT},
    )


def require_metadata(rows, **expected):
    for key, value in expected.items():
        if key not in rows or not rows[key].eq(value).fillna(False).all():
            raise ValueError(f"Stored slate metadata mismatch: {key} != {value!r}")


def check_coverage(rows, focal, levels, *, exact=True):
    import pandas as pd

    if rows[[*KEYS, "method", "level"]].isna().any().any() or set(rows["method"]) != set(levels):
        raise ValueError("Incomplete or incorrect stored method set/keys")
    if not rows["level"].eq(rows["method"].map(levels)).all():
        raise ValueError("Stored method levels differ")
    lengths = rows["slate"].str.len()
    if not (lengths.eq(K) if exact else lengths.ge(K)).all():
        raise ValueError(f"Stored slates must support K={K}")
    expected = pd.MultiIndex.from_frame(focal[KEYS])
    for method, group in rows.groupby("method", sort=False):
        actual = pd.MultiIndex.from_frame(group[KEYS])
        if len(actual) != len(expected) or not actual.is_unique or not actual.isin(expected).all():
            raise ValueError(f"{method}: missing, extra or duplicate focal orders")


def diagnostics(rows, focal):
    from slate_basket.evaluation.diagnostics import run_pre_analysis_checks

    checks = run_pre_analysis_checks(rows, focal, focal, k_check=K)
    if not checks or not all(c["passed"] for c in checks.values()):
        raise ValueError(f"Appendix C.1 failed: {checks}")
    return checks


def audit_summary(rows):
    import numpy as np

    counts = rows[list(AUDIT)].to_numpy(dtype=float)
    if (not len(counts) or not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.floor(counts)).any()
            or not (counts[:, 3] + np.minimum(counts[:, 0], K) == K).all()):
        raise ValueError("Invalid pre-fill audit counts or fallback budget")
    valid, invalid, outside, fallback = (int(x) for x in counts.sum(axis=0))
    attempts = valid + invalid + outside
    return {**dict(zip(AUDIT, (valid, invalid, outside, fallback))),
            "emitted_attempt_count": attempts,
            "invalid_or_dup_rate": invalid / attempts if attempts else None,
            "out_of_pool_or_observed_rate": outside / attempts if attempts else None,
            "pre_fill_failure_rate": (invalid + outside) / attempts if attempts else None,
            "fallback_rate": fallback / (len(rows) * K)}


def read_base(args, focal, levels=BASE_LEVELS, *, subset=False):
    import pandas as pd

    path = baseline_path(args)
    filters = TEST_FILTER.copy()
    if levels != BASE_LEVELS:
        filters.append(("method", "in", list(levels)))
    if subset:
        filters.append(("user_id", "in", focal["user_id"].tolist()))
    rows = pd.read_parquet(path, filters=filters)
    require_metadata(rows, dataset=args.dataset, pool_id=args.pool_tag, seed=args.seed)
    check_coverage(rows, focal, levels, exact=False)
    # Same already-generated prefixes, serialized uniformly at the scoring K.
    return rows.assign(k=K, slate=rows["slate"].map(lambda slate: slate[:K]))


def metric_input(args, items):
    import numpy as np
    from types import SimpleNamespace

    # score_stored_slates needs only the training-only popularity indicator.
    with np.load(proc_dir(args) / "train_stats.npz") as data:
        stats = SimpleNamespace(high_pop_mask=data["high_pop_mask"])
    cats = items.set_index("item_idx")["category_id"].to_dict()
    prices = {}
    if "mean_price" in items:
        prices = items.set_index("item_idx")["mean_price"].dropna().to_dict()
    return cats, prices, stats


def evaluate(rows, focal, histories, metric_inputs, levels, reference, contrasts, *, n_bootstrap=N_BOOTSTRAP):
    """Shared user draws across methods; one focal order is one user cluster."""
    import numpy as np
    import pandas as pd
    from slate_basket.analysis.study1_misalignment import score_stored_slates

    cats, prices, stats = metric_inputs
    users = focal["user_id"]
    n = len(users)
    methods = list(levels)
    data = np.empty((n, len(methods), len(METRICS)), dtype=np.float64)
    points, latency = {}, {}
    # Score a method at a time to bound the Python row-object working set.
    for i, method in enumerate(methods):
        grp = rows.loc[rows["method"].eq(method), ["method", "level", *KEYS, "slate", "latency_ms"]]
        scored = score_stored_slates(grp, focal, cats, histories, stats, item_to_price=prices, k=K)
        scored = scored.set_index("user_id", verify_integrity=True).reindex(users)
        data[:, i, :] = scored[list(METRICS)].to_numpy(dtype=float)
        points[method] = {}
        for metric in POINT_METRICS:
            values = scored[metric].dropna()
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite {method} {metric}")
            points[method]["complete_all" if metric == "complete" else metric] = (
                float(values.mean()) if len(values) else None
            )
        times = scored["latency_ms"].to_numpy(dtype=float)
        if not np.isfinite(times).all() or (times < 0).any():
            raise ValueError(f"Invalid latency for {method}")
        latency[method] = dict(zip(("p50_latency_ms", "p95_latency_ms", "mean_latency_ms"),
                                   map(float, (*np.percentile(times, [50, 95]), times.mean()))))

    eligible = np.isfinite(data)
    if not eligible[:, :, :2].all() or np.isinf(data).any() or not (eligible == eligible[:, :1]).all():
        raise ValueError("Invalid or unpaired metric eligibility")
    totals = np.nan_to_num(data, copy=False).reshape(n, -1)
    valid = eligible[:, 0].astype(float)

    def means(sums, counts):
        sums = sums.reshape(-1, len(methods), len(METRICS))
        return np.divide(sums, counts[:, None, :], out=np.full_like(sums, np.nan), where=counts[:, None, :] > 0)

    point = means(totals.sum(axis=0), valid.sum(axis=0, keepdims=True))[0]
    draws = np.empty((n_bootstrap, len(methods), len(METRICS)))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for start in range(0, n_bootstrap, 32):
        size = min(32, n_bootstrap - start)
        weight = np.stack([np.bincount(rng.integers(n, size=n), minlength=n)
                           for _ in range(size)]).astype(float)
        draws[start:start + size] = means(weight @ totals, weight @ valid)

    def interval(estimate, sample, j):
        sample = sample[np.isfinite(sample)]
        low, high = map(float, np.quantile(sample, [.025, .975])) if len(sample) else (None, None)
        return {"mean": float(estimate) if np.isfinite(estimate) else None, "ci_low": low, "ci_high": high,
                "n_users": int(valid[:, j].sum())}

    summary, deltas, records = {}, {}, []
    ref = methods.index(reference)
    for i, method in enumerate(methods):
        row = dict(level=levels[method], method=method, k=K, n_orders=n, **points[method], **latency[method])
        summary[method] = {}
        for j, metric in enumerate(METRICS):
            result = summary[method][metric] = interval(point[i, j], draws[:, i, j], j)
            row[metric] = result["mean"]
            row.update({f"{metric}_{key}": result[key] for key in ("ci_low", "ci_high", "n_users")})
            if method in contrasts:
                delta = interval(point[i, j] - point[ref, j], draws[:, i, j] - draws[:, ref, j], j)
                deltas.setdefault(method, {})[metric] = delta
                row.update({f"delta_{metric}{suffix}": delta[key]
                            for suffix, key in (("", "mean"), ("_ci_low", "ci_low"), ("_ci_high", "ci_high"))})
        records.append(row)
    table = pd.DataFrame(records)
    for metric in ("recall", "catcov"):
        table[f"rank_{metric}"] = table[metric].rank(ascending=False, method="min").astype(int)
    return table, dict(methods=summary, latency=latency, paired_reference=reference, paired_deltas=deltas,
                       n_bootstrap=n_bootstrap, bootstrap_seed=BOOTSTRAP_SEED)


def validate_shard(rows, focal, args, idx, *, job_id=None):
    expected = dict(dataset=args.dataset, seed=args.seed, pool_id=args.pool_tag, k=K, run_tag=args.run_tag,
                    shard_idx=idx, num_shards=args.num_shards, infer_batch_size=args.infer_batch_size,
                    rerank_history_counts=args.include_history_counts)
    if job_id is not None:
        expected["shard_job_id"] = job_id
    require_metadata(rows, **expected)
    check_coverage(rows, focal, dict.fromkeys(args.methods, "L5"))
    if not rows["checkpoint"].eq(rows["method"].map(checkpoint_ids(args))).all():
        raise ValueError("Shard checkpoint identities do not match requested adapters")
    audit_summary(rows)


def merge_shards(args, focal, *, job_id=None):
    import pandas as pd
    from slate_basket.evaluation.slate_store import load_slates

    expected = {shard_path(args, idx) for idx in range(args.num_shards)}
    actual = set(shard_path(args, 0).parent.glob("shard_*.parquet"))
    if actual != expected:
        raise ValueError(f"Missing shard files: {sorted(expected - actual)}; unexpected: {sorted(actual - expected)}")
    frames = []
    for idx in range(args.num_shards):
        rows = load_slates(shard_path(args, idx))
        validate_shard(rows, shard_slice(focal, args.num_shards, idx), args, idx, job_id=job_id)
        frames.append(rows)
    merged = pd.concat(frames, ignore_index=True)
    check_coverage(merged, focal, dict.fromkeys(args.methods, "L5"))
    return merged.sort_values(["method", "user_id", "order_id"], ignore_index=True)


def run_shard(args, job_id):
    import pandas as pd
    import torch
    from slate_basket.evaluation.slate_store import save_slates

    path = shard_path(args, args.shard_idx)
    with exclusive(args, f"infer-{args.shard_idx}", path):
        full, _ = eligible_cohort(args)
        focal = with_pools(args, shard_slice(full, args.num_shards, args.shard_idx), subset=args.num_shards > 1)
        models = checkpoint_ids(args)
        for method in set(args.methods) - {METHODS[0]}:
            checkpoint_config(args, method)
        items, names, sids = catalog(args, need_sids=bool(set(args.methods) & set(METHODS[2:])),
                                      need_names=any(m != METHODS[0] for m in args.methods))
        inputs = model_inputs(args, focal, histories_for(args, focal, subset=args.num_shards > 1), items)
        results = []
        for method in args.methods:
            torch.manual_seed(args.seed)
            rec = load_recommender(method, args, items, names, sids)
            results.append(generate_rows(args, method, models[method], focal, inputs, normal_generator(method, rec),
                                         synchronize=torch.cuda.synchronize))
            del rec
            gc.collect()
            torch.cuda.empty_cache()
            print(f"{method}: shard {args.shard_idx}, {len(focal):,} orders", flush=True)
        rows = pd.concat(results, ignore_index=True).assign(
            shard_idx=args.shard_idx, num_shards=args.num_shards, shard_job_id=job_id,
            infer_batch_size=args.infer_batch_size, rerank_history_counts=args.include_history_counts,
        )
        validate_shard(rows, focal, args, args.shard_idx, job_id=job_id)
        atomic(path, lambda tmp: save_slates(rows, tmp))
        print(f"PASS: wrote {path}", flush=True)


def publish(args, outputs, rows, evaluate_stored, extra, job_id):
    from slate_basket.evaluation.slate_store import load_slates, save_slates

    slate_path, table_path, summary_path = outputs
    # Evaluate a serialized candidate artifact before publishing any final filename.
    slate_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=slate_path.parent) as tmp:
        staged = Path(tmp) / slate_path.name
        save_slates(rows.assign(phase4_job_id=job_id, run_tag=args.run_tag), staged)
        table, report = evaluate_stored(load_slates(staged))
        os.link(staged, slate_path)
    report.update(identity(args), **extra, slate_path=str(slate_path), table_path=str(table_path),
                  slurm_job_id=job_id)
    atomic(table_path, lambda tmp: table.to_csv(tmp, index=False))
    atomic(summary_path, lambda tmp: tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                     encoding="utf-8"))
    return report


def run_merge(args, job_id):
    import pandas as pd

    outputs = paths(args)
    with exclusive(args, "merge", *outputs):
        focal, _ = eligible_cohort(args)
        l5 = merge_shards(args, focal, job_id=job_id if args.same_job_shards else None)
        focal = with_pools(args, focal)
        base = read_base(args, focal)
        levels = BASE_LEVELS | {m: "L5" for m in METHODS if m in args.methods}
        items = pd.read_parquet(proc_dir(args) / "items.parquet")
        histories = histories_for(args, focal)
        metric_inputs = metric_input(args, items)
        n = len(focal)

        def evaluate_stored(stored):
            checks = diagnostics(stored, focal)
            table, report = evaluate(stored, focal, histories, metric_inputs, levels, "BCT", args.methods)
            audit = {m: audit_summary(stored.loc[stored["method"].eq(m)]) for m in args.methods}
            table = table.join(pd.DataFrame.from_dict(audit, orient="index"), on="method")
            table["latency_source"] = table["method"].map(
                lambda m: "measured_batch_wall_ms_per_order" if m in args.methods else "stored_phase3_l4"
            )
            return table, dict(report, diagnostics=checks, l5_audit=audit)

        job_set = sorted(set(l5["shard_job_id"]))
        rows = pd.concat([base, l5], ignore_index=True)
        del base, l5
        publish(args, outputs, rows, evaluate_stored, dict(
            kind="sharded_inference", n_eligible_users=n, n_users=n, n_test_orders=n,
            num_shards=args.num_shards, shard_job_ids=job_set, checkpoints=checkpoint_ids(args),
            baseline_path=str(baseline_path(args)), base_tag="phase3_l4",
            infer_batch_size=args.infer_batch_size, rerank_history_counts=args.include_history_counts,
            latency_definition="L5: CUDA-synchronized batch wall time divided by actual batch size; no model load "
                               "or shared BCT scoring. Baselines: inherited stored latency.",
            audit_definition="Rerank's native invalid/duplicate counter includes invalid indices and exclusions; "
                             "its separate out-of-pool counter is not available.",
        ), job_id)
        verify_outputs(args, job_id=job_id)
        print(f"PASS: {len(levels)} methods × {n:,} orders; {outputs[1]}; {outputs[2]}", flush=True)


def verify_receipt(args, outputs, *, kind, levels, audits, rows_per_method, job_id=None):
    from pyarrow.parquet import ParquetFile

    slate_path, table_path, summary_path = outputs
    report = read_json(summary_path)
    n = rows_per_method
    fields = dict(identity(args), kind=kind, n_test_orders=n, n_users=n, n_bootstrap=N_BOOTSTRAP,
                  bootstrap_seed=BOOTSTRAP_SEED, slate_path=str(slate_path), table_path=str(table_path))
    if job_id is not None:
        fields["slurm_job_id"] = job_id
    if n <= 0 or not report.get("slurm_job_id") or any(report.get(k) != v for k, v in fields.items()):
        raise ValueError("Receipt job, identity, bootstrap or cohort does not match this run")
    meta = ParquetFile(slate_path)
    if (meta.metadata.num_rows != n * len(levels)
            or not set([*KEYS, "method", "slate", "latency_ms", *AUDIT]).issubset(meta.schema_arrow.names)):
        raise ValueError("Receipt stored-slate shape mismatch")
    # Check the artifact job/run/seed without loading any rows on the login node.
    for key, value in dict(phase4_job_id=report["slurm_job_id"], run_tag=args.run_tag, dataset=args.dataset,
                           pool_id=args.pool_tag, seed=args.seed, k=K).items():
        col = meta.schema.names.index(key)
        for i in range(meta.metadata.num_row_groups):
            stats = meta.metadata.row_group(i).column(col).statistics
            if stats is None or stats.null_count != 0 or stats.min != value or stats.max != value:
                raise ValueError(f"Receipt stored-slate provenance mismatch: {key}")
    methods = set(levels)
    audit_rows = report["l5_audit"]
    if set(audit_rows) != set(audits) or any(
        any(type(row[key]) is not int or row[key] < 0 for key in AUDIT)
        or row["fallback_slots"] > n * K
        or not math.isclose(row["fallback_rate"], row["fallback_slots"] / (n * K))
        or row["emitted_attempt_count"] != sum(row[key] for key in AUDIT[:3])
        for row in audit_rows.values()
    ):
        raise ValueError("Receipt audit counters do not match this run")
    if any(set(report[key]) != methods for key in ("methods", "latency", "diagnostics")):
        raise ValueError("Receipt method coverage mismatch")
    for check in report["diagnostics"].values():
        if (check["passed"] is not True or check["n_slates"] != n
                or any(check[k] != 0 for k in VIOLATIONS)
                or not 0 <= check["max_recall_hr_identity_err"] < 1e-12):
            raise ValueError("Receipt Appendix C.1 check did not pass")
    with table_path.open(newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    if len(rows) != len(methods) or {row["method"] for row in rows} != methods:
        raise ValueError("Receipt table method coverage mismatch")
    for row in rows:
        m = row["method"]
        if (row["level"] != levels[m] or int(row["k"]) != K or int(row["n_orders"]) != n
                or any(not 0 <= float(row[metric]) <= 1 or int(row[f"{metric}_n_users"]) != n
                       or not math.isclose(float(row[metric]), report["methods"][m][metric]["mean"], abs_tol=1e-12)
                       for metric in METRICS[:2])
                or any(not 0 <= float(row[key]) or not math.isfinite(float(row[key]))
                       or not math.isclose(float(row[key]), report["latency"][m][key], abs_tol=1e-12)
                       for key in ("p50_latency_ms", "p95_latency_ms", "mean_latency_ms"))):
            raise ValueError(f"Receipt table metrics/latency mismatch: {m}")
        for metric in METRICS:
            stats = report["methods"][m][metric]
            if int(row[f"{metric}_n_users"]) != stats["n_users"] or not 0 <= stats["n_users"] <= n:
                raise ValueError(f"Receipt metric eligibility mismatch: {m} {metric}")
            numbers = [stats[key] for key in ("mean", "ci_low", "ci_high")]
            if stats["n_users"] == 0:
                valid = all(value is None for value in numbers)
            else:
                valid = all(value is not None and 0 <= value <= 1 for value in numbers) and numbers[1] <= numbers[2]
            for key, value in zip(("", "_ci_low", "_ci_high"), numbers):
                field = row[metric + key]
                valid &= field == "" if value is None else bool(field) and math.isclose(
                    float(field), value, abs_tol=1e-12)
            if not valid:
                raise ValueError(f"Receipt metric interval mismatch: {m} {metric}")
    return report


def verify_outputs(args, *, job_id=None):
    from pyarrow.parquet import ParquetFile

    n = ParquetFile(proc_dir(args) / "users.parquet").metadata.num_rows
    report = verify_receipt(args, paths(args), kind="sharded_inference",
                            levels=BASE_LEVELS | dict.fromkeys(args.methods, "L5"),
                            audits=args.methods, rows_per_method=n, job_id=job_id)
    if (report["n_eligible_users"] != n or report["num_shards"] != args.num_shards
            or report["base_tag"] != "phase3_l4" or report["baseline_path"] != str(baseline_path(args))
            or report["checkpoints"] != checkpoint_ids(args)
            or report["infer_batch_size"] != args.infer_batch_size
            or report["rerank_history_counts"] != args.include_history_counts
            or report["paired_reference"] != "BCT"
            or set(report["paired_deltas"]) != set(args.methods)
            or (args.same_job_shards and report["shard_job_ids"] != [report["slurm_job_id"]])):
        raise ValueError("Receipt shard manifest or adapter identities mismatch")
    return report


def parse_args(argv=None):
    p = arg_parser(__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--shard-idx", type=int)
    mode.add_argument("--merge-shards", action="store_true")
    # --verify-only is shared with Table 10; check exclusivity below.
    p.add_argument("--num-shards", type=int, required=True)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--cat-checkpoint", type=Path)
    p.add_argument("--covrl-checkpoint", type=Path)
    p.add_argument("--include-history-counts", action="store_true", help="Step 2 rerank prompt setting")
    p.add_argument("--same-job-shards", action="store_true", help="Require shards from this Slurm allocation")
    args = p.parse_args(argv)
    validate_common(p, args)
    if sum((args.shard_idx is not None, args.merge_shards, args.verify_only)) != 1:
        p.error("Select exactly one of --shard-idx, --merge-shards or --verify-only")
    if (args.num_shards < 1 or (args.shard_idx is not None and not 0 <= args.shard_idx < args.num_shards)
            or len(set(args.methods)) != len(args.methods)):
        p.error("Invalid shard index/count or repeated method")
    for method, option in CHECKPOINT_OPTIONS.items():
        if method in args.methods and getattr(args, option) is None:
            p.error(f"--{option.replace('_', '-')} is required for {method}")
    return p, args


def main(argv=None):
    p, args = parse_args(argv)
    if args.verify_only:
        print(json.dumps(verify_outputs(args, job_id=os.getenv("EXPCTL_SLURM_JOB_ID")), allow_nan=False))
        return
    job_id = os.getenv("SLURM_JOB_ID")
    if not job_id:
        p.error("Step 4 inference and merge must run inside a Slurm allocation")
    if args.merge_shards:
        run_merge(args, job_id)
    else:
        import torch

        if not torch.cuda.is_available():
            p.error("A GPU is required for shard inference")
        if args.same_job_shards and torch.cuda.device_count() != 1:
            p.error("A managed shard must see exactly one GPU; check srun GPU binding")
        run_shard(args, job_id)


if __name__ == "__main__":
    main()
