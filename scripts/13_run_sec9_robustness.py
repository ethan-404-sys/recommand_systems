"""Table 11: freeze variant pools, score stored K=10 slates, and assemble receipts.

Run experiments and assembly on Slurm. Main rows read existing slates only.
The Complete Journey name ablation changes inference titles only: the SID map,
adapter, and numeric inputs stay fixed. It is not a de-memorization experiment.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SETTINGS = (
    "instacart_main",
    "instacart_three_extra_masks",
    "instacart_retriever_no_bct",
    "instacart_pool_500",
    "instacart_sequential_masking",
    "instacart_department_categories",
    "instacart_uncalibrated_coverage_greedy",
    "complete_journey_main",
    "complete_journey_anonymized_names",
    "online_retail_ii_recall",
)
IC_MAIN, EXTRA, NO_BCT, N500, SEQUENTIAL, DEPARTMENT, RAW, CJ_MAIN, ANON, OR_RECALL = SETTINGS
READ_ONLY_SLATES = {IC_MAIN, CJ_MAIN, OR_RECALL}
NEW_POOLS = {EXTRA, NO_BCT, N500, SEQUENTIAL}
BCT, CG, AR, L5 = METHODS = ("BCT", "Coverage-Greedy", "AR-Gen", "LLM-SID-Gen")
CG_CAL = "Coverage-Greedy (calibrated)"
L5_REAL = "LLM-SID-Gen (original names)"
LEVELS = dict(zip((*METHODS, CG_CAL, L5_REAL), ("L1", "L3", "L4", "L5", "L3", "L5")))
MAIN = "half_basket_main"
EXTRA_SEEDS = (101, 202, 303)
EXTRA_IDS = tuple(f"half_basket_extra_{i}" for i in (1, 2, 3))
SEED_IDS = tuple(f"half_basket_extra_{i}" for i in EXTRA_SEEDS)
SEQ = "half_basket_sequential"
KEYS = ["split", "user_id", "order_id", "mask_id"]
MASK_COLUMNS = [*KEYS, "observed_items", "target_items", "n_observed", "n_target"]
POOL_COLUMNS = [*KEYS, "pool_id", "candidate_pool"]
K = 10
N_BOOT = 2000
BOOT_SEED = 202602
METRICS = ("Recall@10", "CatCov@10")
ROLES = {"tuning", "calibration", "selection"}
VIOLATIONS = ("pool_violations", "obs_leak_violations", "dup_violations", "prefix_mono_violations")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--settings", nargs="+", choices=(*SETTINGS, "all"), default=["all"])
    p.add_argument("--assemble-table11", action="store_true", help="Require and merge all ten receipts")
    p.add_argument("--verify-only", action="store_true", help="Check receipts (and, with assembly, both table files)")
    p.add_argument("--expected-job-id", help="Optional allocation ownership check for setting receipts")
    p.add_argument("--run-tag", default="main", help="Write-once evidence namespace; use a fresh tag for a pilot")
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--max-test-orders", type=int, default=0, help="0 = all; otherwise stratified as in Step 2")
    p.add_argument("--base-slates-tag", default="phase3_l4")
    p.add_argument("--ic-l5-slates", type=Path, help="Stored main-pool SID slates; used for main, department and raw rows")
    p.add_argument("--cj-l5-slates", type=Path, help="Stored SID slates for Complete Journey main")
    p.add_argument("--or-l5-slates", type=Path, help="Stored SID slates for Online Retail II")
    p.add_argument("--ic-sft-checkpoint", type=Path, help="Optional SID adapter for the four new-input Instacart settings")
    p.add_argument("--cj-sft-checkpoint", type=Path, help="Required SID adapter for the matched CJ name ablation")
    p.add_argument("--model-dir", type=Path, help="Override adapter's local backbone path, only to relocate the same model")
    p.add_argument("--infer-batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=4, help="CPU threads for pool construction")
    p.add_argument("--tables-dir", type=Path, default=Path("outputs/tables"),
                   help="Table 11 destination; use an isolated location for pilot assembly")
    args = p.parse_args(argv)
    if len(set(args.settings)) != len(args.settings) or ("all" in args.settings and len(args.settings) != 1):
        p.error("list each setting once, or use 'all' alone")
    if args.settings == ["all"]:
        args.settings = list(SETTINGS)
    if args.assemble_table11 and set(args.settings) != set(SETTINGS):
        p.error("assembly requires all ten settings")
    if args.expected_job_id and (not args.verify_only or args.assemble_table11):
        p.error("--expected-job-id is only for verifying individual setting receipts")
    if min(args.seed, args.max_test_orders) < 0 or min(args.infer_batch_size, args.workers) < 1:
        p.error("seed and cap must be nonnegative; batch size and workers must be positive")
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", tag) for tag in (args.run_tag, args.base_slates_tag)):
        p.error("invalid run or slate tag")
    return args


def allocation(args):
    """Resource class, also used by the submit wrapper without loading the ML stack."""
    inference = set(args.settings) - READ_ONLY_SLATES
    if args.assemble_table11 or not inference:
        return "cpu"
    return "ic" if any(s.startswith("instacart_") for s in inference) else "cj"


def dataset_for(setting):
    return next(d for d in ("instacart", "complete_journey", "online_retail_ii") if setting.startswith(d + "_"))


def pool_spec(setting):
    return ("no_bct_N200", 200) if setting == NO_BCT else (
        ("main_N500", 500) if setting == N500 else ("main_N200", 200)
    )


def taxonomy(setting):
    if setting == DEPARTMENT:
        return "department", "coarse_category_id"
    dataset = dataset_for(setting)
    return {"instacart": "aisle", "complete_journey": "commodity",
            "online_retail_ii": "pseudo_category"}[dataset], "category_id"


def receipt_path(args, setting):
    return ROOT / "outputs/tables/sec9" / args.run_tag / f"seed{args.seed}" / f"{setting}.json"


def slate_path(args, dataset, setting):
    return ROOT / "outputs/slates" / dataset / "sec9" / args.run_tag / f"seed{args.seed}" / f"{setting}.parquet"


def input_pool_path(dataset):
    return ROOT / "data/pools" / dataset / "pools_main_N200.parquet"


def variant_pool_path(args, dataset, setting, tag):
    return ROOT / "data/pools" / dataset / "sec9" / args.run_tag / f"seed{args.seed}" / setting / f"pools_{tag}.parquet"


def base_slate_path(args, dataset):
    return ROOT / "outputs/slates" / dataset / f"slates_{args.base_slates_tag}_main_N200_seed{args.seed}.parquet"


def stored_l5_path(args, setting):
    if setting in {IC_MAIN, DEPARTMENT, RAW}:
        return args.ic_l5_slates
    return {CJ_MAIN: args.cj_l5_slates, OR_RECALL: args.or_l5_slates}.get(setting)


def sid_adapter(args, setting):
    if setting == ANON:
        return args.cj_sft_checkpoint
    return args.ic_sft_checkpoint if setting in NEW_POOLS else None


def publish(path, write):
    """Atomic, write-once publish, including under concurrent submissions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        write(staged)
        os.link(staged, path)


def write_json(path, obj):
    publish(path, lambda p: p.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8"))


def fresh(*paths):
    for path in paths:
        if path.exists():
            raise FileExistsError(f"Refusing to replace evidence: {path} (use a fresh --run-tag or --tables-dir)")


@lru_cache(maxsize=1)
def l5_stage():
    spec = importlib.util.spec_from_file_location("sec9_l5_stage", Path(__file__).with_name("09_run_l5_stage.py"))
    stage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stage)
    return stage


def read_masks(path, split, masks, users=None):
    import pandas as pd

    filters = [("split", "==", split), ("mask_id", "in", list(masks))]
    if users is not None:
        filters.append(("user_id", "in", list(users)))
    return pd.read_parquet(path, columns=MASK_COLUMNS, filters=filters)


def test_cohort(proc, users, setting, cap):
    path = proc / "masks.parquet"
    main = read_masks(path, "test", [MAIN])
    # Use the same exact sample rule as stored Step 2 L5 pilots.
    focal = l5_stage().select_test_cohort(main, users, cap)
    if setting not in {EXTRA, SEQUENTIAL}:
        return focal, (MAIN,), len(main)
    options = (*EXTRA_IDS, *SEED_IDS) if setting == EXTRA else (SEQ,)
    variants = read_masks(path, "test", options, focal["user_id"] if cap else None)
    found = set(variants["mask_id"])
    allowed = (EXTRA_IDS, SEED_IDS) if setting == EXTRA else ((SEQ,),)
    mask_ids = next((ids for ids in allowed if found == set(ids)), None)
    if mask_ids is None:
        raise ValueError(f"Incomplete or ambiguous source masks: {sorted(found)}")
    keys = ["split", "user_id", "order_id"]
    for mid in mask_ids:
        aligned = focal[keys].merge(variants.loc[variants["mask_id"].eq(mid), keys], how="outer",
                                    on=keys, validate="one_to_one", indicator=True)
        if not aligned["_merge"].eq("both").all():
            raise ValueError(f"{mid} must cover the same focal orders as {MAIN}")
    return variants.sort_values(KEYS).reset_index(drop=True), mask_ids, len(main)


def validate_masks(masks, catalog):
    if masks.empty or masks[KEYS].isna().any().any() or masks.duplicated(KEYS).any():
        raise ValueError("Missing or duplicate mask keys")
    for r in masks.itertuples(index=False):
        obs, tgt = set(r.observed_items), set(r.target_items)
        if (not obs or not tgt or obs & tgt or len(r.observed_items) != len(obs)
                or len(r.target_items) != len(tgt) or len(obs) != r.n_observed or len(tgt) != r.n_target
                or not (obs | tgt) <= catalog):
            raise ValueError(f"Invalid mask for {r.order_id}/{r.mask_id}")


def calibration_cohort(proc, users):
    eligible = users.loc[users["val_role"].eq("calibration"), "user_id"]
    cal = read_masks(proc / "masks.parquet", "val", [MAIN], eligible)
    # As in Step 4, singleton validation baskets do not have a main mask.
    if not cal["user_id"].is_unique or not cal["user_id"].isin(eligible).all() or cal.empty:
        raise ValueError("Expected a nonempty, unique, calibration-only validation cohort")
    return cal.sort_values(KEYS).reset_index(drop=True)


def histories_for(proc, test, cal):
    """Only train+val for test, train only for calibration; never read test baskets into features."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    test_hist = {u: {} for u in test["user_id"]}
    cal_hist = {u: {} for u in cal["user_id"]} if cal is not None else {}
    orders = pq.ParquetFile(proc / "orders.parquet")
    for batch in orders.iter_batches(columns=["split", "user_id", "items"]):
        batch = batch.filter(pc.or_(pc.equal(batch[0], "train"), pc.equal(batch[0], "val")))
        for split, user, items in zip(*(c.to_pylist() for c in batch.columns), strict=True):
            if user in test_hist:
                for item in items:
                    test_hist[user][item] = test_hist[user].get(item, 0) + 1
            if split == "train" and user in cal_hist:
                for item in items:
                    cal_hist[user][item] = cal_hist[user].get(item, 0) + 1
    if any(not h for source in (test_hist, cal_hist) for h in source.values()):
        raise ValueError("Missing pre-focal history")
    return {"test": test_hist, "val": cal_hist}


def read_pools(path, masks, tag, *, allow_missing=False):
    import pandas as pd

    filters = [("split", "in", masks["split"].unique().tolist()),
               ("mask_id", "in", masks["mask_id"].unique().tolist())]
    pools = pd.read_parquet(path, columns=POOL_COLUMNS, filters=filters)
    result = masks.merge(pools, on=KEYS, how="left", validate="one_to_one", sort=False)
    present = result["candidate_pool"].notna()
    if (not allow_missing and not present.all()) or not result.loc[present, "pool_id"].eq(tag).all():
        raise ValueError(f"Missing or mislabeled {tag} pools in {path}")
    return result


def validate_pools(rows, size, catalog):
    for r in rows.itertuples(index=False):
        pool = set(r.candidate_pool)
        if len(r.candidate_pool) != size or len(pool) != size or pool & set(r.observed_items) or not pool <= catalog:
            raise ValueError(f"Invalid frozen pool for {r.order_id}/{r.mask_id}, expected N={size}")


def build_pools(features, tag, size, histories, stats, *, bct, workers):
    """Build from IDs/observations only. No-BCT does not even call the BCT retriever."""
    import numpy as np
    from slate_basket.retrieval.pool_builder import build_candidate_pool_for_order

    include_bct = tag != "no_bct_N200"
    if include_bct != (bct is not None):
        raise ValueError("BCT retrieval presence must match the frozen pool specification")
    popular = np.argsort(-stats.item_order_counts, kind="stable").astype(np.int32)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        pools = []
        for start in range(0, len(features), 512):
            batch = features.iloc[start:start + 512]
            hf = [histories[s][u] for s, u in zip(batch["split"], batch["user_id"], strict=True)]
            obs = batch["observed_items"].tolist()
            if include_bct:
                ids, logits = bct.topk_catalog_batch(hf, obs, top_n=size + 50)
            else:
                ids = logits = [None] * len(batch)

            def one(inputs):
                h, o, i, s = inputs
                return build_candidate_pool_for_order(
                    h, o, stats, popular, pool_size=size, bct_top_items=i, bct_top_scores=s,
                )

            pools.extend(ex.map(one, zip(hf, obs, ids, logits, strict=True)))
    return features[KEYS].assign(pool_id=tag, candidate_pool=pools)


def freeze_pools(args, dataset, setting, focal, cal, histories, stats, bct, catalog):
    import pandas as pd

    tag, size = pool_spec(setting)
    masks = pd.concat([focal, cal], ignore_index=True) if setting in {NO_BCT, N500} else focal
    if setting in {EXTRA, SEQUENTIAL}:
        links = read_pools(input_pool_path(dataset), masks, tag, allow_missing=True)
        present = links["candidate_pool"].notna()
        if present.all():
            validate_pools(links, size, catalog)
            return links, input_pool_path(dataset), len(links)
    else:
        links = masks.assign(candidate_pool=None)
        present = links["candidate_pool"].notna()
    # Copy existing matching pools, build only absent rows, then freeze together.
    path = variant_pool_path(args, dataset, setting, tag)
    built = build_pools(links.loc[~present, [*KEYS, "observed_items"]], tag, size,
                       histories, stats(), bct=None if setting == NO_BCT else bct, workers=args.workers)
    frozen = pd.concat([links.loc[present, POOL_COLUMNS], built], ignore_index=True) if present.any() else built
    validate_pools(masks.merge(frozen, on=KEYS, validate="one_to_one"), size, catalog)
    publish(path, lambda p: frozen.to_parquet(p, index=False))
    result = read_pools(path, masks, tag)
    return result, path, int(present.sum())


def batches(rows, histories, size=512):
    for start in range(0, len(rows), size):
        batch = rows.iloc[start:start + size]
        yield batch, [histories[s][u] for s, u in zip(batch["split"], batch["user_id"], strict=True)], (
            batch["observed_items"].tolist()
        ), batch["candidate_pool"].tolist()


def checked_logits(model, history, observed, pools):
    import numpy as np

    logits = np.asarray(model.score_batch_candidates(history, observed, pools))
    if logits.shape != (len(pools), len(pools[0])) or not np.isfinite(logits).all():
        raise ValueError("Malformed or nonfinite BCT logits")
    return logits


def fit_calibration(cal, histories, bct):
    import numpy as np
    from slate_basket.calibration.isotonic import HitProbabilityCalibrator, raw_hit_probabilities

    if cal.empty or not cal["split"].eq("val").all() or not cal["mask_id"].eq(MAIN).all():
        raise ValueError("Calibration requires held-out main validation rows")
    model = HitProbabilityCalibrator()
    model.fit_expected_m(cal["n_observed"].to_numpy(), cal["n_target"].to_numpy())
    raw = np.empty((len(cal), len(cal.iloc[0]["candidate_pool"])), dtype=np.float64)
    labels = np.empty(raw.shape, dtype=bool)
    start = 0
    for batch, h, o, p in batches(cal, histories):
        for row, pool, scores in zip(batch.itertuples(index=False), p, checked_logits(bct, h, o, p), strict=True):
            raw[start] = raw_hit_probabilities(scores, model.get_expected_m(row.n_observed))
            targets = set(row.target_items)
            labels[start] = [item in targets for item in pool]
            start += 1
    report = model.fit_isotonic(raw.ravel(), labels.ravel())
    return model, {"split": "val", "val_role": "calibration", "mask": MAIN,
                   "n_orders": len(cal), **vars(report)}


def select_coverage(pool, logits, cats, *, calibrator, raw_sigmoid, n_observed):
    import numpy as np
    from scipy.special import expit
    from slate_basket.calibration.isotonic import raw_hit_probabilities
    from slate_basket.models.l3_rerank.coverage_greedy import coverage_greedy_select

    if raw_sigmoid:
        probs = expit(np.asarray(logits, dtype=np.float64))
    else:
        probs = calibrator.transform(raw_hit_probabilities(logits, calibrator.get_expected_m(n_observed)))
    return coverage_greedy_select(np.asarray(pool), probs, np.asarray([cats[i] for i in pool]), k=K)


def anonymous_catalog(items):
    """Only these three explicitly constructed columns can reach the anonymous model."""
    anon = items[["item_idx", "category_id"]].copy()
    anon["product_name"] = anon["item_idx"].map(lambda item: f"Item_{item}")
    names = {int(c): f"Category_{c}" for c in anon["category_id"].unique()}
    if not anon[["item_idx", "category_id"]].equals(items[["item_idx", "category_id"]]):
        raise ValueError("Anonymization changed numeric catalog features")
    return anon, names


def load_sid_arms(args, dataset, items, setting, adapter, device):
    from slate_basket.models.l5_llm.llm_sid_gen import LLMSIDGenRecommender
    from slate_basket.models.l5_llm.semantic_ids import load_semantic_ids

    adapter = (ROOT / adapter).resolve(strict=True)
    meta = json.loads((adapter / "slate_config.json").read_text(encoding="utf-8"))
    config = meta["config"]
    if config["seed"] != args.seed or "sft_parent" in meta:
        raise ValueError("Expected the same-seed SID SFT adapter, not a CovRL adapter")
    if not config["use_item_text"]:
        raise ValueError("A SID adapter that reads item titles is required")
    training = json.loads((adapter / "l5_training.json").read_text(encoding="utf-8"))
    if (training["val_role"] != "tuning" or training["model_path"] != config["model_path"]
            or training["config"].get("seed") != args.seed
            or any(config.get(key) != value for key, value in training["config"].items())):
        raise ValueError("Expected a matching, completed tuning-only SID training receipt")
    sids_path = ROOT / "data/semantic_ids" / dataset / "semantic_ids.parquet"
    sids, _ = load_semantic_ids(sids_path)
    if set(sids) != set(items["item_idx"]):
        raise ValueError("SID catalog and processed item IDs disagree")
    names = l5_stage().load_category_names(dataset, items, ROOT / "data/raw")
    inputs, category_names = anonymous_catalog(items) if setting == ANON else (items, names)
    model_path = str(ROOT / args.model_dir) if args.model_dir is not None else None
    rec = LLMSIDGenRecommender.load(adapter, inputs, sids, category_names=category_names,
                                    model_path=model_path, device=device)
    rec.config.batch_size = args.infer_batch_size
    arms = {L5: rec}
    if setting == ANON:
        # Same actual weights, tokenizer, vocabulary, history, pool and decoder.
        arms[L5_REAL] = LLMSIDGenRecommender(items, sids, rec.config, category_names=names,
                                             model=rec.model, tokenizer=rec.tokenizer)
    return arms, str(adapter), str(sids_path)


def stored_rows(path, focal, dataset, seed, methods, tag="main_N200"):
    import pandas as pd
    from slate_basket.evaluation.slate_store import REQUIRED_SLATE_COLUMNS

    rows = pd.read_parquet(path, columns=REQUIRED_SLATE_COLUMNS,
                           filters=[("split", "==", "test"), ("method", "in", list(methods)),
                                    ("mask_id", "in", focal["mask_id"].unique().tolist())])
    result = []
    for method in methods:
        frame = focal[KEYS].merge(rows.loc[rows["method"].eq(method)], on=KEYS,
                                  how="left", validate="one_to_one", sort=False)
        expected = {"dataset": dataset, "seed": seed, "pool_id": tag, "method": method, "level": LEVELS[method]}
        if any(not frame[col].eq(value).all() for col, value in expected.items()) or not frame["k"].ge(K).all():
            raise ValueError(f"Missing or mismatched {method} on the paired focal cohort in {path}")
        result.append(frame)
    return pd.concat(result, ignore_index=True)


def generate_rows(args, dataset, setting, test, histories, cats, tag, bct, ar, calibrator, arms, adapter, sync):
    import numpy as np
    import pandas as pd

    def rows(batch, method, checkpoint, slates, ms, passes, **audit):
        return batch[KEYS].assign(dataset=dataset, method=method, level=LEVELS[method], checkpoint=checkpoint,
                                  seed=args.seed, pool_id=tag, k=K, slate=slates, latency_ms=ms,
                                  forward_passes=passes, **audit)

    def timed(fn, n):
        sync()
        start = time.perf_counter()
        result = fn()
        sync()
        return result, (time.perf_counter() - start) * 1000 / n

    bct_id = f"bct_seed{args.seed}"
    chunks = []
    for batch, h, o, p in batches(test, histories):
        logits, ms = timed(lambda: checked_logits(bct, h, o, p), len(batch))
        if ar is not None:
            ranks = np.argsort(-logits, axis=1, kind="stable")[:, :K]
            chunks.append(rows(batch, BCT, bct_id, [[int(pool[i]) for i in idx] for pool, idx in zip(p, ranks)],
                               ms, 1))
            (slates, _), ar_ms = timed(lambda: ar.generate_slates_batch(h, o, p, k=K, beam_width=1), len(batch))
            chunks.append(rows(batch, AR, f"ar_gen_seed{args.seed}", slates, ar_ms, K))
        if setting != ANON:
            slates, cg_ms = timed(lambda: [
                select_coverage(pool, scores, cats, calibrator=calibrator, raw_sigmoid=setting == RAW,
                                n_observed=len(observed))
                for pool, scores, observed in zip(p, logits, o, strict=True)
            ], len(batch))
            chunks.append(rows(batch, CG, bct_id + ("+sigmoid" if setting == RAW else "+iso"), slates, ms + cg_ms, 1))
        for method, rec in arms.items():
            (slates, audits), gen_ms = timed(lambda: rec.generate_slates_batch(h, o, p, logits, k=K), len(batch))
            fallback = [a["fallback_slots"] for a in audits]
            if len(audits) != len(batch) or any(not 0 <= f <= K or a["constrained_generated_count"] + f != K
                                                for a, f in zip(audits, fallback, strict=True)):
                raise ValueError("Invalid L5 generation audit")
            chunks.append(rows(batch, method, adapter, slates, ms + gen_ms, None, fallback_slots=fallback))
    return pd.concat(chunks, ignore_index=True)


def paired_contrasts(methods):
    result = [(m, BCT) for m in (CG, AR, L5) if m in methods]
    if CG_CAL in methods:
        result.extend([(CG_CAL, BCT), (CG, CG_CAL)])
    if L5_REAL in methods:
        result.extend([(L5_REAL, BCT), (L5, L5_REAL)])
    return result


def summarize(scored, methods):
    """Average each user's masks first; draw shared bootstrap user indices across all outcomes."""
    import numpy as np

    by_user = scored.groupby(["user_id", "method"], observed=True)[list(METRICS)].mean().unstack("method")
    columns = [(metric, method) for metric in METRICS for method in methods]
    values = by_user.loc[:, columns].to_numpy()
    n, width = values.shape
    if n == 0 or not np.isfinite(values).all():
        raise ValueError("Bootstrap requires fully paired, finite user-level outcomes")
    draws = np.empty((N_BOOT, width))
    rng = np.random.default_rng(BOOT_SEED)
    block = max(1, 750_000 // n)
    for start in range(0, N_BOOT, block):
        stop = min(start + block, N_BOOT)
        idx = rng.integers(0, n, size=(stop - start, n), dtype=np.int32)
        for c in range(width):
            draws[start:stop, c] = values[idx, c].mean(axis=1)
    points = values.mean(axis=0)

    def interval(point, replicates):
        lo, hi = np.quantile(replicates, [0.025, 0.975])
        return {"estimate": float(point), "ci_low": float(lo), "ci_high": float(hi)}

    def outcome(metric, a, b=None):
        i = columns.index((metric, a))
        if b is None:
            return interval(points[i], draws[:, i])
        j = columns.index((metric, b))
        return interval((values[:, i] - values[:, j]).mean(), draws[:, i] - draws[:, j])

    estimates = {m: {metric: outcome(metric, m) for metric in METRICS} for m in methods}
    contrasts = {f"{a} - {b}": {metric: outcome(metric, a, b) for metric in METRICS}
                 for a, b in paired_contrasts(methods)}
    return estimates, contrasts


def evaluate(rows, test, cats, methods, expected_pool, dataset, seed):
    import pandas as pd
    from slate_basket.evaluation.diagnostics import run_pre_analysis_checks
    from slate_basket.evaluation.metrics import catcov_at_k, recall_at_k

    if set(rows["method"]) != set(methods) or any(not rows[c].eq(v).all() for c, v in (
        ("dataset", dataset), ("split", "test"), ("pool_id", expected_pool), ("seed", seed)
    )):
        raise ValueError("Stored slate method or run metadata mismatch")
    expected = pd.MultiIndex.from_frame(test[KEYS])
    for _, group in rows.groupby("method", sort=False):
        keys = pd.MultiIndex.from_frame(group[KEYS])
        if not keys.is_unique or len(keys) != len(expected) or not keys.isin(expected).all():
            raise ValueError("Slates do not cover exactly the same focal order/mask keys")
    if not rows["k"].ge(K).all() or any(len(s) < K for s in rows["slate"]):
        raise ValueError("Short stored slate")
    diagnostics = run_pre_analysis_checks(rows, test, test, k_check=K)
    if not all(d["passed"] for d in diagnostics.values()):
        raise ValueError(f"Appendix C.1 failed: {diagnostics}")
    aligned = rows[[*KEYS, "method", "slate"]].merge(test[[*KEYS, "target_items"]], on=KEYS, validate="many_to_one")
    records = []
    for r in aligned.itertuples(index=False):
        target = set(r.target_items)
        records.append((r.user_id, r.method, recall_at_k(r.slate, target, K), catcov_at_k(r.slate, target, cats, K)))
    estimates, contrasts = summarize(pd.DataFrame(records, columns=["user_id", "method", *METRICS]), methods)
    return estimates, contrasts, diagnostics


def run_setting(args, setting, device):
    import pandas as pd
    from slate_basket.evaluation.slate_store import save_slates

    dataset = dataset_for(setting)
    proc = ROOT / "data/processed" / dataset
    tag, size = pool_spec(setting)
    cat_label, cat_column = taxonomy(setting)
    receipt = receipt_path(args, setting)
    output = slate_path(args, dataset, setting)
    fresh(receipt)
    if setting not in READ_ONLY_SLATES:
        fresh(output)
    if setting in NEW_POOLS:
        fresh(variant_pool_path(args, dataset, setting, tag))
    items = pd.read_parquet(proc / "items.parquet")
    users = pd.read_parquet(proc / "users.parquet", columns=["user_id", "val_role"])
    if not users["user_id"].is_unique or users["user_id"].isna().any() or not users["val_role"].isin(ROLES).all():
        raise ValueError("Validation roles are not a disjoint user partition")
    if (items[["item_idx", cat_column]].isna().any().any() or set(items["item_idx"]) != set(range(len(items)))
            or not items["item_idx"].is_unique):
        raise ValueError("Invalid item/category catalog")
    cats = dict(zip(items["item_idx"], items[cat_column], strict=True))
    catalog = set(cats)
    focal, mask_ids, n_eligible = test_cohort(proc, users, setting, args.max_test_orders)
    validate_masks(focal, catalog)
    methods = list(METHODS[:3])
    sources = {}
    base = None
    if setting not in NEW_POOLS:
        path = base_slate_path(args, dataset)
        base = stored_rows(path, focal, dataset, args.seed, methods)
        sources["base_slates"] = str(path)
    if (path := stored_l5_path(args, setting)) is not None:
        path = ROOT / path
        methods.append(L5)
        l5_rows = stored_rows(path, focal, dataset, args.seed, [L5])
        base = pd.concat([base, l5_rows], ignore_index=True)
        sources["stored_l5_slates"] = str(path)
    pool_path = input_pool_path(dataset)
    reused_test = len(focal)
    cal_report = None
    calibration_pool_path = None
    invariance = None
    if setting in READ_ONLY_SLATES:
        test = read_pools(pool_path, focal, tag)
        rows = base
    else:
        from slate_basket.data.statistics import load_training_statistics
        from slate_basket.models.l1_independent.bct import BCTRecommender
        from slate_basket.models.l4_generative.ar_gen import ARGenRecommender

        cal = calibration_cohort(proc, users) if setting in {*NEW_POOLS, DEPARTMENT} else None
        if cal is not None:
            validate_masks(cal, catalog)
        histories = histories_for(proc, focal, cal)
        checkpoints = ROOT / "outputs/checkpoints" / dataset
        bct = BCTRecommender.load(checkpoints / f"bct_seed{args.seed}.pt", device=device)
        if bct.seed != args.seed or bct.n_items != len(items):
            raise ValueError("Mismatched BCT checkpoint seed/catalog")
        ar = None
        if setting in NEW_POOLS:
            all_rows, pool_path, reused_test = freeze_pools(
                args, dataset, setting, focal, cal, histories, lambda: load_training_statistics(proc), bct, catalog,
            )
            test = all_rows.loc[all_rows["split"].eq("test")].copy()
            ar = ARGenRecommender.load(checkpoints / f"ar_gen_seed{args.seed}.pt", device=device)
            if ar.seed != args.seed or ar.n_items != len(items):
                raise ValueError("Mismatched AR-Gen checkpoint seed/catalog")
        else:
            test = read_pools(pool_path, focal, tag)
        validate_pools(test, size, catalog)
        calibrator = None
        if cal is not None:
            calibration_pool_path = pool_path if setting in {N500, NO_BCT} else input_pool_path(dataset)
            cal_pools = (all_rows.loc[all_rows["split"].eq("val")].copy() if setting in {N500, NO_BCT}
                         else read_pools(calibration_pool_path, cal, "main_N200"))
            validate_pools(cal_pools, size, catalog)
            calibrator, cal_report = fit_calibration(cal_pools, histories, bct)
            cal_report["n_calibration_role_users"] = int(users["val_role"].eq("calibration").sum())
        arms = {}
        adapter = sid_adapter(args, setting)
        if setting == ANON and adapter is None:
            raise ValueError("--cj-sft-checkpoint is required for the Complete Journey name ablation")
        if adapter is not None:
            arms, adapter, sid_path = load_sid_arms(args, dataset, items, setting, adapter, device)
            methods.extend(arms)
            sources.update(sid_adapter=adapter, frozen_sids=sid_path, sid_sft_val_role="tuning")
        if device == "cuda":
            import torch
            sync = torch.cuda.synchronize
        else:
            def sync():
                pass
        generated = generate_rows(args, dataset, setting, test, histories, cats, tag, bct, ar,
                                  calibrator, arms, adapter, sync)
        if setting == DEPARTMENT:
            base = base.loc[~base["method"].eq(CG)]
        elif setting == RAW:
            base = base.assign(method=base["method"].replace({CG: CG_CAL}))
            methods.append(CG_CAL)
        # The three non-text models have one identical factual slate in both CJ
        # arms; they are not re-trained or exposed to either name representation.
        rows = generated if base is None else pd.concat([base, generated], ignore_index=True)
        rows["slate"] = rows["slate"].map(lambda s: list(s[:K]))
        rows["k"] = K
        publish(output, lambda p: save_slates(rows, p))
        rows = pd.read_parquet(output)
        sources["evaluated_slates"] = str(output)
        if setting == ANON:
            original = base.set_index([*KEYS, "method"])["slate"]
            saved = rows.loc[rows["method"].isin(METHODS[:3])].set_index([*KEYS, "method"])["slate"]
            if not original.index.equals(saved.index) or any(
                list(a[:K]) != list(b) for a, b in zip(original, saved, strict=True)
            ):
                raise ValueError("Anonymization changed a text-invariant slate")
            invariance = {"verified_identical_stored_prefixes": list(METHODS[:3]),
                          "intervention": "inference_titles_only",
                          "category_labels_replaced": True, "category_labels_used_in_basket_prompt": False,
                          "frozen_sid_mapping_and_adapter": True}
    if setting in READ_ONLY_SLATES:
        validate_pools(test, size, catalog)
    estimates, contrasts, diagnostics = evaluate(rows, test, cats, methods, tag, dataset, args.seed)
    fallback = {}
    if "fallback_slots" in rows:
        for method in (L5, L5_REAL):
            slots = rows.loc[rows["method"].eq(method), "fallback_slots"]
            if not slots.empty and slots.notna().all():
                fallback[method] = {"total_slots": int(slots.sum()), "orders_with_fallback": int((slots > 0).sum())}
    obj = {
        "schema_version": 1, "setting": setting, "dataset": dataset, "run_tag": args.run_tag, "seed": args.seed,
        "job_id": os.environ.get("SLURM_JOB_ID"), "k": K, "max_test_orders": args.max_test_orders,
        "base_slates_tag": args.base_slates_tag, "n_eligible_test_orders": n_eligible,
        "n_users": int(test["user_id"].nunique()), "n_masked_orders": len(test), "masks": list(mask_ids),
        "extra_mask_seeds": list(EXTRA_SEEDS) if setting == EXTRA else [],
        "taxonomy": cat_label, "category_column": cat_column, "pool_tag": tag, "pool_size": size,
        "retriever_components": ["personal_frequency", "item_copurchase"] + ([] if setting == NO_BCT else ["bct_score"]),
        "pool_path": str(pool_path), "reused_test_pools": reused_test, "sources": sources,
        "coverage_probability": "raw_bct_sigmoid" if setting == RAW else "appendix_b_isotonic",
        "calibration_pool_path": str(calibration_pool_path) if cal_report else None, "calibration": cal_report,
        "anonymization": invariance, "generation_fallback": fallback,
        "bootstrap": {"resamples": N_BOOT, "seed": BOOT_SEED, "ci": 0.95, "unit": "user", "paired": True,
                      "within_user_reduction": "mean"},
        "appendix_c1_passed": True, "appendix_c1": diagnostics, "metrics": estimates, "contrasts": contrasts,
    }
    validate_receipt(args, setting, obj)
    write_json(receipt, obj)
    print(f"{setting}: {obj['n_users']:,} users; {len(methods)} methods; Appendix C.1 PASS -> {receipt}", flush=True)


def validate_receipt(args, setting, r):
    dataset = dataset_for(setting)
    tag, size = pool_spec(setting)
    label, column = taxonomy(setting)
    components = ["personal_frequency", "item_copurchase"] + ([] if setting == NO_BCT else ["bct_score"])
    identity = {
        "schema_version": 1, "setting": setting, "dataset": dataset, "run_tag": args.run_tag, "seed": args.seed,
        "max_test_orders": args.max_test_orders, "base_slates_tag": args.base_slates_tag,
        "k": K, "pool_tag": tag, "pool_size": size, "taxonomy": label, "category_column": column,
        "retriever_components": components, "extra_mask_seeds": list(EXTRA_SEEDS) if setting == EXTRA else [],
        "coverage_probability": "raw_bct_sigmoid" if setting == RAW else "appendix_b_isotonic",
        "bootstrap": {"resamples": N_BOOT, "seed": BOOT_SEED, "ci": 0.95, "unit": "user", "paired": True,
                      "within_user_reduction": "mean"},
    }
    n = r["n_users"]
    eligible = r["n_eligible_test_orders"]
    mask_options = (list(EXTRA_IDS), list(SEED_IDS)) if setting == EXTRA else ([SEQ] if setting == SEQUENTIAL else [MAIN],)
    if (any(r.get(k) != v for k, v in identity.items()) or r["masks"] not in mask_options
            or type(n) is not int or type(eligible) is not int or n <= 0
            or n != min(eligible, args.max_test_orders or eligible)
            or r["n_masked_orders"] != n * len(r["masks"]) or r["appendix_c1_passed"] is not True
            or not 0 <= r["reused_test_pools"] <= r["n_masked_orders"]):
        raise ValueError(f"{setting}: invalid receipt identity, cohort or Appendix C.1 flag")
    cal = r["calibration"]
    if setting in {*NEW_POOLS, DEPARTMENT}:
        if (not cal or (cal["split"], cal["val_role"], cal["mask"]) != ("val", "calibration", MAIN)
                or not 0 < cal["n_orders"] <= cal["n_calibration_role_users"]
                or cal["n_samples"] != cal["n_orders"] * size
                or not all(0 <= cal[key] <= 1 for key in ("raw_brier", "calibrated_brier"))):
            raise ValueError(f"{setting}: invalid calibration evidence")
    elif cal is not None:
        raise ValueError(f"{setting}: unexpected calibration fit")
    methods = set(r["metrics"])
    required = set(METHODS[:3]) | ({CG_CAL} if setting == RAW else {L5, L5_REAL} if setting == ANON else set())
    if not required <= methods <= required | {L5} or set(r["appendix_c1"]) != methods:
        raise ValueError(f"{setting}: invalid method family")
    source = r["sources"]
    if (L5 in methods) != ("stored_l5_slates" in source or "sid_adapter" in source):
        raise ValueError(f"{setting}: missing or inconsistent L5 provenance")
    if "sid_adapter" in source and (source.get("sid_sft_val_role") != "tuning" or not source.get("frozen_sids")):
        raise ValueError(f"{setting}: missing SID training or vocabulary provenance")
    if (stored := stored_l5_path(args, setting)) is not None and source.get("stored_l5_slates") != str(ROOT / stored):
        raise ValueError(f"{setting}: receipt disagrees with requested stored L5 source")
    if (ckpt := sid_adapter(args, setting)) is not None and source.get("sid_adapter") != str((ROOT / ckpt).resolve()):
        raise ValueError(f"{setting}: receipt disagrees with requested SID adapter")
    if setting not in READ_ONLY_SLATES and source.get("evaluated_slates") != str(slate_path(args, dataset, setting)):
        raise ValueError(f"{setting}: missing generated slate provenance")
    if setting not in NEW_POOLS and source.get("base_slates") != str(base_slate_path(args, dataset)):
        raise ValueError(f"{setting}: missing main slate provenance")
    if setting == ANON:
        anon = r["anonymization"]
        if (not anon or anon["verified_identical_stored_prefixes"] != list(METHODS[:3])
                or anon["intervention"] != "inference_titles_only"
                or anon["frozen_sid_mapping_and_adapter"] is not True
                or anon["category_labels_replaced"] is not True
                or anon["category_labels_used_in_basket_prompt"] is not False):
            raise ValueError(f"{setting}: invalid anonymization evidence")
    for d in r["appendix_c1"].values():
        if (d["passed"] is not True or any(d[x] != 0 for x in VIOLATIONS) or d["n_slates"] != r["n_masked_orders"]
                or not 0 <= d["max_recall_hr_identity_err"] < 1e-12):
            raise ValueError(f"{setting}: invalid Appendix C.1 evidence")
    pairs = {f"{a} - {b}": (a, b) for a, b in paired_contrasts(methods)}
    if set(r["contrasts"]) != set(pairs):
        raise ValueError(f"{setting}: incomplete paired contrasts")
    for family, lower in (("metrics", 0), ("contrasts", -1)):
        for key, metrics in r[family].items():
            if set(metrics) != set(METRICS):
                raise ValueError(f"{setting}: missing metric")
            for metric, x in metrics.items():
                if set(x) != {"estimate", "ci_low", "ci_high"} or not all(
                    isinstance(v, (int, float)) and math.isfinite(v) and lower <= v <= 1 for v in x.values()
                ) or x["ci_low"] > x["ci_high"]:
                    raise ValueError(f"{setting}: malformed confidence interval")
                if family == "contrasts":
                    a, b = pairs[key]
                    effect = r["metrics"][a][metric]["estimate"] - r["metrics"][b][metric]["estimate"]
                    if not math.isclose(effect, x["estimate"], abs_tol=1e-12):
                        raise ValueError(f"{setting}: inconsistent paired estimate")
    return r


def read_receipt(args, setting, expected_job=None):
    path = receipt_path(args, setting)
    obj = validate_receipt(args, setting, json.loads(path.read_text(encoding="utf-8")))
    if expected_job is not None and obj["job_id"] != expected_job:
        raise ValueError(f"{setting}: receipt belongs to a different job")
    return obj


def table_fields(receipts):
    for r in receipts:
        common = {k: r[k] for k in ("setting", "dataset", "taxonomy", "pool_tag", "pool_size", "seed", "k",
                                     "n_users", "n_masked_orders", "max_test_orders", "appendix_c1_passed")}
        for family, kind in (("metrics", "method"), ("contrasts", "contrast")):
            for name, metrics in r[family].items():
                for metric, values in metrics.items():
                    yield dict(common, kind=kind, name=name, metric=metric, **values)


def assemble(args):
    import csv
    import io

    receipts = [read_receipt(args, setting) for setting in SETTINGS]
    for dataset in {r["dataset"] for r in receipts}:
        if len({(r["n_users"], r["n_eligible_test_orders"]) for r in receipts if r["dataset"] == dataset}) != 1:
            raise ValueError(f"Mismatched Table 11 cohort sizes for {dataset}")
    records = list(table_fields(receipts))
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    csv_text = buf.getvalue()
    summary = {
        "schema_version": 1, "table": "Table 11", "run_tag": args.run_tag, "seed": args.seed,
        "max_test_orders": args.max_test_orders, "n_settings": len(receipts), "n_csv_rows": len(records),
        "appendix_c1_passed": True,
        "missing_llm_settings": [r["setting"] for r in receipts if L5 not in r["metrics"]],
        "settings": {r["setting"]: r for r in receipts},
    }
    folder = ROOT / args.tables_dir
    table, metadata = folder / "table11_robustness.csv", folder / "table11_robustness_summary.json"
    if args.verify_only:
        if table.read_text(encoding="utf-8") != csv_text or json.loads(metadata.read_text(encoding="utf-8")) != summary:
            raise ValueError("Table 11 files disagree with the setting receipts")
    else:
        fresh(table, metadata)
        publish(table, lambda p: p.write_text(csv_text, encoding="utf-8"))
        write_json(metadata, summary)
    print(f"Table 11: {len(receipts)} valid settings; {len(records)} rows; Appendix C.1 PASS -> {table}", flush=True)


def main(argv=None):
    args = parse_args(argv)
    if args.assemble_table11:
        if not args.verify_only and not os.environ.get("SLURM_JOB_ID"):
            raise SystemExit("Assemble Table 11 on Slurm, never on the login node.")
        assemble(args)
    elif args.verify_only:
        for setting in args.settings:
            receipt = read_receipt(args, setting, expected_job=args.expected_job_id)
            print(f"{setting}: {receipt['n_users']:,} users; Appendix C.1 PASS; receipt valid")
    else:
        if not os.environ.get("SLURM_JOB_ID"):
            raise SystemExit("Run Section 9 experiments on Slurm, never on the login node.")
        if ANON in args.settings and args.cj_sft_checkpoint is None:
            raise SystemExit("--cj-sft-checkpoint is required for complete_journey_anonymized_names")
        device = "cpu"
        if allocation(args) != "cpu":
            import torch
            if not torch.cuda.is_available():
                raise SystemExit("The requested robustness setting(s) need a Slurm GPU.")
            device = "cuda"
        for setting in args.settings:
            print(f"Starting {setting} (seed={args.seed}, tag={args.run_tag})", flush=True)
            run_setting(args, setting, device)


if __name__ == "__main__":
    main()
