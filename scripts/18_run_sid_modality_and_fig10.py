"""Phase 10B: controlled four-token SID arms and a single-GPU serving frontier."""

from __future__ import annotations

import argparse
import fcntl
import gc
import importlib.util
import json
import math
import os
import sys
import time
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATASETS = ("online_retail_ii", "complete_journey", "instacart")
MODALITIES = ("text_only", "behavior_only", "text_behavior")
MODES = ("build_sids", "train_eval_sid", "fig10_benchmark")
K, SEED, POOL, MASK = 10, 13, "main_N200", "half_basket_main"
N_BOOTSTRAP, BOOTSTRAP_SEED = 2000, 202602
MODEL = ROOT / "data/models/Qwen2.5-1.5B-Instruct"
BGE = ROOT / "data/models/bge-base-en-v1.5"
BASELINES = {"BCT": "L1", "Coverage-Greedy": "L3"}
METRICS = ("recall", "catcov", "repeat_recall", "explore_recall")
BENCH_LEVELS = {
    "Pop": "L0", "GP-TopFreq": "L0", "TIFU-KNN": "L0", "BCT": "L1", "SASRec": "L1",
    "MMR": "L2", "DPP": "L2", "Coverage-Greedy": "L3", "Pairwise-Greedy": "L3", "Type-then-Item": "L3",
    "AR-Gen": "L4", "TIGER-Set": "L4", "DMSG-H": "L4", "DDBC-H": "L4",
    "LLM-Rerank": "L5", "LLM-Cat->Item": "L5", "LLM-SID-Gen": "L5", "LLM-SID-Gen+CovRL": "L5",
}
COST = "gpu_sec_per_1k_orders"
COST_DEFINITION = ("Mean synchronized online wall time × 1,000, expressed in seconds on one allocated GPU; "
                   "includes CPU work on the GPU node, not GPU kernel-active time. CPU-only arms launch no kernels.")


@lru_cache
def script(filename):
    spec = importlib.util.spec_from_file_location(filename.replace(".py", ""), ROOT / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def common():
    return script("11_run_l5_sharded_infer.py")


def options(args, **kwargs):
    return SimpleNamespace(dataset=args.dataset, seed=args.seed, pool_tag=POOL, **kwargs)


def proc(args):
    return ROOT / "data/processed" / args.dataset


def out(args, kind):
    return ROOT / "outputs" / kind / args.dataset


def ckpt(args, modality):
    return out(args, "checkpoints") / f"step10b_sid_{modality}_seed{args.seed}"


def sid_dir(args, modality):
    return ROOT / "data/semantic_ids" / args.dataset / f"modality_{modality}"


def catalog(args):
    import numpy as np
    import pandas as pd

    items = pd.read_parquet(proc(args) / "items.parquet").sort_values("item_idx").reset_index(drop=True)
    if items.empty or not np.array_equal(items["item_idx"], np.arange(len(items))):
        raise ValueError("Expected contiguous catalog item_idx matching the BCT embeddings")
    return items


def sid_catalog(args, items):
    """Keep eval categories frozen, but exclude full-period OR2 pseudo-labels from strict training."""
    import pandas as pd
    from slate_basket.models.l5_llm.sid_modalities import train_only_titles

    fallback = None
    if args.train_only_titles:
        raw_cols = ["Customer ID", "Invoice", "StockCode", "Description", "Quantity", "Price"]
        raw = pd.read_csv(ROOT / "data/raw/online_retail_ii/online_retail_II.csv", usecols=raw_cols,
                          dtype=dict.fromkeys(raw_cols[:4], str), keep_default_na=False)
        orders = pd.read_parquet(proc(args) / "orders.parquet", columns=["split", "user_id", "order_id", "items"],
                                 filters=[("split", "==", "train")])
        items, fallback = train_only_titles(items, raw, orders)
        names = dict.fromkeys(items["category_id"].unique(), "Category withheld")
        text = items[["product_name"]]
    else:
        names = common().stage().load_category_names(args.dataset, items, ROOT / "data/raw")
        text = items.assign(category_name=items["category_id"].map(names))
    missing = items["product_name"].fillna("").str.strip().eq("")
    if missing.any():
        items = items.assign(product_name=items["product_name"].where(
            ~missing, "Catalog item " + items["item_idx"].astype(str)))
        text = text.assign(product_name=items["product_name"])
    return items, names, text, fallback


def sid_source(args):
    return dict(dataset=args.dataset, train_only_titles=args.train_only_titles, text_weight=args.text_weight,
                title_source=("train_invoice_modal_description_stockcode_fallback" if args.train_only_titles else
                              "legacy_full_period_catalog" if args.dataset == "online_retail_ii" else "catalog"),
                text_model=BGE.name, behavior_checkpoint="bct_seed13.pt",
                training_count_source="train_stats.npz:item_order_counts")


def load_sid(args, items, modality):
    import numpy as np
    from slate_basket.models.l5_llm.sid_modalities import CODEBOOK_SIZE, load_modality_sids

    mapping, receipt = load_modality_sids(sid_dir(args, modality), modality=modality, expected_items=items["item_idx"])
    with np.load(proc(args) / "train_stats.npz") as stats:
        counts = stats["item_order_counts"]
    if counts.shape != (len(items),) or counts.dtype.kind not in "iu" or (counts < 0).any():
        raise ValueError("Invalid train-only count vector")
    n_cold = int((counts == 0).sum())
    require(receipt, **sid_source(args), codebook_size=CODEBOOK_SIZE,
            n_cold_items=n_cold, cold_item_share=n_cold / len(items))
    return mapping, receipt


def require(record, **expected):
    if mismatch := {key: value for key, value in expected.items() if record.get(key) != value}:
        raise ValueError(f"Receipt does not match expected fields: {mismatch}")


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@contextmanager
def lock(args, label, *, wait=False):
    logs = ROOT / "outputs/logs"
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / f"step10b-{args.dataset}-{label}.lock").open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        yield


def require_new(*paths):
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Phase 10B will not overwrite {path}")


def build_sids(args, job_id):
    import numpy as np
    import torch
    from slate_basket.models.l5_llm.semantic_ids import encode_item_texts
    from slate_basket.models.l5_llm.sid_modalities import build_modality_sids, save_modality_sids

    with lock(args, "build-sids"):
        require_new(*(sid_dir(args, m) for m in args.modalities))
        items = catalog(args)
        with np.load(proc(args) / "train_stats.npz") as stats:
            counts = stats["item_order_counts"]
        if len(counts) != len(items):
            raise ValueError("Train-only counts do not align with the catalog")
        text = behavior = fallback = None
        if set(args.modalities) - {"behavior_only"}:
            _, _, title_data, fallback = sid_catalog(args, items)
            text = encode_item_texts(title_data, BGE, batch_size=64, device="cuda")
            torch.cuda.empty_cache()
        if set(args.modalities) - {"text_only"}:
            frozen = torch.load(out(args, "checkpoints") / "bct_seed13.pt", map_location="cpu", weights_only=True)
            require(frozen, seed=13, n_items=len(items))
            behavior = frozen["state_dict"]["item_emb.weight"][:len(items)].float().numpy()
        for modality in args.modalities:
            mapping, receipt = build_modality_sids(modality, items["item_idx"], counts, text=text, behavior=behavior,
                                                  text_weight=args.text_weight)
            save_modality_sids(sid_dir(args, modality), mapping, {
                **receipt, **sid_source(args), "n_stockcode_title_fallback": fallback if modality != "behavior_only" else None,
                "slurm_job_id": job_id,
            })
    verify_sids(args, job_id)


def verify_sids(args, job_id=None):
    items = catalog(args)
    for modality in args.modalities:
        _, receipt = load_sid(args, items, modality)
        if job_id is not None:
            require(receipt, slurm_job_id=job_id)
        print(f"PASS {modality}: {receipt['n_items']} items; {receipt['n_cold_items']} cold "
              f"({receipt['cold_item_share']:.2%}); collision "
              f"{receipt['pre_disambiguation_collision_rate']:.2%} → "
              f"{receipt['post_disambiguation_collision_rate']:.2%}; {sid_dir(args, modality)}", flush=True)


def cohort(args, cap=0, *, pools=True):
    shared = common()
    focal, users = shared.eligible_cohort(options(args))
    if cap:
        focal = shared.stage().select_test_cohort(focal.drop(columns="val_role"), users, cap)
    return (shared.with_pools(options(args), focal, subset=bool(cap)) if pools else focal), users


def train_settings(args):
    return dict(seed=args.seed, epochs=3, alignment_epochs=2, alignment_examples=0,
                sft_examples={"online_retail_ii": 0, "complete_journey": 60000, "instacart": 80000}[args.dataset],
                train_batch_size=16, gradient_accumulation_steps=1, learning_rate=2e-4, batch_size=1,
                bf16=True, include_history_counts=False, max_target_sids=K, max_new_tokens=128)


def fit_adapter(args, items, names, mapping, users, path):
    import pandas as pd
    import torch
    from slate_basket.models.l5_llm import llm_cat_item as cat, llm_sid_gen as sid

    settings = train_settings(args)
    torch.manual_seed(args.seed)
    rec = sid.LLMSIDGenRecommender(
        items, mapping, sid.LLMSIDGenConfig(**settings, model_path=str(MODEL), device="cuda"), category_names=names)
    tuning = users.loc[users["val_role"].eq("tuning")]
    val = pd.read_parquet(proc(args) / "masks.parquet", filters=[
        ("split", "==", "val"), ("mask_id", "==", MASK), ("user_id", "in", tuning["user_id"].tolist()),
    ])
    orders = pd.read_parquet(proc(args) / "orders.parquet", columns=["split", "user_id", "order_seq", "items"],
                             filters=[("split", "==", "train")])
    train, val = rec.build_sft_examples(orders, val, tuning)
    del orders
    aligned = rec.build_alignment_examples()
    if len(aligned) != 2 * len(items):
        raise ValueError("Alignment must cover every catalog item in both directions")
    tokens = rec._prepare_vocabulary()
    rec.model = cat._adapter(rec.model, rec.config, token_indices=tokens,
                             adapt_head=not rec.model.config.tie_word_embeddings)
    alignment = cat._make_dataset(rec.tokenizer, aligned, rec.config.max_seq_length)
    if len(alignment) != len(aligned):
        raise ValueError("Tokenization changed the full alignment cohort")
    cat._train_stage(rec.model, rec.tokenizer, rec.config, alignment, epochs=settings["alignment_epochs"])
    del aligned, alignment
    training = common().stage()._fit_tuning_stage(rec, train, val, rec._encode_basket_target)
    rec.save(path)
    return dict(training, config=settings, model=str(MODEL), val_role="tuning", n_alignment_examples=2 * len(items))


def read_arm_checkpoint(args, modality, items, mapping, sid_receipt):
    from slate_basket.models.l5_llm.sid_modalities import verify_adapter_sid_mapping

    path = ckpt(args, modality)
    verify_adapter_sid_mapping(path, mapping)
    for name in ("adapter_config.json", "adapter_model.safetensors", "slate_config.json"):
        if not (path / name).is_file():
            raise FileNotFoundError(path / name)
    receipt = common().read_json(path / "step10b_training.json")
    require(receipt, modality=modality, sid=sid_receipt, config=train_settings(args), model=str(MODEL),
            val_role="tuning", n_alignment_examples=2 * len(items))
    saved = common().read_json(path / "slate_config.json")["config"]
    require(saved, **train_settings(args), model_path=str(MODEL))
    return receipt


def arm_paths(args, modality):
    key = f"sid_{modality}_seed{args.seed}"
    # Capped smoke artifacts don't collide with full-cohort results or retrain the adapter.
    key += f"_n{args.max_orders}" if args.max_orders else ""
    return (out(args, "slates") / "step10b" / f"slates_{key}.parquet",
            out(args, "tables") / "step10b" / f"table_{key}.csv",
            out(args, "tables") / "step10b" / f"receipt_{key}.json")


def sid_methods(args, modality):
    return [modality] + ([modality + "_exact4tok"] if args.eval_exact4tok else [])


def diagnostics(rows, focal, levels, *, exact=True):
    from slate_basket.evaluation.diagnostics import run_pre_analysis_checks

    common().check_coverage(rows, focal, levels, exact=exact)
    checks = run_pre_analysis_checks(rows, focal, focal, k_check=K, expected_keys=focal)
    if set(checks) != set(levels) or not all(row["passed"] and row["n_slates"] == len(focal) for row in checks.values()):
        raise ValueError(f"Appendix C.1 failed: {checks}")
    return checks


def identity(args):
    return dict(dataset=args.dataset, seed=args.seed, pool_tag=POOL, mask_id=MASK, k=K)


def stored_identity(args):
    return dict(dataset=args.dataset, seed=args.seed, pool_id=POOL, k=K)


def eval_identity(args):
    return dict(identity(args), max_orders=args.max_orders, eval_exact4tok=args.eval_exact4tok,
                repetition_penalty=args.repetition_penalty)


def run_sid(args, job_id):
    import pandas as pd
    import torch
    from slate_basket.evaluation.slate_store import load_slates, save_slates
    from slate_basket.models.l5_llm.llm_sid_gen import LLMSIDGenRecommender

    modality = args.modality
    paths = arm_paths(args, modality)
    path = ckpt(args, modality)
    shared = common()
    decode = script("12_run_l5_ablations.py")
    with lock(args, f"{modality}-seed{args.seed}"):
        require_new(*paths)
        items = catalog(args)
        mapping, sid_receipt = load_sid(args, items, modality)
        focal, users = cohort(args, args.max_orders)
        histories = shared.histories_for(options(args), focal, subset=bool(args.max_orders))
        prompt_items, names, _, _ = sid_catalog(args, items)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as tmp:
                staged = Path(tmp) / "adapter"
                training = fit_adapter(args, prompt_items, names, mapping, users, staged)
                write_json(staged / "step10b_training.json", dict(training, modality=modality, sid=sid_receipt,
                                                                 slurm_job_id=job_id))
                staged.rename(path)
            gc.collect()
            torch.cuda.empty_cache()
        training = read_arm_checkpoint(args, modality, items, mapping, sid_receipt)
        inputs = shared.model_inputs(options(args), focal, histories, items)
        rec = LLMSIDGenRecommender.load(path, prompt_items, mapping, category_names=names,
                                        model_path=str(MODEL), device="cuda")
        rec.model.eval()
        generators = {modality: decode.greedy_decoder(rec, args.repetition_penalty)}
        if args.eval_exact4tok:
            generators[modality + "_exact4tok"] = decode.exact_decoder(rec, keep_prefix=False, chunk_size=32)
        rows = pd.concat([
            shared.generate_rows(options(args, infer_batch_size=1, run_tag="step10b"), method, path.name,
                                 focal, inputs, gen, synchronize=torch.cuda.synchronize)
            for method, gen in generators.items()
        ], ignore_index=True).assign(slurm_job_id=job_id)
        del rec, inputs, generators
        torch.cuda.empty_cache()
        levels = dict.fromkeys(sid_methods(args, modality), "L5")
        slate_path, table_path, receipt_path = paths
        with TemporaryDirectory(dir=ROOT / "outputs") as tmp:
            staged = Path(tmp) / slate_path.name
            save_slates(rows, staged)
            del rows
            stored = load_slates(staged)
            checks = diagnostics(stored, focal, levels)
            table, base_checks = sid_table(args, stored, focal, histories, items)
            receipt = dict(eval_identity(args), modality=modality, training=training, slurm_job_id=job_id,
                           n_orders=len(focal), diagnostics=checks | base_checks, n_bootstrap=N_BOOTSTRAP,
                           bootstrap_seed=BOOTSTRAP_SEED, primary_metric="recall",
                           metric_taxonomy=taxonomy(args), latency_scope="decoder only; synchronized batch_size=1")
            shared.atomic(slate_path, lambda p: staged.replace(p))
            shared.atomic(table_path, lambda p: table.to_csv(p, index=False))
            shared.atomic(receipt_path, lambda p: write_json(p, receipt))
    verify_arm(args, modality, job_id=job_id)


def taxonomy(args):
    return {"online_retail_ii": "frozen pseudo-category", "instacart": "aisle",
            "complete_journey": "commodity (stored Complete Journey category_id)"}[args.dataset]


def paired_metrics(data, *, n_bootstrap=N_BOOTSTRAP):
    """Sample users once per replicate for all methods/metrics, retaining undefined slices."""
    import numpy as np
    from threadpoolctl import threadpool_limits

    eligible = np.isfinite(data)
    if not len(data) or not eligible[:, :, :2].all() or np.isinf(data).any() or not (eligible == eligible[:, :1]).all():
        raise ValueError("Invalid or unpaired eligibility in stored-slate scores")
    n, n_methods, n_metrics = data.shape
    totals = np.nan_to_num(data).reshape(n, -1)
    valid = eligible[:, 0].astype(float)

    def means(sums, counts):
        sums = sums.reshape(-1, n_methods, n_metrics)
        return np.divide(sums, counts[:, None, :], out=np.full_like(sums, np.nan), where=counts[:, None, :] > 0)

    point = means(totals.sum(axis=0), valid.sum(axis=0, keepdims=True))[0]
    draws = np.empty((n_bootstrap, n_methods, n_metrics))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    with threadpool_limits(limits=2, user_api="blas"):
        for start in range(0, n_bootstrap, 32):
            size = min(32, n_bootstrap - start)
            weights = np.stack([np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(size)]).astype(float)
            draws[start:start + size] = means(weights @ totals, weights @ valid)
    return point, draws, valid.sum(axis=0).astype(int)


def sid_table(args, stored, focal, histories, items):
    import numpy as np
    import pandas as pd
    from slate_basket.analysis.study1_misalignment import score_stored_slates

    shared = common()
    base = shared.read_base(options(args), focal, BASELINES, subset=bool(args.max_orders))
    base_checks = diagnostics(base, focal, BASELINES)
    cats, prices, stats = shared.metric_input(options(args), items)
    levels = {**BASELINES, **dict.fromkeys(stored["method"].unique(), "L5")}
    raw = pd.concat([base, stored], ignore_index=True)
    data, records = [], []
    for method, level in levels.items():
        rows = raw.loc[raw["method"].eq(method)]
        scored = score_stored_slates(rows, focal, cats, histories, stats, item_to_price=prices, k=K)
        data.append(scored.set_index("user_id", verify_integrity=True).loc[focal["user_id"], list(METRICS)].to_numpy())
        times = rows["latency_ms"].to_numpy(dtype=float)
        if not np.isfinite(times).all() or (times < 0).any():
            raise ValueError(f"Invalid latency for {method}")
        records.append(dict(dataset=args.dataset, seed=args.seed, k=K, n_orders=len(focal), method=method, level=level,
                            decoder=("exact4tok_noprefix" if method.endswith("_exact4tok") else "greedy_trie")
                            if level == "L5" else "stored_baseline",
                            repetition_penalty=(1.0 if method.endswith("_exact4tok") else args.repetition_penalty)
                            if level == "L5" else None,
                            p50_latency_ms=float(np.median(times)), latency_source="decoder_measured" if level == "L5"
                            else "stored_baseline", fallback_rate=shared.audit_summary(rows)["fallback_rate"]
                            if level == "L5" else None))
    point, draws, n_users = paired_metrics(np.stack(data, axis=1).astype(float))

    def add_interval(row, label, value, sample):
        row[label] = value if np.isfinite(value) else None
        sample = sample[np.isfinite(sample)]
        row[label + "_ci_low"], row[label + "_ci_high"] = np.quantile(sample, [.025, .975]) if len(sample) else (None, None)

    methods = list(levels)
    for i, (method, row) in enumerate(zip(methods, records, strict=True)):
        text = "text_only_exact4tok" if method.endswith("_exact4tok") else "text_only"
        for j, metric in enumerate(METRICS):
            add_interval(row, metric, point[i, j], draws[:, i, j])
            row[metric + "_n_users"] = n_users[j]
            if row["level"] == "L5":
                for label, ref in (("text_only", text), ("bct", "BCT"), ("coverage_greedy", "Coverage-Greedy")):
                    if ref in levels:
                        r = methods.index(ref)
                        add_interval(row, f"delta_{metric}_vs_{label}", point[i, j] - point[r, j],
                                     draws[:, i, j] - draws[:, r, j])
    return pd.DataFrame(records), base_checks


def verify_arm(args, modality, *, job_id=None, focal=None, items=None, return_rows=False):
    import numpy as np
    import pandas as pd
    from slate_basket.evaluation.slate_store import load_slates

    if focal is None:
        focal, _ = cohort(args, args.max_orders)
    if items is None:
        items = catalog(args)
    mapping, sid_receipt = load_sid(args, items, modality)
    training = read_arm_checkpoint(args, modality, items, mapping, sid_receipt)
    slate_path, table_path, receipt_path = arm_paths(args, modality)
    receipt = common().read_json(receipt_path)
    require(receipt, **eval_identity(args), modality=modality, n_orders=len(focal), training=training,
            n_bootstrap=N_BOOTSTRAP, bootstrap_seed=BOOTSTRAP_SEED, metric_taxonomy=taxonomy(args))
    if job_id is not None:
        require(receipt, slurm_job_id=job_id)
    rows = load_slates(slate_path)
    common().require_metadata(rows, **stored_identity(args), checkpoint=ckpt(args, modality).name,
                              run_tag="step10b", slurm_job_id=receipt["slurm_job_id"])
    levels = dict.fromkeys(sid_methods(args, modality), "L5")
    checks = diagnostics(rows, focal, levels)
    require({m: receipt["diagnostics"][m] for m in levels}, **checks)
    if set(receipt["diagnostics"]) != (levels | BASELINES).keys():
        raise ValueError("Arm receipt is missing paired baseline diagnostics")
    for m in BASELINES:
        require(receipt["diagnostics"][m], passed=True, n_slates=len(focal))
    tab = pd.read_csv(table_path)
    common().require_metadata(tab, dataset=args.dataset, seed=args.seed, k=K, n_orders=len(focal))
    if set(tab.method) != (levels | BASELINES).keys() or not tab.method.is_unique or not np.isfinite(
            tab[["recall", "catcov", "p50_latency_ms"]]).all().all():
        raise ValueError(f"Invalid arm table: {table_path}")
    for method, group in rows.groupby("method"):
        result = tab.set_index("method").loc[method]
        if (not math.isclose(result["fallback_rate"], common().audit_summary(group)["fallback_rate"])
                or not math.isclose(result["p50_latency_ms"], group["latency_ms"].median())):
            raise ValueError(f"Arm table audit or p50 does not match stored slates: {method}")
    print(f"PASS {modality}: {len(focal):,} paired orders, Appendix C.1; {table_path}", flush=True)
    return (rows, receipt) if return_rows else receipt


def aggregate_paths(args):
    suffix = (f"_seed{args.seed}" if args.seed != SEED else "") + (f"_n{args.max_orders}" if args.max_orders else "")
    stem = out(args, "tables") / f"table_sid_modality_{args.dataset}{suffix}"
    return stem.with_suffix(".csv"), stem.with_suffix(".json")


def aggregate(args, job_id=None, *, verify=False):
    import numpy as np
    import pandas as pd

    focal, _ = cohort(args, args.max_orders)
    items = catalog(args)
    pairs = [verify_arm(args, m, focal=focal, items=items, return_rows=True) for m in MODALITIES]
    budget = ("config", "n_alignment_examples", "n_train_examples", "n_tuning_examples")
    if any(any(r["training"][k] != pairs[0][1]["training"][k] for k in budget) for _, r in pairs[1:]):
        raise ValueError("SID arms differ in training budget or eligible examples")
    paths = aggregate_paths(args)
    methods = BASELINES.keys() | {name for m in MODALITIES for name in sid_methods(args, m)}
    metadata = dict(eval_identity(args), n_orders=len(focal), n_bootstrap=N_BOOTSTRAP, bootstrap_seed=BOOTSTRAP_SEED,
                    primary_metric="recall", metric_taxonomy=taxonomy(args),
                    arm_jobs={m: pair[1]["slurm_job_id"] for m, pair in zip(MODALITIES, pairs, strict=True)})
    if verify:
        record = common().read_json(paths[1])
        require(record, **metadata)
        if job_id is not None:
            require(record, slurm_job_id=job_id)
        tab = pd.read_csv(paths[0])
        if set(tab.method) != methods or not tab.method.is_unique or not tab.n_orders.eq(len(focal)).all():
            raise ValueError("Aggregate table methods/cohort differ")
        mandatory = ["recall", "catcov"]
        ci_columns = [f"delta_{metric}_vs_{ref}{suffix}" for metric in mandatory
                      for ref in ("text_only", "bct", "coverage_greedy") for suffix in ("", "_ci_low", "_ci_high")]
        if not (np.isfinite(tab[mandatory]).all().all()
                and np.isfinite(tab.loc[tab.level.eq("L5"), ci_columns]).all().all()):
            raise ValueError("Missing paired aggregate results")
    else:
        with lock(args, f"aggregate-seed{args.seed}"):
            require_new(*paths)
            histories = common().histories_for(options(args), focal, subset=bool(args.max_orders))
            table, base_checks = sid_table(
                args, pd.concat([rows for rows, _ in pairs], ignore_index=True), focal, histories, items,
            )
            if any(r["diagnostics"][m] != base_checks[m] for _, r in pairs for m in BASELINES):
                raise ValueError("Paired baseline diagnostics changed after individual arms ran")
            common().atomic(paths[0], lambda p: table.to_csv(p, index=False))
            common().atomic(paths[1], lambda p: write_json(p, dict(metadata, slurm_job_id=job_id)))
    print(f"PASS all three modality arms; {paths[0]}", flush=True)


def table5_source(args, n_full):
    """Read only the canonical single-seed, full-cohort verified Table 5."""
    import numpy as np
    import pandas as pd

    if args.dataset == "instacart":
        stem, receipt = "table5_phase4_l5_qwen1p5b_full108k", "l5_sharded_summary_qwen1p5b_full108k"
    else:
        stem, receipt = "table5_l5_covrl_stage_qwen1p5b_full", "l5_covrl_summary_qwen1p5b_full"
    path = out(args, "tables") / f"{stem}_{args.dataset}.csv"
    source = out(args, "tables") / f"{receipt}_{args.dataset}.json"
    record = common().read_json(source)
    require(record, **identity(args), n_test_orders=n_full, n_users=n_full, table_path=str(path), base_tag="phase3_l4")
    tab = pd.read_csv(path)
    if not tab.method.is_unique or set(tab.method) != (BENCH_LEVELS.keys() | {"AR-Static"}):
        raise ValueError("Table 5 is not the verified full-cohort 18 methods + AR-Static")
    tab = tab.set_index("method").loc[list(BENCH_LEVELS)]
    if not tab["k"].eq(K).all() or not tab["n_orders"].eq(n_full).all():
        raise ValueError("Table 5 is not full-cohort at K=10")
    for method, row in tab.iterrows():
        if row["level"] != BENCH_LEVELS[method]:
            raise ValueError(f"Table 5 level mismatch: {method}")
        require(record["diagnostics"][method], passed=True, n_slates=n_full)
        for metric in ("recall", "catcov"):
            result = record["methods"][method][metric]
            if not (result["n_users"] == n_full and np.isfinite(row[metric]) and 0 <= row[metric] <= 1
                    and math.isclose(row[metric], result["mean"], rel_tol=0, abs_tol=1e-12)):
                raise ValueError(f"Table 5 disagrees with its full-cohort receipt: {method}/{metric}")
    return tab.reset_index()[["method", "level", "recall", "catcov", "n_orders"]], path, source, record


def pareto_frontier(frame, *, quality=("catcov", "recall")):
    """Minimize measured allocation cost, maximize each quality, and retain exact ties."""
    import numpy as np

    values = frame[[COST, *quality]].to_numpy(dtype=float)
    if not len(values) or not np.isfinite(values).all() or (values[:, 0] <= 0).any():
        raise ValueError("Pareto frontier needs finite quality and positive measured cost")
    values[:, 0] *= -1
    dominates = ((values[:, None, :] >= values[None, :, :]).all(axis=2)
                 & (values[:, None, :] > values[None, :, :]).any(axis=2))
    return ~dominates.any(axis=0)


def mark_frontiers(table):
    return table.assign(pareto_catcov=pareto_frontier(table, quality=("catcov",)),
                        pareto_recall=pareto_frontier(table, quality=("recall",)),
                        pareto_joint=pareto_frontier(table))


def plot_frontier(panels, path):
    """Each dataset has its own cost axes; never pool points across allocations."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    colors = dict(zip(("L0", "L1", "L2", "L3", "L4", "L5"),
                      ("#4C566A", "#2369AD", "#6F8BB6", "#188876", "#AB772A", "#B45182"), strict=True))
    labels = {"online_retail_ii": "Online Retail II", "complete_journey": "Complete Journey", "instacart": "Instacart"}
    fig, axes = plt.subplots(len(panels), 2, figsize=(11, 3.6 * len(panels) + .65), squeeze=False,
                             layout="constrained")
    try:
        for (dataset, (table, hardware)), row in zip(panels.items(), axes, strict=True):
            for ax, metric, ylabel in zip(row, ("catcov", "recall"), ("CatCov@10", "Recall@10"), strict=True):
                for level, group in table.groupby("level", sort=True):
                    ax.scatter(group[COST], group[metric], color=colors[level], s=43, label=level,
                               edgecolors="white", linewidths=.55, zorder=3)
                front = table.loc[table[f"pareto_{metric}"]].sort_values(COST)
                ax.plot(front[COST], front[metric], color="#20232A", linewidth=1.1, marker="o",
                        markerfacecolor="none", markersize=8, zorder=4)
                for i, point in enumerate(front.itertuples(index=False)):
                    ax.annotate(point.method, (getattr(point, COST), getattr(point, metric)),
                                xytext=(4, 8 if i % 2 == 0 else -11), textcoords="offset points", fontsize=7)
                ax.set(xscale="log", xlabel="Allocated GPU-s / 1,000 orders (log scale)", ylabel=ylabel,
                       title=f"{labels.get(dataset, dataset)} · {hardware}")
                ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
                ax.grid(alpha=.22)
                ax.margins(x=.15, y=.18)
                ax.spines[["top", "right"]].set_visible(False)
        handles, names = axes[0, 0].get_legend_handles_labels()
        axes[0, 1].legend(handles, names, loc="lower right", ncols=3, fontsize=7, frameon=False)
        fig.suptitle("Fig. 10  |  Online serving cost vs. full-cohort quality", fontsize=13)
        fig.savefig(path, dpi=300, facecolor="white")
    finally:
        plt.close(fig)


def bench_paths(args):
    stem = f"fig10_cost_frontier_{args.dataset}"
    return (out(args, "slates") / "step10b" / "slates_fig10_benchmark_seed13.parquet",
            out(args, "tables") / f"{stem}.csv", out(args, "tables") / f"{stem}.json",
            out(args, "figures") / f"{stem}.png")


def bench_cohort(args):
    import numpy as np

    n = args.n_bench_orders + args.warmup_orders
    full, users = cohort(args, pools=False)
    if n > len(full):
        raise ValueError("Warmup + measured orders must fit within the full test cohort")
    shared = common()
    sampled = shared.stage().select_test_cohort(full.drop(columns="val_role"), users, n)
    sampled = shared.with_pools(options(args), sampled, subset=True)
    sampled = sampled.iloc[np.random.default_rng(202605).permutation(n)].reset_index(drop=True)
    return sampled, len(full)


def fit_bench_calibrator(args, bct, users):
    """Recreate the frozen Isotonic stage from calibration orders only, outside timing."""
    import numpy as np
    import pandas as pd
    from slate_basket.calibration.isotonic import HitProbabilityCalibrator, raw_hit_probabilities
    from slate_basket.data.statistics import build_user_item_history

    keys = common().KEYS
    uids = users.loc[users.val_role.eq("calibration"), "user_id"].tolist()
    filters = [("split", "==", "val"), ("mask_id", "==", MASK), ("user_id", "in", uids)]
    masks = pd.read_parquet(proc(args) / "masks.parquet", filters=filters)
    pools = pd.read_parquet(ROOT / "data/pools" / args.dataset / f"pools_{POOL}.parquet", filters=filters,
                            columns=[*keys, "candidate_pool", "pool_id"])
    rows = masks.merge(pools, on=keys, how="left", validate="one_to_one")
    if len(rows) == 0 or len(rows) != len(masks) or not rows["pool_id"].eq(POOL).all():
        raise ValueError("Mismatched calibration roles/pools")
    orders = pd.read_parquet(proc(args) / "orders.parquet", columns=["user_id", "items", "split"],
                             filters=[("user_id", "in", uids), ("split", "==", "train")])
    history = build_user_item_history(orders, include_val=False)
    del orders
    isotonic = HitProbabilityCalibrator()
    isotonic.fit_expected_m(rows["n_observed"].to_numpy(), rows["n_target"].to_numpy())
    values, labels = [], []
    for _, group in rows.groupby(rows["candidate_pool"].str.len(), sort=False):
        scores = bct.score_batch_candidates([history.get(uid, {}) for uid in group["user_id"]],
                                            group["observed_items"].tolist(), group["candidate_pool"].tolist(),
                                            batch_size=512)
        for r, logit in zip(group.itertuples(index=False), scores, strict=True):
            values.append(raw_hit_probabilities(logit, expected_m=isotonic.get_expected_m(r.n_observed)))
            targets = set(r.target_items)
            labels.append(np.isin(r.candidate_pool, list(targets)))
    isotonic.fit_isotonic(np.concatenate(values), np.concatenate(labels))
    return isotonic


def fp32_recommender(model):
    """Disable legacy per-model autocast for the unified Fig. 10 protocol."""
    import torch

    if hasattr(model, "_use_amp"):
        model._use_amp = lambda: False
    if hasattr(model, "_use_bf16"):
        model._use_bf16 = False
    model.model.float().eval()
    if any(p.is_floating_point() and (p.dtype != torch.float32 or p.device.type != "cuda")
           for p in model.model.parameters()):
        raise ValueError("Fig. 10 requires FP32 neural weights on the allocated GPU")
    return model


def bench_runners(args, items, sample, reference):
    """Yield one loaded serving route at a time; initialization is outside measurement."""
    import pickle
    from dataclasses import replace

    import numpy as np
    import pandas as pd
    import torch
    from slate_basket.calibration.isotonic import raw_hit_probabilities
    from slate_basket.data.statistics import load_training_statistics
    from slate_basket.models.l0_frequency.gp_topfreq import GPTopFreqRecommender
    from slate_basket.models.l0_frequency.pop import PopRecommender
    from slate_basket.models.l0_frequency.tifu_knn import TIFUKNNRecommender
    from slate_basket.models.l1_independent.bct import BCTRecommender
    from slate_basket.models.l1_independent.sasrec import SASRecRecommender
    from slate_basket.models.l2_diversity.dpp import dpp_greedy_map_select
    from slate_basket.models.l2_diversity.mmr import mmr_select
    from slate_basket.models.l3_rerank.coverage_greedy import coverage_greedy_select
    from slate_basket.models.l3_rerank.pairwise_greedy import pairwise_greedy_select
    from slate_basket.models.l4_generative.ar_gen import ARGenRecommender
    from slate_basket.models.l4_generative.ddbc_h import DDBCHRecommender
    from slate_basket.models.l4_generative.dmsg_h import DMSGRecommender
    from slate_basket.models.l4_generative.tiger_set import TIGERSetRecommender
    from slate_basket.models.l5_llm import llm_cat_item, llm_covrl, llm_rerank, llm_sid_gen
    from slate_basket.models.l5_llm.semantic_ids import load_semantic_ids
    from slate_basket.models.l5_llm.sid_modalities import MAPPING_FILE, verify_adapter_sid_mapping

    shared = common()
    root = out(args, "checkpoints")
    stats = load_training_statistics(proc(args))
    histories = shared.histories_for(options(args), sample, subset=True)
    pop = PopRecommender(stats)
    yield "Pop", "train_stats", lambda r: pop.recommend_slate(r, K).slate, []
    gp = GPTopFreqRecommender(stats, user_hist_freq=histories)
    yield "GP-TopFreq", "train_stats+pretest_history", lambda r: gp.recommend_slate(r, K).slate, []

    # Match the exact Table 5 TIFU neighbor-library policy (train+val, never test).
    pretest_filters = [("split", "in", ["train", "val"])]
    orders = pd.read_parquet(proc(args) / "orders.parquet", columns=["user_id", "order_seq", "items"],
                             filters=pretest_filters).sort_values(["user_id", "order_seq"], kind="stable")
    tifu = TIFUKNNRecommender(stats, len(items), k_neighbors=100)
    tifu.fit(orders)
    del orders
    yield "TIFU-KNN", "train+val_neighbor_library", lambda r: tifu.recommend_slates_batch(
        [r.user_id], [r.observed_items], [r.candidate_pool], k=K, batch_size=1)[0][0], []
    del tifu

    label = f"bct_seed{SEED}.pt"
    bct = fp32_recommender(BCTRecommender.load(root / label, device="cuda"))
    if bct.seed != SEED or bct.n_items != len(items):
        raise ValueError("BCT checkpoint differs from the benchmark seed/catalog")

    def bct_scores(row):
        return bct.score_batch_candidates([histories[row.user_id]], [row.observed_items], [row.candidate_pool],
                                          batch_size=1)[0]

    def top(row, scores):
        return [row.candidate_pool[i] for i in np.argsort(-scores, kind="stable")[:K]]

    yield "BCT", label, lambda r: top(r, bct_scores(r)), ["BCT"]

    seqs = script("04_generate_slates.py")._build_user_sequences(pd.read_parquet(
        proc(args) / "orders.parquet", columns=["user_id", "order_seq", "items", "split"],
        filters=[*pretest_filters, ("user_id", "in", sample["user_id"].tolist())]), include_val=True)
    sas_label = f"sasrec_seed{SEED}.pt"
    sas = fp32_recommender(SASRecRecommender.load(root / sas_label, device="cuda"))
    yield "SASRec", sas_label, lambda r: top(r, sas.score_batch_candidates(
        [seqs[str(r.user_id)] + r.observed_items], [r.candidate_pool], batch_size=1)[0]), ["SASRec"]
    del sas, seqs

    tuned = common().read_json(out(args, "slates") / f"tuned_hparams_{POOL}_seed{SEED}.json")
    norm_emb = bct.get_normalized_item_embeddings()
    yield "MMR", label, lambda r: mmr_select(np.asarray(r.candidate_pool, dtype=np.int32), bct_scores(r),
                                             norm_emb, k=K, lam=tuned["mmr_lambda"]), ["BCT"]
    yield "DPP", label, lambda r: dpp_greedy_map_select(np.asarray(r.candidate_pool, dtype=np.int32), bct_scores(r),
                                                        norm_emb, k=K, theta=tuned["dpp_theta"]), ["BCT"]
    with (root / "type_then_item.pkl").open("rb") as file:
        tti = pickle.load(file)
    users = pd.read_parquet(proc(args) / "users.parquet", columns=["user_id", "val_role"])
    # Match Table 5's native BCT calibration scores (BF16 AMP on supported GPUs);
    # online serving, including calibration transforms, uses only FP32 neural kernels.
    bct._use_amp = BCTRecommender._use_amp.__get__(bct)
    try:
        iso = fit_bench_calibrator(args, bct, users)
    finally:
        bct._use_amp = lambda: False
    cats = items.set_index("item_idx")["category_id"].to_dict()

    def calibrated(row, method):
        p = np.asarray(row.candidate_pool, dtype=np.int32)
        c = np.array([cats[i] for i in p], dtype=np.int64)
        q = iso.transform(raw_hit_probabilities(bct_scores(row), expected_m=iso.get_expected_m(len(row.observed_items))))
        if method == "Coverage-Greedy":
            return coverage_greedy_select(p, q, c, k=K)
        if method == "Pairwise-Greedy":
            return pairwise_greedy_select(p, q, c, stats, k=K, gamma=tuned["pairwise_gamma"])
        return tti.select_slate(p, q, c, [cats[i] for i in row.observed_items], histories[row.user_id], cats, k=K)

    for method in ("Coverage-Greedy", "Pairwise-Greedy", "Type-then-Item"):
        yield method, label + ("+type_then_item.pkl" if method == "Type-then-Item" else "+isotonic"), (
            lambda r, method=method: calibrated(r, method)), ["BCT"]

    for method, stem, cls in (
        ("AR-Gen", "ar_gen", ARGenRecommender), ("TIGER-Set", "tiger_set", TIGERSetRecommender),
        ("DMSG-H", "dmsg_h", DMSGRecommender), ("DDBC-H", "ddbc_h", DDBCHRecommender),
    ):
        path = root / f"{stem}_seed{SEED}.pt"
        rec = fp32_recommender(cls.load(path, device="cuda"))
        random = np.random.default_rng(args.seed)

        def call(row, rec=rec, method=method):
            kwargs = {"seed": int(random.integers(2**63))} if method == "DMSG-H" else {}
            result = rec.generate_slates_batch([histories[row.user_id]], [row.observed_items], [row.candidate_pool],
                                               k=K, batch_size=1, **kwargs)
            return (result[0] if method in ("TIGER-Set", "AR-Gen") else result)[0]

        yield method, path.name, call, [method]
        del rec
        torch.cuda.empty_cache()

    names = shared.stage().load_category_names(args.dataset, items, ROOT / "data/raw")
    sids, _ = load_semantic_ids(ROOT / "data/semantic_ids" / args.dataset / "semantic_ids.parquet")
    if set(sids) != set(items["item_idx"]):
        raise ValueError("Legacy Table 5 SID catalog does not align")
    l5 = ("LLM-Rerank", "LLM-Cat->Item", "LLM-SID-Gen", "LLM-SID-Gen+CovRL")
    if args.dataset == "instacart":
        paths = {m: Path(reference["checkpoints"][m]) for m in l5}
        rerank_counts = reference["rerank_history_counts"]
    else:
        r = common().read_json(out(args, "tables") / f"l5_stage_summary_qwen1p5b_full_{args.dataset}.json")
        require(r, **identity(args), n_test_orders=reference["n_test_orders"], slate_path=reference["l5_sft_slates"])
        rerank_counts = r["include_history_counts"]
        paths = {l5[0]: MODEL, l5[1]: root / "llm_cat_item_qwen1p5b_full_seed13",
                 l5[2]: Path(reference["sft_parent"]),
                 l5[3]: root / "llm_sid_gen_covrl_qwen1p5b_full_main_N200_seed13"}
    if paths[l5[0]].resolve() != MODEL.resolve() or any(
            path.parent != root or path.name.startswith("step10b_") for m, path in paths.items() if m != l5[0]):
        raise ValueError("Fig. 10 must benchmark the legacy Table 5 checkpoints, not Phase 10B arms")

    cfg = llm_rerank.LLMRerankConfig(model_path=str(MODEL), device="cuda", bf16=False, batch_size=1,
                                    include_history_counts=rerank_counts)
    for index, method in enumerate(l5):
        path = paths[method]
        if index == 0:
            rec = llm_rerank.LLMRerankRecommender(items.set_index("item_idx")["product_name"].fillna("").to_dict(), cfg)
            llm_rerank._ensure_model(rec)
        else:
            adapter_args = options(args, model_dir=MODEL, cat_checkpoint=paths[l5[1]],
                                   sft_checkpoint=paths[l5[2]], covrl_checkpoint=paths[l5[3]])
            _, legacy_cfg = shared.checkpoint_config(adapter_args, method)
            cls, inputs = {
                1: (llm_cat_item.LLMCatItemRecommender, (items,)),
                2: (llm_sid_gen.LLMSIDGenRecommender, (items, sids)),
                3: (llm_covrl.LLMCovRLRecommender, (items, sids)),
            }[index]
            if index >= 2 and (path / MAPPING_FILE).is_file():
                verify_adapter_sid_mapping(path, sids)
            model, tokenizer = llm_rerank._load_local(replace(cfg))
            rec = cls.load(path, *inputs, category_names=names, model_path=str(MODEL), device="cuda",
                           model=model, tokenizer=tokenizer)
            del model, tokenizer
            rec.config.batch_size = 1
            rec.config.bf16 = False
            require(vars(rec.config), max_new_tokens=legacy_cfg["max_new_tokens"])
        rec = fp32_recommender(rec)
        generator = shared.normal_generator(method, rec)
        # The original OR2/CJ CovRL serving path uses fixed pool order and rejects
        # any fallback; IC's sharded path instead uses BCT for stable ordering.
        use_bct = index != 3 or args.dataset == "instacart"

        def serve(row):
            scores = bct_scores(row) if use_bct else [0.] * len(row.candidate_pool)
            slates, audits = generator([histories[row.user_id]], [row.observed_items], [row.candidate_pool],
                                       [scores], [row.order_id])
            if not use_bct and audits[0]["fallback_slots"]:
                raise ValueError("CovRL Table 5 route forbids fallback without BCT")
            return slates[0]

        yield method, path.name, serve, (["BCT"] if use_bct else []) + [method]
        del generator, rec
        gc.collect()
        torch.cuda.empty_cache()


def time_checkout(args, items, sample, reference):
    import pandas as pd
    import torch
    from threadpoolctl import threadpool_limits
    from slate_basket.models.base import BasketInstance

    keys = common().KEYS
    synchronize = torch.cuda.synchronize
    warmup = args.warmup_orders
    rows, routes = [], {}
    with threadpool_limits(limits=int(os.getenv("SLURM_CPUS_PER_TASK", "2"))), torch.no_grad():
        for method, checkpoint, run, gpu_stages in bench_runners(args, items, sample, reference):
            routes[method] = dict(checkpoint=checkpoint, gpu_stages=gpu_stages)
            for i, order in enumerate(sample.itertuples(index=False)):
                synchronize()
                before = time.perf_counter_ns()
                request = BasketInstance(dataset=args.dataset, user_id=order.user_id, order_id=order.order_id,
                                         mask_id=MASK, history_items=[], observed_items=list(map(int, order.observed_items)),
                                         target_items=[], candidate_pool=list(map(int, order.candidate_pool)),
                                         pool_id=POOL)
                slate = list(map(int, run(request)))
                synchronize()
                elapsed = (time.perf_counter_ns() - before) / 1e6
                if i >= warmup:
                    rows.append({**{key: getattr(order, key) for key in keys}, **stored_identity(args),
                                 "method": method, "level": BENCH_LEVELS[method], "checkpoint": checkpoint,
                                 "slate": slate, "latency_ms": elapsed, "forward_passes": None})
            print(f"Fig. 10 measured {method}: {len(sample) - warmup} orders after {warmup} warmup orders", flush=True)
    return pd.DataFrame(rows), routes


def bench_stats(rows):
    import numpy as np
    import pandas as pd

    records = []
    for (method, level), group in rows.groupby(["method", "level"], sort=False):
        times = group["latency_ms"].to_numpy(dtype=float)
        if not np.isfinite(times).all() or (times <= 0).any():
            raise ValueError(f"Missing or invalid measured latency: {method}")
        p50, p95 = np.percentile(times, [50, 95])
        records.append(dict(method=method, level=level, p50_ms=p50, p95_ms=p95, mean_ms=times.mean(),
                            n_bench_orders=len(times), **{COST: times.mean()}))  # ms/order == seconds/1000 orders.
    return pd.DataFrame(records)


def combined_plot():
    import pandas as pd

    destination = ROOT / "outputs/figures/fig10_cost_frontier.png"
    # Global lock so parallel allocations can't lose a finished dataset panel.
    with lock(SimpleNamespace(dataset="all"), "fig10-plot", wait=True):
        panels = {}
        for d in DATASETS:
            _, table, receipt, _ = bench_paths(SimpleNamespace(dataset=d))
            if receipt.is_file():
                record = common().read_json(receipt)
                require(record, dataset=d, precision="fp32", batch_size=1, cost_definition=COST_DEFINITION)
                panels[d] = pd.read_csv(table), record["gpu_model"]
        with TemporaryDirectory(dir=destination.parent) as tmp:
            staged = Path(tmp) / destination.name
            plot_frontier(panels, staged)
            staged.replace(destination)


def run_bench(args, job_id):
    import torch
    from slate_basket.evaluation.slate_store import load_slates, save_slates

    with lock(args, "fig10"):
        slate_path, table_path, receipt_path, figure = bench_paths(args)
        require_new(slate_path, table_path, receipt_path, figure)
        sample, n_full = bench_cohort(args)
        quality, source, source_receipt, reference = table5_source(args, n_full)
        items = catalog(args)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_num_threads(int(os.getenv("SLURM_CPUS_PER_TASK", "2")))
        gpu = torch.cuda.get_device_properties(0)
        rows, routes = time_checkout(args, items, sample, reference)
        rows["slurm_job_id"] = job_id
        measured = sample.iloc[args.warmup_orders:]
        with TemporaryDirectory(dir=ROOT / "outputs") as tmp:
            staged = Path(tmp) / slate_path.name
            save_slates(rows, staged)
            stored = load_slates(staged)
            checks = diagnostics(stored, measured, BENCH_LEVELS)
            table = mark_frontiers(bench_stats(stored).merge(quality, on=["method", "level"], validate="one_to_one"))
            table = table.assign(gpu_model=gpu.name, precision="fp32", batch_size=1,
                                 warmup_orders=args.warmup_orders, quality_n_orders=n_full,
                                 uses_gpu=table["method"].map(lambda m: bool(routes[m]["gpu_stages"])))
            receipt = dict(identity(args), slurm_job_id=job_id, gpu_model=gpu.name,
                           gpu_total_memory_bytes=gpu.total_memory, cuda_capability=[gpu.major, gpu.minor],
                           node=os.getenv("SLURMD_NODENAME", os.uname().nodename), cpus=torch.get_num_threads(),
                           precision="fp32", tf32=False, batch_size=1, warmup_orders=args.warmup_orders,
                           torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                           n_bench_orders=args.n_bench_orders, n_full_orders=n_full, quality_table=str(source),
                           quality_receipt=str(source_receipt), quality_job_id=reference["slurm_job_id"],
                           quality_taxonomy=taxonomy(args), cost_definition=COST_DEFINITION, routes=routes,
                           legacy_sid_mapping="Use frozen Table 5 SID catalog and checkpoint vocabulary/token IDs; "
                           "legacy adapters may lack an item mapping; modality adapters are never accepted here.",
                           quality_definition="Historical verified full-cohort Table 5 K=10 prefixes; not recomputed "
                           "from the FP32 batch-1 latency sample.",
                           scope="Frozen pool + pretest history to returned slate; includes online score computation, "
                           "CPU preprocessing/reranking and synchronization; excludes offline artifacts/model loads.",
                           diagnostics=checks,
                           frontier={m: table.loc[table[f"pareto_{m}"], "method"].tolist()
                                     for m in ("recall", "catcov", "joint")})
            common().atomic(slate_path, lambda p: staged.replace(p))
            common().atomic(table_path, lambda p: table.to_csv(p, index=False))
            common().atomic(figure, lambda p: plot_frontier({args.dataset: (table, gpu.name)}, p))
            common().atomic(receipt_path, lambda p: write_json(p, receipt))
    combined_plot()
    verify_bench(args, job_id)


def verify_bench(args, job_id=None):
    import numpy as np
    import pandas as pd
    from slate_basket.evaluation.slate_store import load_slates

    slate_path, table_path, receipt_path, figure = bench_paths(args)
    receipt = common().read_json(receipt_path)
    sample, n_full = bench_cohort(args)
    quality, source, source_receipt, reference = table5_source(args, n_full)
    require(receipt, **identity(args), precision="fp32", batch_size=1, tf32=False, warmup_orders=args.warmup_orders,
            n_bench_orders=args.n_bench_orders, n_full_orders=n_full, quality_table=str(source),
            quality_receipt=str(source_receipt), quality_job_id=reference["slurm_job_id"], cost_definition=COST_DEFINITION)
    if job_id is not None:
        require(receipt, slurm_job_id=job_id)
    rows = load_slates(slate_path)
    common().require_metadata(rows, **stored_identity(args), slurm_job_id=receipt["slurm_job_id"])
    checks = diagnostics(rows, sample.iloc[args.warmup_orders:], BENCH_LEVELS)
    require(receipt, diagnostics=checks)
    if set(receipt["routes"]) != set(BENCH_LEVELS):
        raise ValueError("Fig. 10 receipt is missing serving routes")
    for method, group in rows.groupby("method"):
        common().require_metadata(group, checkpoint=receipt["routes"][method]["checkpoint"])
    expected = mark_frontiers(bench_stats(rows).merge(quality, on=["method", "level"], validate="one_to_one"))
    record = pd.read_csv(table_path)
    common().require_metadata(record, gpu_model=receipt["gpu_model"], precision="fp32", batch_size=1,
                              n_bench_orders=args.n_bench_orders, warmup_orders=args.warmup_orders)
    pd.testing.assert_frame_equal(record[expected.columns], expected, check_dtype=False, atol=1e-12)
    common().require_metadata(record, quality_n_orders=n_full)
    if not record["uses_gpu"].eq(record["method"].map(lambda m: bool(receipt["routes"][m]["gpu_stages"]))).all():
        raise ValueError("Fig. 10 device routing does not match the receipt")
    require(receipt, frontier={m: expected.loc[expected[f"pareto_{m}"], "method"].tolist()
                               for m in ("recall", "catcov", "joint")})
    if not all(p.is_file() and p.stat().st_size > 0 for p in (figure, ROOT / "outputs/figures/fig10_cost_frontier.png")):
        raise ValueError("Missing Fig. 10 plot(s)")
    if not np.isfinite(record[[COST, "p50_ms", "p95_ms"]]).all().all():
        raise ValueError("Nonfinite benchmark cost")
    print(f"PASS Fig. 10: {len(BENCH_LEVELS)} methods × {args.n_bench_orders} orders; Appendix C.1; {table_path}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=(*MODES, "verify-only"), required=True)
    parser.add_argument("--verify-mode", choices=MODES, help="Receipt kind when --mode verify-only")
    parser.add_argument("--verify-only", action="store_true", help="Verify the selected mode without GPU/model loads")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--sid-align-epochs", type=int, choices=[2], default=2, help="Fixed Phase 10B alignment budget")
    parser.add_argument("--epochs", type=int, choices=[3], default=3, help="Fixed maximum Stage-2 SFT epochs")
    parser.add_argument("--modalities", choices=MODALITIES, nargs="+", default=list(MODALITIES))
    parser.add_argument("--modality", choices=MODALITIES)
    parser.add_argument("--train-only-titles", action=argparse.BooleanOptionalAction, default=None,
                        help="OR2 only, enabled by default; --no-train-only-titles selects legacy catalog sensitivity")
    parser.add_argument("--text-weight", type=float, default=0.5)
    parser.add_argument("--max-orders", type=int, default=0, help="Cap test orders only; 0 = full cohort")
    parser.add_argument("--repetition-penalty", type=float, default=1.0, help="Explicit greedy Trie override")
    parser.add_argument("--eval-exact4tok", action="store_true", help="Also score exact four-token SIDs without prefix")
    parser.add_argument("--aggregate-modalities", action="store_true",
                        help="Read all three receipts and produce paired table (omit --modality for CPU-only aggregation)")
    parser.add_argument("--n-bench-orders", type=int, default=256)
    parser.add_argument("--warmup-orders", type=int, default=16)
    parser.add_argument("--expected-job-id", help="Bind verification to this Slurm allocation")
    args = parser.parse_args(argv)
    if args.mode == "verify-only":
        args.verify_only = True
        args.mode = args.verify_mode or ("train_eval_sid" if args.modality or args.aggregate_modalities else "build_sids")
    elif args.verify_mode:
        parser.error("--verify-mode requires --mode verify-only")
    if args.expected_job_id and not args.verify_only:
        parser.error("--expected-job-id is only for receipt verification")
    if args.train_only_titles is None:
        args.train_only_titles = args.dataset == "online_retail_ii"
    if args.train_only_titles and args.dataset != "online_retail_ii":
        parser.error("--train-only-titles is specific to Online Retail II")
    if (len(args.modalities) != len(set(args.modalities)) or not 0 <= args.text_weight <= 1
            or args.seed < 0 or args.max_orders < 0 or args.n_bench_orders < 1 or args.warmup_orders < 1
            or not math.isfinite(args.repetition_penalty) or args.repetition_penalty <= 0):
        parser.error("Invalid modalities, weight, seed, order limits or repetition penalty")
    if args.mode == "train_eval_sid":
        if not args.modality and not args.aggregate_modalities:
            parser.error("SID training requires --modality, or use --aggregate-modalities")
    elif args.modality or args.aggregate_modalities or args.eval_exact4tok or args.max_orders or args.repetition_penalty != 1:
        parser.error("SID evaluation options require --mode train_eval_sid")
    if args.mode == "fig10_benchmark" and args.seed != SEED:
        parser.error("Fig. 10 uses the verified full-cohort seed-13 Table 5")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.verify_only:
        job_id = args.expected_job_id
        if args.mode == "build_sids":
            verify_sids(args, job_id)
        elif args.mode == "fig10_benchmark":
            verify_bench(args, job_id)
        elif args.aggregate_modalities:
            aggregate(args, job_id, verify=True)
        else:
            verify_arm(args, args.modality, job_id=job_id)
        return
    job_id = os.getenv("SLURM_JOB_ID")
    if not job_id:
        raise SystemExit("Run Phase 10B computation on a Slurm compute node, not on the login node.")
    if args.mode == "train_eval_sid" and not args.modality:
        aggregate(args, job_id)
        aggregate(args, job_id, verify=True)
        return
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("Phase 10B needs exactly one visible CUDA GPU.")
    if args.mode == "train_eval_sid" and not torch.cuda.is_bf16_supported():
        raise SystemExit("The fixed SID training protocol requires BF16 support.")
    if args.mode == "build_sids":
        build_sids(args, job_id)
    elif args.mode == "fig10_benchmark":
        run_bench(args, job_id)
    else:
        run_sid(args, job_id)
        if args.aggregate_modalities:
            aggregate(args, job_id)
            aggregate(args, job_id, verify=True)


if __name__ == "__main__":
    main()
