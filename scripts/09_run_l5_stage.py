"""Train and evaluate Stage-1 L5 on one frozen, paired test cohort."""

from __future__ import annotations

import argparse
import fcntl
import gc
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from slate_basket.analysis.study1_misalignment import METHOD_ORDER, score_stored_slates
from slate_basket.data.datasets import SUPPORTED_DATASETS
from slate_basket.data.statistics import build_user_item_history, load_training_statistics
from slate_basket.evaluation.diagnostics import run_pre_analysis_checks
from slate_basket.evaluation.slate_store import load_slates, save_slates
from slate_basket.models.l1_independent.bct import BCTRecommender
from slate_basket.models.l5_llm import llm_cat_item as cat, llm_rerank as rerank, llm_sid_gen as sid
from slate_basket.models.l5_llm.semantic_ids import (
    encode_item_texts, fit_residual_semantic_ids, load_semantic_ids, save_semantic_ids,
)

METHODS = ("LLM-Rerank", "LLM-Cat->Item", "LLM-SID-Gen")
ADAPTER_PREFIXES = dict(zip(METHODS[1:], ("llm_cat_item", "llm_sid_gen"), strict=True))
L4_ADDITIONS = {"TIGER-Set", "DMSG-H", "DDBC-H"}
BASE_LEVELS = {method: level for level, method in METHOD_ORDER if level in {"L0", "L1", "L2", "L3", "L4"}}
KEYS = ["split", "mask_id", "user_id", "order_id"]
MASK = "half_basket_main"
ROLES = ("calibration", "selection", "tuning")
COHORT_SEED = 202605
BOOTSTRAP_SEED = 202602
METRICS = ("recall", "catcov", "repeat_recall", "explore_recall")
AUDIT = ("raw_valid_count", "invalid_or_dup_count", "fallback_slots")
TEST_FILTER = [("split", "==", "test"), ("mask_id", "==", MASK)]


def load_category_names(dataset: str, items_df: pd.DataFrame, raw_dir: Path) -> dict[int, str]:
    """Resolve names for the stored category IDs, including synthetic labels."""
    raw_dir = Path(raw_dir)
    if (raw_dir / dataset).is_dir():
        raw_dir /= dataset
    raw_root = raw_dir.parent if raw_dir.name == dataset else raw_dir
    processed_names = raw_root.parent / "processed" / dataset / "category_names.parquet"
    if processed_names.is_file():
        pairs = pd.read_parquet(processed_names, columns=["category_id", "category_name"]).rename(
            columns={"category_name": "name"},
        )
        if not set(items_df["category_id"]) <= set(pairs["category_id"]):
            raise ValueError(f"Incomplete processed category taxonomy: {processed_names}")
    elif dataset == "hm_fashion":
        raise FileNotFoundError(f"Run H&M preparation to create {processed_names}")
    elif dataset == "instacart":
        # datasets.load_instacart stores aisle_id directly, without factorizing.
        aisles = pd.read_csv(raw_dir / "aisles.csv").set_index("aisle_id", verify_integrity=True)
        pairs = pd.DataFrame({"category_id": items_df["category_id"].unique()})
        pairs["name"] = pairs["category_id"].map(aisles["aisle"])
    elif dataset == "complete_journey":
        # Join by product identity, not by factorizing the unfiltered raw catalog.
        products = pd.read_csv(raw_dir / "product.csv", usecols=["PRODUCT_ID", "COMMODITY_DESC"])
        products = products.drop_duplicates("PRODUCT_ID").set_index("PRODUCT_ID")
        ids = items_df["orig_product_id"]
        if not ids.isin(products.index).all():
            raise ValueError("Complete Journey items missing from raw product taxonomy")
        raw = ids.map(products["COMMODITY_DESC"]).fillna("UNKNOWN").astype(str)
        codes, _ = pd.factorize(raw, sort=True)
        if not np.array_equal(codes, items_df["category_id"].to_numpy()):
            raise ValueError("Complete Journey category IDs disagree with active-product factorization")
        pairs = items_df[["category_id"]].assign(name=raw).drop_duplicates()
    elif dataset == "online_retail_ii":
        pairs = items_df[["category_id"]].drop_duplicates()
        pairs = pairs.assign(name="Pseudo-category " + pairs["category_id"].astype(str))
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    if pairs.empty or pairs.isna().any().any() or not pairs["category_id"].is_unique:
        raise ValueError(f"Missing or ambiguous {dataset} category taxonomy")

    # Normalize source whitespace before checking for collisions.
    names = {int(cid): " ".join(str(name).split()) or "Unspecified category"
             for cid, name in pairs.itertuples(index=False, name=None)}
    counts = Counter(name.casefold() for name in names.values())
    used = {name.casefold() for name in names.values() if counts[name.casefold()] == 1}
    for cid, name in sorted(names.items()):
        if counts[name.casefold()] > 1:
            unique = f"{name} ({cid})"
            while unique.casefold() in used:
                unique += f" ({cid})"
            names[cid] = unique
            used.add(unique.casefold())
    return names


def select_test_cohort(masks: pd.DataFrame, users: pd.DataFrame, max_test_orders: int) -> pd.DataFrame:
    """Sample exactly N test users, proportional to preassigned validation roles."""
    focal = masks.loc[masks["split"].eq("test") & masks["mask_id"].eq(MASK)]
    if focal.empty or not focal["user_id"].is_unique or set(focal["user_id"]) != set(users["user_id"]):
        raise ValueError("Expected exactly one focal test order for every eligible user")
    focal = focal.merge(users[["user_id", "val_role"]], on="user_id", validate="one_to_one")
    focal = focal.sort_values(["user_id", "order_id"]).reset_index(drop=True)
    if not focal["val_role"].isin(ROLES).all() or max_test_orders < 0:
        raise ValueError("Invalid role assignments or cohort cap")
    if max_test_orders == 0 or max_test_orders >= len(focal):
        return focal
    groups = list(focal.groupby("val_role", sort=True, observed=True))
    quotas = [divmod(max_test_orders * len(group), len(focal)) for _, group in groups]
    takes = [quotient for quotient, _ in quotas]
    # Largest-remainder allocation: exact sample size, deterministic ties by role.
    for i in sorted(range(len(groups)), key=lambda i: (-quotas[i][1], groups[i][0]))[
        :max_test_orders - sum(takes)
    ]:
        takes[i] += 1
    rng = np.random.default_rng(COHORT_SEED)
    picked = [rng.choice(group.index, size=n, replace=False) for (_, group), n in zip(groups, takes)]
    return focal.loc[np.sort(np.concatenate(picked))].reset_index(drop=True)


def _check_coverage(slates, focal, levels, k, *, exact=False):
    expected = pd.MultiIndex.from_frame(focal[KEYS])
    if set(slates["method"]) != levels.keys():
        raise ValueError(f"Incorrect stored-slate method set: expected {sorted(levels)}, got {sorted(set(slates['method']))}")
    if not slates["level"].eq(slates["method"].map(levels)).all():
        raise ValueError("Incorrect stored-slate level")
    lengths = slates["slate"].str.len()
    if not (lengths.eq(k) if exact else lengths.ge(k)).all():
        raise ValueError(f"Stored slate length does not support K={k}")
    for method, rows in slates.groupby("method", sort=False):
        keys = pd.MultiIndex.from_frame(rows[KEYS])
        if len(keys) != len(expected) or not keys.is_unique or not keys.isin(expected).all():
            raise ValueError(f"{method}: need exactly one slate per focal test order")


def _summarize_audit(rows, k):
    audit = rows[list(AUDIT)]
    if audit.isna().any().any() or (audit < 0).any().any() or not (
        audit["fallback_slots"] + audit["raw_valid_count"].clip(upper=k)
    ).eq(k).all():
        raise ValueError("Invalid pre-fill counts or fallback budget")
    counts = audit.sum()
    valid, invalid, fallback = (int(counts[key]) for key in AUDIT)
    return {
        **dict(zip(AUDIT, (valid, invalid, fallback))),
        "invalid_or_dup_rate": invalid / (valid + invalid) if valid + invalid else None,
        "fallback_rate": fallback / (len(rows) * k),
    }


def _rank_rho(means):
    if means.shape[1] < 2:
        return np.full(len(means), np.nan)
    ranks = rankdata(means, axis=1)
    ranks -= ranks.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(ranks, axis=1)
    denom = norm[:, 0] * norm[:, 1]
    return np.divide((ranks[:, :, 0] * ranks[:, :, 1]).sum(axis=1), denom,
                     out=np.full(len(means), np.nan), where=denom > 0).clip(-1, 1)


def _ci(draws):
    valid = draws[np.isfinite(draws)]
    return dict(zip(("ci_low", "ci_high"), map(float, np.quantile(valid, [0.025, 0.975])))) if len(valid) else {
        "ci_low": None, "ci_high": None,
    }


def summarize_paired(scored, methods, n_bootstrap=2000):
    """Bootstrap the same user draws for every method and metric (one order per user)."""
    users = scored["user_id"].nunique()
    values = scored.pivot(index="user_id", columns="method", values=list(METRICS))
    data = np.stack([values[metric][methods].to_numpy() for metric in METRICS], axis=-1)
    if not np.isfinite(data[:, :, :2]).all() or np.isinf(data).any():
        raise ValueError("Nonfinite mandatory metrics or unpaired scored slates")
    eligible = np.isfinite(data)
    if not (eligible == eligible[:, :1, :]).all():
        raise ValueError("Metric eligibility differs across paired methods")
    totals = np.nan_to_num(data).reshape(users, -1)
    eligible = eligible[:, 0, :].astype(np.float64)

    def means(sums, counts):
        sums = sums.reshape(-1, len(methods), len(METRICS))
        return np.divide(sums, counts[:, None, :], out=np.full_like(sums, np.nan),
                         where=counts[:, None, :] > 0)

    point = means(totals.sum(axis=0), eligible.sum(axis=0, keepdims=True))
    draws = np.empty((n_bootstrap, len(methods), len(METRICS)))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for start in range(0, n_bootstrap, 32):
        end = min(start + 32, n_bootstrap)
        weights = np.stack([np.bincount(rng.integers(users, size=users), minlength=users)
                            for _ in range(start, end)]).astype(np.float64)
        draws[start:end] = means(weights @ totals, weights @ eligible)
    by_method = {method: {
        metric: {"mean": float(point[0, i, j]) if np.isfinite(point[0, i, j]) else None,
                 **_ci(draws[:, i, j]), "n_users": int(eligible[:, j].sum())}
        for j, metric in enumerate(METRICS)
    } for i, method in enumerate(methods)}
    spearman = {}
    for label, cols in (("all", list(range(len(methods)))),
                        ("no_pop", [i for i, name in enumerate(methods) if name != "Pop"])):
        rho = _rank_rho(point[:, cols, :2])[0]
        sample = _rank_rho(draws[:, cols, :2])
        spearman[label] = {"spearman_rho": float(rho) if np.isfinite(rho) else None, **_ci(sample),
                           "n_valid_bootstrap": int(np.isfinite(sample).sum()), "n_methods": len(cols)}
    return by_method, spearman


def evaluate_paired(base, l5, focal, item_to_cat, histories, stats, *, base_tag, methods, k, n_bootstrap=2000):
    """Score only the stored, verified K-prefixes on precisely the same orders."""
    base = base.merge(focal[KEYS], on=KEYS, validate="many_to_one")
    base_levels = {m: level for m, level in BASE_LEVELS.items() if base_tag == "phase3_l4" or m not in L4_ADDITIONS}
    l5_levels = dict.fromkeys(methods, "L5")
    _check_coverage(base, focal, base_levels, k)
    _check_coverage(l5, focal, l5_levels, k, exact=True)
    checks = run_pre_analysis_checks(l5, focal, focal, k_check=k)
    if not all(check["passed"] for check in checks.values()):
        raise ValueError(f"L5 Appendix C.1 checks failed: {checks}")
    # Enforce the same pool/exclusion rules on the baseline prefixes.
    if not all(check["passed"] for check in run_pre_analysis_checks(base, focal, focal, k_check=k).values()):
        raise ValueError("Baseline K-prefixes failed Appendix C.1 checks on the focal cohort")
    merged = pd.concat([base, l5], ignore_index=True)
    scored = score_stored_slates(merged, focal, item_to_cat, histories, stats, k=k)
    order = [m for _, m in METHOD_ORDER if m in base_levels or m in l5_levels]
    metrics, spearman = summarize_paired(scored, order, n_bootstrap=n_bootstrap)
    table = []
    latency = {}
    for method, rows in merged.groupby("method", sort=False):
        times = rows["latency_ms"].to_numpy(dtype=float)
        if not np.isfinite(times).all() or (times < 0).any():
            raise ValueError(f"Missing or invalid measured latency for {method}")
        latency[method] = dict(zip(("p50_ms", "p95_ms", "mean_ms"),
                                   map(float, (*np.percentile(times, [50, 95]), times.mean()))))
    for method in order:
        row = {"level": (base_levels | l5_levels)[method], "method": method, "k": k, "n_orders": len(focal),
               "latency_source": "l5_measured" if method in l5_levels else base_tag}
        for metric, summary in metrics[method].items():
            row[metric] = summary["mean"]
            row.update({f"{metric}_{key}": summary[key] for key in ("ci_low", "ci_high", "n_users")})
        row.update({f"{stat}_latency_ms": latency[method][f"{stat}_ms"] for stat in ("p50", "p95", "mean")})
        table.append(row)
    table = pd.DataFrame(table)
    for metric in ("recall", "catcov"):
        table[f"rank_{metric}"] = table[metric].rank(ascending=False, method="min").astype(int)
    return table, {
        "n_test_orders": len(focal), "n_users": focal["user_id"].nunique(),
        "n_bootstrap": n_bootstrap, "bootstrap_seed": BOOTSTRAP_SEED,
        "methods": metrics, "spearman": spearman, "diagnostics": checks, "latency": latency,
        "l5_audit": {method: _summarize_audit(rows, k) for method, rows in l5.groupby("method")},
    }


def _semantic_ids(items, path, model_dir):
    # Shared with Phase 3 L4: lock both files, and publish the parquet last.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file():
            mapping, _ = load_semantic_ids(path)
        else:
            embeddings = encode_item_texts(items, model_dir, device="cuda")
            mapping, meta = fit_residual_semantic_ids(
                embeddings, item_indices=items["item_idx"].to_numpy(), codebook_size=128, seed=42,
            )
            with TemporaryDirectory(dir=path.parent) as tmp:
                staged = Path(tmp) / path.name
                save_semantic_ids(mapping, staged, meta)
                staged.with_suffix(".json").replace(path.with_suffix(".json"))
                staged.replace(path)
    if mapping.keys() != set(items["item_idx"]):
        raise ValueError(f"Semantic IDs in {path} do not cover the catalog")
    return mapping


def _fit_tuning_stage(rec, train, val, target_encoder):
    """Select the best adapter on tuning loss; stop after one non-improving epoch."""
    from transformers import Trainer, TrainerCallback, TrainingArguments

    cfg = rec.config
    train, val = [cat._make_dataset(rec.tokenizer, examples, cfg.max_seq_length, target_encoder)
                  for examples in (train, val)]

    class BestTuningAdapter(TrainerCallback):
        loss = math.inf
        weights = None
        epoch = None

        def on_evaluate(self, args, state, control, metrics, model, **kwargs):
            loss = float(metrics["eval_loss"])
            if not math.isfinite(loss):
                raise ValueError("Nonfinite tuning loss")
            if loss < self.loss:
                self.loss, self.epoch = loss, float(state.epoch)
                self.weights = {name: param.detach().to("cpu", copy=True)
                                for name, param in model.named_parameters() if param.requires_grad}
            else:
                control.should_training_stop = True
            return control

    def collate(examples):
        def pad(field, value):
            return torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(row[field]) for row in examples], batch_first=True, padding_value=value,
            )
        ids = pad("input_ids", rec.tokenizer.pad_token_id)
        lengths = torch.tensor([len(row["input_ids"]) for row in examples])
        return {"input_ids": ids, "attention_mask": (torch.arange(ids.shape[1]) < lengths[:, None]).long(),
                "labels": pad("labels", -100)}

    best = BestTuningAdapter()
    old_cache = rec.model.config.use_cache
    rec.model.config.use_cache = False
    try:
        with TemporaryDirectory(prefix="slate-basket-l5-") as workdir:
            trainer = Trainer(
                model=rec.model, train_dataset=train, eval_dataset=val, data_collator=collate, callbacks=[best],
                args=TrainingArguments(
                    output_dir=workdir, num_train_epochs=cfg.epochs, eval_strategy="epoch",
                    save_strategy="no", logging_strategy="epoch", prediction_loss_only=True, report_to=[],
                    per_device_train_batch_size=cfg.train_batch_size, per_device_eval_batch_size=cfg.train_batch_size,
                    gradient_accumulation_steps=cfg.gradient_accumulation_steps, learning_rate=cfg.learning_rate,
                    lr_scheduler_type="cosine", gradient_checkpointing=cfg.gradient_checkpointing,
                    gradient_checkpointing_kwargs={"use_reentrant": False}, bf16=cfg.bf16,
                    seed=cfg.seed, label_names=["labels"],
                ),
            )
            trainer.train()
            if not best.weights:
                raise ValueError("No adapter selected on tuning validation")
            with torch.no_grad():
                for name, weight in best.weights.items():
                    rec.model.get_parameter(name).copy_(weight)
    finally:
        rec.model.config.use_cache = old_cache
        rec.model.eval()
    return {"best_tuning_loss": best.loss, "best_epoch": best.epoch, "n_tuning_examples": len(val),
            "n_train_examples": len(train)}


def _adapter_path(ckpt_dir, method, args):
    namespace = f"_{args.run_tag}" if args.run_tag else ""
    return ckpt_dir / f"{ADAPTER_PREFIXES[method]}{namespace}_seed{args.seed}"


def _adapter_config(method, args):
    config = dict(seed=args.seed, epochs=args.epochs, train_batch_size=args.train_batch_size,
                  gradient_accumulation_steps=args.grad_accum_steps, learning_rate=args.learning_rate,
                  include_history_counts=args.include_history_counts)
    if method == METHODS[1]:
        config.update(max_train_examples=args.cat_train_examples, max_target_categories=args.k)
    else:
        config.update(alignment_examples=args.sid_align_examples, alignment_epochs=args.sid_align_epochs,
                      sft_examples=args.sid_sft_examples,
                      max_target_sids=args.k, max_new_tokens=max(128, args.k * 5))
    return config


def _adapter(method, items, names, sids, training_data, args, ckpt_dir):
    model = dict(model_path=str(PROJECT_ROOT / args.model_dir), device="cuda")
    is_cat = method == METHODS[1]
    cls = cat.LLMCatItemRecommender if is_cat else sid.LLMSIDGenRecommender
    path = _adapter_path(ckpt_dir, method, args)
    inputs = (items,) if is_cat else (items, sids)
    config = _adapter_config(method, args)
    metadata_path = path / "l5_training.json"
    if path.exists() and not args.force_retrain:
        if not metadata_path.is_file():
            raise ValueError(f"No completed Stage-1 training evidence for {path}; use --force-retrain")
        training = json.loads(metadata_path.read_text())
        stored_config = training["config"]
        # The original untagged 7B receipts omitted the fixed training defaults.
        # Only normalize the exact old schema, never missing fields in tagged receipts.
        if not args.run_tag and Path(model["model_path"]).name == "Qwen2.5-7B-Instruct":
            legacy_defaults = dict(train_batch_size=4, gradient_accumulation_steps=4,
                                   learning_rate=2e-4, include_history_counts=False)
            if not is_cat:
                legacy_defaults["alignment_epochs"] = 1
            if stored_config.keys() == config.keys() - legacy_defaults.keys():
                stored_config = {**stored_config, **legacy_defaults}
        if stored_config != config or training["model_path"] != model["model_path"]:
            raise ValueError(f"Training config differs from {path}; use --force-retrain")
        rec = cls.load(path, *inputs, category_names=names, **model)
        rec.config.batch_size = args.infer_batch_size
        if is_cat:
            rec.config.max_new_tokens = cat.LLMCatItemConfig.max_new_tokens
        return rec, path.name, {**training, "config": stored_config, "reused": True}

    cfg_cls = cat.LLMCatItemConfig if is_cat else sid.LLMSIDGenConfig
    rec = cls(*inputs, cfg_cls(**config, **model, batch_size=args.infer_batch_size), category_names=names)
    print(f"{method}: fitting {path.name} on train baskets, with tuning-only validation", flush=True)
    start = time.perf_counter()
    train, val = rec.build_sft_examples(*training_data)
    alignment_stats = {}
    if is_cat:
        rerank._ensure_model(rec)
        rec.model = cat._adapter(rec.model, rec.config)
    else:
        tokens = rec._prepare_vocabulary()
        rec.model = cat._adapter(rec.model, rec.config, token_indices=tokens,
                                 adapt_head=not rec.model.config.tie_word_embeddings)
        alignment = cat._make_dataset(rec.tokenizer, rec.build_alignment_examples(), rec.config.max_seq_length)
        cat._train_stage(rec.model, rec.tokenizer, rec.config, alignment, epochs=rec.config.alignment_epochs)
        alignment_stats = {"n_alignment_examples": len(alignment)}
        del alignment
    log = _fit_tuning_stage(rec, train, val, rec._encode_target if is_cat else rec._encode_basket_target)
    torch.cuda.synchronize()
    training = {**log, **alignment_stats, "config": config, "model_path": model["model_path"], "val_role": "tuning",
                "training_seconds": time.perf_counter() - start, "gpu": torch.cuda.get_device_name()}
    # Write provenance last so an interrupted adapter save cannot be reused.
    metadata_path.unlink(missing_ok=True)
    rec.save(path)
    _write_json(metadata_path, training)
    return rec, path.name, {**training, "reused": False}


def _generate(method, rec, focal, histories, observed, pools, scores, checkpoint, args):
    rerank._ensure_model(rec)
    slates, audits, times = [], [], []
    for start in range(0, len(focal), args.infer_batch_size):
        batch = slice(start, start + args.infer_batch_size)
        inputs = histories[batch], observed[batch], pools[batch], scores[batch]
        torch.cuda.synchronize()
        before = time.perf_counter()
        if method == METHODS[1]:
            generated, audit = rec.generate_slates_with_audit(*inputs, k=args.k)
        else:
            generated, audit = rec.generate_slates_batch(*inputs, k=args.k)
        torch.cuda.synchronize()
        if len(generated) != len(inputs[0]) or len(audit) != len(generated):
            raise ValueError(f"{method} returned an incomplete batch")
        times.extend([(time.perf_counter() - before) * 1000 / len(generated)] * len(generated))
        slates.extend(generated)
        audits.extend(audit if method != METHODS[2] else [
            dict(raw_valid_count=row["constrained_generated_count"], invalid_or_dup_count=0,
                 fallback_slots=row["fallback_slots"]) for row in audit
        ])
    return focal[KEYS].assign(
        dataset=args.dataset, method=method, level="L5", checkpoint=checkpoint,
        seed=args.seed, pool_id=args.pool_tag, k=args.k, slate=slates, latency_ms=times,
        # The generation APIs do not expose token-level forward pass counts.
        forward_passes=pd.array([pd.NA] * len(focal), dtype="Int64"),
        **{name: [row[name] for row in audits] for name in AUDIT},
    )


def _write_json(path, data):
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.replace(path)


def _paths(args):
    out = PROJECT_ROOT / "outputs"
    cap = args.max_test_orders
    suffix = f"_{args.pool_tag}_seed{args.seed}"
    slate_dir, table_dir = (out / directory / args.dataset for directory in ("slates", "tables"))
    tag = f"pilot{cap}" if cap else "stage"
    run_tag = getattr(args, "run_tag", "")
    namespace = f"_{run_tag}" if run_tag else ""
    return (
        slate_dir / f"slates_l5_{run_tag or 'stage'}{suffix}{f'_n{cap}' if cap else ''}.parquet",
        table_dir / f"table5_l5_{tag}{namespace}_{args.dataset}.csv",
        table_dir / f"l5_stage_summary{namespace}_{args.dataset}.json",
        [(base, slate_dir / f"slates_{base}{suffix}.parquet") for base in ("phase3_l4", "phase2")],
    )


def _verify_outputs(args, *, job_id=None):
    """Read-only receipt gate for expctl; do not train, resample, or touch live weights."""
    from pyarrow.parquet import ParquetFile

    slate_path, table_path, summary_path, _ = _paths(args)
    summary = json.loads(summary_path.read_text())
    table = pd.read_csv(table_path)
    n = summary["n_test_orders"]
    l5 = set(args.methods)
    all_methods = set(BASE_LEVELS) - (L4_ADDITIONS if summary["base_tag"] == "phase2" else set())
    all_methods |= l5
    metadata = ParquetFile(slate_path).metadata
    if (
        any(summary[key] != getattr(args, key) for key in ("dataset", "seed", "pool_tag", "k", "max_test_orders"))
        or summary.get("run_tag", "") != getattr(args, "run_tag", "")
        or (job_id is not None and summary["slurm_job_id"] != job_id)
        or summary["base_tag"] not in {"phase2", "phase3_l4"}
        or n != summary["n_users"] or n <= 0
        or n != min(args.max_test_orders or summary["full_test_orders"], summary["full_test_orders"])
        or metadata.num_rows != n * len(l5)
        or not set(summary["diagnostics"]) == set(summary["l5_audit"]) == l5
        or any(not c["passed"] or c["n_slates"] != n for c in summary["diagnostics"].values())
        or not set(summary["methods"]) == set(summary["latency"]) == set(table["method"]) == all_methods
        or len(table) != len(all_methods) or not table["n_orders"].eq(n).all()
        or not table["k"].eq(args.k).all() or not np.isfinite(table[["recall", "catcov"]]).all().all()
    ):
        raise ValueError("L5 output receipt does not match this job, cohort, or method set")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=SUPPORTED_DATASETS)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--pool-tag", default="main_N200")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--max-test-orders", type=int, default=0, help="0 evaluates all eligible test orders")
    parser.add_argument("--model-dir", type=Path, default=Path("data/models/Qwen2.5-7B-Instruct"))
    parser.add_argument("--run-tag", default="", help="Artifact namespace; use a distinct tag per experiment")
    parser.add_argument("--bge-model-dir", type=Path, default=Path("data/models/bge-base-en-v1.5"))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--cat-train-examples", type=int, default=15000, help="0 uses all eligible training baskets")
    parser.add_argument("--sid-align-examples", type=int, default=12000, help="0 uses both directions for every eligible item")
    parser.add_argument("--sid-align-epochs", type=int, default=1)
    parser.add_argument("--sid-sft-examples", type=int, default=15000, help="0 uses all eligible training baskets")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--train-batch-size", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--infer-batch-size", type=int, default=8)
    parser.add_argument("--include-history-counts", action="store_true")
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--verify-only", action="store_true", help="Check stored evidence without loading any GPU models")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]*", args.run_tag) or args.run_tag == "stage":
        parser.error("--run-tag may contain only letters, digits, underscores, and hyphens; stage is reserved")
    if (min(args.seed, args.max_test_orders, args.cat_train_examples, args.sid_align_examples, args.sid_sft_examples) < 0
            or not re.fullmatch(r"[A-Za-z0-9_-]+", args.pool_tag)
            or min(args.k, args.epochs, args.sid_align_epochs, args.infer_batch_size, args.train_batch_size,
                   args.grad_accum_steps) < 1 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0
            or len(args.methods) != len(set(args.methods))):
        parser.error("Invalid seed, pool tag, training hyperparameters, or repeated methods")
    if args.verify_only:
        print(json.dumps(_verify_outputs(args, job_id=os.getenv("EXPCTL_SLURM_JOB_ID")), allow_nan=False))
        return
    if not args.run_tag and (args.include_history_counts
                             or (PROJECT_ROOT / args.model_dir).resolve() != rerank.DEFAULT_MODEL.resolve()):
        parser.error("Set --run-tag for a new backbone or frequency run to protect untagged 7B artifacts")
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        parser.error("Generation must run on a Slurm GPU allocation")

    proc = PROJECT_ROOT / "data" / "processed" / args.dataset
    ckpt = PROJECT_ROOT / "outputs" / "checkpoints" / args.dataset
    slate_path, table_path, summary_path, base_paths = _paths(args)
    base_tag, base_path = next(((tag, p) for tag, p in base_paths if p.is_file()), base_paths[-1])
    users = pd.read_parquet(proc / "users.parquet", columns=["user_id", "val_role"])
    focal = select_test_cohort(pd.read_parquet(proc / "masks.parquet", filters=TEST_FILTER),
                               users, args.max_test_orders)
    cohort_filter = [*TEST_FILTER, ("user_id", "in", focal["user_id"].to_list())]
    pools = pd.read_parquet(
        PROJECT_ROOT / "data" / "pools" / args.dataset / f"pools_{args.pool_tag}.parquet",
        columns=[*KEYS, "candidate_pool", "pool_id"], filters=cohort_filter,
    )
    focal = focal.merge(pools, on=KEYS, how="left", validate="one_to_one")
    if not focal["pool_id"].eq(args.pool_tag).all():
        raise ValueError("Missing or incorrectly tagged frozen pools on the focal cohort")
    del pools
    base = pd.read_parquet(base_path, filters=cohort_filter)
    if any(not base[key].eq(getattr(args, attr)).all()
           for key, attr in (("dataset", "dataset"), ("seed", "seed"), ("pool_id", "pool_tag"))):
        raise ValueError("Baseline slate metadata does not match this run")
    _check_coverage(base, focal, {m: l for m, l in BASE_LEVELS.items()
                                  if base_tag == "phase3_l4" or m not in L4_ADDITIONS}, args.k)
    print(f"{args.dataset}: {len(focal):,}/{len(users):,} focal orders; baseline {base_path.name}", flush=True)

    needs_training = any(
        method in args.methods and (args.force_retrain or not _adapter_path(ckpt, method, args).exists())
        for method in ADAPTER_PREFIXES
    )
    history_filter = [("split", "in", ["train", "val"]), ("user_id", "in", focal["user_id"].to_list())]
    orders = pd.read_parquet(proc / "orders.parquet", columns=["user_id", "order_seq", "split", "items"],
                             filters=[[("split", "==", "train")], history_filter] if needs_training else history_filter)
    user_hist = build_user_item_history(orders.loc[orders["user_id"].isin(focal["user_id"])], include_val=True)
    histories = [user_hist.get(user, {}) for user in focal["user_id"]]
    observed = [list(map(int, items)) for items in focal["observed_items"]]
    candidate_pools = [list(map(int, items)) for items in focal["candidate_pool"]]
    training_data = None
    if needs_training:
        tuning = users.loc[users["val_role"].eq("tuning")]
        val_masks = pd.read_parquet(proc / "masks.parquet", filters=[
            ("split", "==", "val"), ("mask_id", "==", MASK), ("user_id", "in", tuning["user_id"].to_list()),
        ])
        training_data = orders.loc[orders["split"].eq("train")], val_masks, tuning
    del orders

    items = pd.read_parquet(proc / "items.parquet")
    torch.cuda.synchronize()
    before = time.perf_counter()
    bct = BCTRecommender.load(ckpt / f"bct_seed{args.seed}.pt", device="cuda")
    if bct.n_items != len(items) or bct.seed != args.seed:
        raise ValueError("BCT checkpoint does not match catalog or seed")
    scores = bct.score_batch_candidates(histories, observed, candidate_pools)
    torch.cuda.synchronize()
    bct_seconds = time.perf_counter() - before
    del bct
    torch.cuda.empty_cache()

    names = load_category_names(args.dataset, items, PROJECT_ROOT / "data" / "raw" / args.dataset)
    sids = None
    if METHODS[2] in args.methods:
        sids = _semantic_ids(
            items.assign(category_name=items["category_id"].map(names)),
            PROJECT_ROOT / "data" / "semantic_ids" / args.dataset / "semantic_ids.parquet",
            PROJECT_ROOT / args.bge_model_dir,
        )
        torch.cuda.empty_cache()
    added, training = [], {}
    for method in args.methods:
        torch.manual_seed(args.seed)
        if method == METHODS[0]:
            model_path = PROJECT_ROOT / args.model_dir
            rec = rerank.LLMRerankRecommender(items.set_index("item_idx")["product_name"].fillna("").to_dict(),
                rerank.LLMRerankConfig(model_path=str(model_path), device="cuda", batch_size=args.infer_batch_size,
                                       include_history_counts=args.include_history_counts))
            checkpoint = model_path.name
        else:
            rec, checkpoint, training[method] = _adapter(method, items, names, sids, training_data, args, ckpt)
        added.append(_generate(method, rec, focal, histories, observed, candidate_pools, scores, checkpoint, args))
        print(f"{method}: {len(added[-1]):,} slates; {_summarize_audit(added[-1], args.k)}", flush=True)
        del rec
        gc.collect()
        torch.cuda.empty_cache()

    del training_data, histories, scores, observed, candidate_pools
    slate_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=slate_path.parent) as tmp:
        staged = Path(tmp) / slate_path.name
        save_slates(pd.concat(added, ignore_index=True), staged)
        table, summary = evaluate_paired(
            base, load_slates(staged), focal, items.set_index("item_idx")["category_id"].to_dict(),
            user_hist, load_training_statistics(proc), base_tag=base_tag, methods=args.methods, k=args.k,
        )
        staged.replace(slate_path)
    full_n = len(users)
    inference = {method: summary["latency"][method]["mean_ms"] * full_n / 3_600_000 for method in args.methods}
    full_bct = bct_seconds / 3600 * full_n / len(focal)
    fixed_training = sum(run["training_seconds"] for run in training.values()) / 3600
    summary.update(
        dataset=args.dataset, seed=args.seed, pool_tag=args.pool_tag, k=args.k, mask_id=MASK, run_tag=args.run_tag,
        model_path=str(PROJECT_ROOT / args.model_dir), include_history_counts=args.include_history_counts,
        max_test_orders=args.max_test_orders, full_test_orders=full_n, cohort_seed=COHORT_SEED,
        cohort_strata=focal["val_role"].value_counts().to_dict(), base_tag=base_tag, baseline_path=str(base_path),
        slate_path=str(slate_path), table_path=str(table_path), slurm_job_id=os.environ["SLURM_JOB_ID"],
        training=training,
        latency_definition={
            "l5_measured": "CUDA-synchronized batch wall time divided by actual orders; excludes model load",
            "baseline": "Inherited from stored slates at their original generation K; not re-timed at this scoring K",
        },
        runtime_projection={
            "gpu": torch.cuda.get_device_name(), "full_test_orders": full_n,
            "inference_gpu_hours": inference, "shared_bct_gpu_hours": full_bct,
            "fixed_adapter_training_gpu_hours": fixed_training, "total_gpu_hours": sum(inference.values()) + full_bct + fixed_training,
            "assumptions": "Linear extrapolation of measured throughput at this batch size and fixed training budgets. "
                           "Excludes SID construction, model loads for inference, and CPU-only analysis.",
        },
    )
    with TemporaryDirectory(dir=table_path.parent) as tmp:
        staged = Path(tmp) / table_path.name
        table.to_csv(staged, index=False)
        staged.replace(table_path)
    _write_json(summary_path, summary)
    _verify_outputs(args, job_id=os.environ["SLURM_JOB_ID"])
    print(f"PASS: {len(table)} methods × {len(focal):,} orders; {table_path}; {summary_path}", flush=True)


if __name__ == "__main__":
    main()
