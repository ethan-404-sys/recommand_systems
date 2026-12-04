"""Append three L4 methods to a verified Phase 2 stored-slate run on GPU."""

from __future__ import annotations

import argparse
import fcntl
import importlib
import math
import os
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# The shared venv may have an editable install pointing at a different checkout.
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from slate_basket.analysis.study1_misalignment import METHOD_ORDER
from slate_basket.data.datasets import SUPPORTED_DATASETS
from slate_basket.data.statistics import build_user_item_history
from slate_basket.evaluation.slate_store import load_slates, save_slates
from slate_basket.models.l4_generative.ddbc_h import DDBCHConfig, DDBCHRecommender
from slate_basket.models.l4_generative.dmsg_h import DMSGConfig, DMSGRecommender
from slate_basket.models.l4_generative.tiger_set import TIGERSetConfig, TIGERSetRecommender
from slate_basket.models.l5_llm.semantic_ids import (
    encode_item_texts, fit_residual_semantic_ids, load_semantic_ids, save_semantic_ids,
)
from slate_basket.verify import PHASE3_L4_ADDITIONS

KEYS = ["split", "mask_id", "user_id", "order_id"]
BASE_METHODS = {method for level, method in METHOD_ORDER if level in {"L0", "L1", "L2", "L3", "L4"}} - PHASE3_L4_ADDITIONS


@contextmanager
def _temp_path(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}.", suffix=path.suffix, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        yield staged
    finally:
        staged.unlink(missing_ok=True)


def _semantic_ids(items: pd.DataFrame, path: Path, args: argparse.Namespace):
    # save/load_semantic_ids use a JSON sidecar. Lock the pair and publish the
    # parquet last; concurrent seeds reuse a complete catalog, never a partial write.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file() and not args.force_sid:
            mapping, meta = load_semantic_ids(path)
        else:
            model_dir = PROJECT_ROOT / args.bge_model_dir
            print(f"Encoding {len(items):,} catalog items with {model_dir}", flush=True)
            emb = encode_item_texts(items, model_dir, device="cuda")
            mapping, meta = fit_residual_semantic_ids(
                emb, item_indices=items["item_idx"].to_numpy(),
                n_codebooks=3, codebook_size=args.codebook_size, seed=42,
            )
            with _temp_path(path) as staged:
                try:
                    save_semantic_ids(mapping, staged, meta)
                    os.replace(staged.with_suffix(".json"), path.with_suffix(".json"))
                    os.replace(staged, path)
                finally:
                    staged.with_suffix(".json").unlink(missing_ok=True)
    if mapping.keys() != set(items["item_idx"]):
        raise ValueError(f"Semantic IDs do not cover this catalog: {path}; rerun with --force-sid --force-retrain")
    print(f"Semantic IDs: {path} (vocab sizes {meta['vocab_sizes']})", flush=True)
    return mapping


def _check_coverage(slates: pd.DataFrame, expected: pd.MultiIndex, methods: set[str]) -> None:
    actual = set(slates["method"].unique())
    if actual != methods:
        raise ValueError(f"Wrong slate method set: missing={sorted(methods - actual)}, unexpected={list(actual - methods)}")
    for method, rows in slates.groupby("method", sort=False):
        keys = pd.MultiIndex.from_frame(rows[KEYS])
        if len(keys) != len(expected) or not keys.is_unique or not keys.isin(expected).all():
            raise ValueError(f"{method} does not have exactly one slate per frozen (split, mask_id, user_id, order_id)")


def _generate(model, args, evaluation, histories, checkpoint):
    obs = evaluation["observed_items"].to_list()
    pools = evaluation["candidate_pool"].to_list()
    is_tiger = model.name == "TIGER-Set"
    is_dmsg = model.name == "DMSG-H"
    passes = (args.k if is_tiger else model.cfg.n_infer_steps if is_dmsg else model._forward_passes(args.k))
    # DMSG's public API starts a new RNG stream per call. Use reproducible,
    # independent per-batch seeds rather than replaying the same noise each batch.
    rng = np.random.default_rng(args.seed)
    slates = []
    latency_ms = np.empty(len(evaluation))
    for start in range(0, len(evaluation), args.batch_size):
        stop = min(start + args.batch_size, len(evaluation))
        sub = slice(start, stop)
        kwargs = {"seed": int(rng.integers(2**63))} if is_dmsg else {}
        torch.cuda.synchronize()
        before = time.perf_counter()
        result = model.generate_slates_batch(
            histories[sub], obs[sub], pools[sub], k=args.k, batch_size=args.batch_size, **kwargs,
        )
        torch.cuda.synchronize()
        # Synchronized batch wall time amortized over its actual number of orders.
        latency_ms[sub] = (time.perf_counter() - before) * 1000 / (stop - start)
        batch = result[0] if is_tiger else result
        for slate, observed, pool in zip(batch, obs[sub], pools[sub], strict=True):
            unique = set(slate)
            if len(slate) != args.k or len(unique) != args.k or not unique.issubset(pool) or not unique.isdisjoint(observed):
                raise ValueError(f"{model.name} produced an invalid K={args.k} slate at row {len(slates)}")
            slates.append(slate)
    print(f"{model.name}: {len(slates):,} slates, {latency_ms.mean():.3f} ms/order, {passes} passes", flush=True)
    return evaluation[KEYS].assign(
        dataset=args.dataset, method=model.name, level="L4", checkpoint=checkpoint.stem,
        seed=args.seed, pool_id=args.pool_tag, k=args.k, slate=slates,
        latency_ms=latency_ms, forward_passes=passes,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=SUPPORTED_DATASETS)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--pool-tag", default="main_N200")
    parser.add_argument("--base-slates-tag", default="phase2")
    parser.add_argument("--out-slates-tag", default="phase3_l4")
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--bge-model-dir", type=Path, default=Path("data/models/bge-base-en-v1.5"))
    parser.add_argument("--codebook-size", type=int, default=128)
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--force-sid", action="store_true")
    args = parser.parse_args()
    if args.seed < 0 or min(args.k, args.epochs, args.batch_size, args.patience, args.d_model, args.codebook_size) < 1:
        parser.error("seed must be nonnegative, and budgets and training sizes must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0 or args.d_model % 4:
        parser.error("--lr must be finite and positive; --d-model must be divisible by 4")
    if any(not re.fullmatch(r"[\w-]+", tag) for tag in (args.pool_tag, args.base_slates_tag, args.out_slates_tag)):
        parser.error("tags must contain only letters, digits, underscores or hyphens")
    if args.base_slates_tag == args.out_slates_tag:
        parser.error("base and output slate tags must differ to preserve the existing run")
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        parser.error("run L4 expansion on a Slurm GPU allocation")

    proc_dir = PROJECT_ROOT / "data" / "processed" / args.dataset
    pool_dir = PROJECT_ROOT / "data" / "pools" / args.dataset
    slate_dir = PROJECT_ROOT / "outputs" / "slates" / args.dataset
    ckpt_dir = PROJECT_ROOT / "outputs" / "checkpoints" / args.dataset
    suffix = f"_{args.pool_tag}_seed{args.seed}.parquet"
    base = load_slates(slate_dir / f"slates_{args.base_slates_tag}{suffix}")
    stale = base["method"].isin(PHASE3_L4_ADDITIONS)
    if stale.any():
        base = base.loc[~stale].copy()
    if any(not base[col].eq(value).all() for col, value in (
        ("dataset", args.dataset), ("seed", args.seed), ("pool_id", args.pool_tag), ("k", args.k),
    )):
        raise ValueError("Base slates do not match the requested dataset, seed, pool tag or K")

    masks = pd.read_parquet(proc_dir / "masks.parquet")
    pools = pd.read_parquet(pool_dir / f"pools_{args.pool_tag}.parquet", columns=KEYS + ["candidate_pool"])
    evaluation = pools.merge(masks[KEYS + ["observed_items"]], on=KEYS, how="left", validate="one_to_one")
    del pools
    if evaluation.empty or not evaluation["split"].isin(["val", "test"]).all() or evaluation["observed_items"].isna().any():
        raise ValueError("Frozen pools must be nonempty val/test instances with matching masks")
    expected = pd.MultiIndex.from_frame(evaluation[KEYS])
    _check_coverage(base, expected, BASE_METHODS)

    items = pd.read_parquet(proc_dir / "items.parquet")
    n_items = len(items)
    sid_path = PROJECT_ROOT / "data" / "semantic_ids" / args.dataset / "semantic_ids.parquet"
    mapping = _semantic_ids(items, sid_path, args)
    orders = pd.read_parquet(proc_dir / "orders.parquet")
    configs = dict(d_model=args.d_model, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, patience=args.patience)
    specs = [
        ("tiger_set", TIGERSetRecommender, TIGERSetConfig(**configs)),
        ("dmsg_h", DMSGRecommender, DMSGConfig(**configs, n_slots=max(20, args.k))),
        ("ddbc_h", DDBCHRecommender, DDBCHConfig(**configs, max_slate_size=max(20, args.k))),
    ]
    train_data = tuning = None
    if args.force_retrain or any(not (ckpt_dir / f"{name}_seed{args.seed}.pt").is_file() for name, _, _ in specs):
        # Import the numbered Phase 2 entry point without running its CLI or
        # maintaining a second implementation of the split/basket protocol.
        phase2 = importlib.import_module("03_train_models")
        users = pd.read_parquet(proc_dir / "users.parquet")
        train_data, unused_sas = phase2._build_incremental_train_examples(orders.loc[orders["split"] == "train"])
        del unused_sas
        tuning, unused_sas = phase2._build_val_tuning_data(orders, users, masks)
        del unused_sas, users
        print(f"{len(train_data):,} chronological train baskets; {len(tuning[0]):,} tuning baskets", flush=True)
    del masks

    val_hist = build_user_item_history(orders, include_val=False)
    test_hist = build_user_item_history(orders, include_val=True)
    del orders
    histories = [(val_hist if split == "val" else test_hist).get(user, {})
                 for split, user in evaluation[["split", "user_id"]].itertuples(index=False, name=None)]
    del val_hist, test_hist

    added = []
    for name, cls, cfg in specs:
        path = ckpt_dir / f"{name}_seed{args.seed}.pt"
        if path.is_file() and not args.force_retrain:
            print(f"Loading checkpoint {path}", flush=True)
            model = cls.load(path, device="cuda")
            if model.n_items != n_items or model.seed != args.seed or (name == "tiger_set" and model.item_to_sid != mapping):
                raise ValueError(f"Checkpoint {path} does not match the catalog, seed or SIDs; use --force-retrain")
            if args.k > getattr(model.cfg, "n_slots", getattr(model.cfg, "max_slate_size", args.k)):
                raise ValueError(f"Checkpoint {path} does not support K={args.k}; use --force-retrain")
        else:
            print(f"Training {cls.name} (seed={args.seed})", flush=True)
            torch.manual_seed(args.seed)
            extra = {"item_to_sid": mapping} if name == "tiger_set" else {}
            model = cls(n_items, config=cfg, device="cuda", **extra)
            model.fit(train_data, val_data=tuning, seed=args.seed, val_role="tuning")
            with _temp_path(path) as staged:
                model.save(staged)
                os.replace(staged, path)
        added.append(_generate(model, args, evaluation, histories, path))
        del model

    merged = pd.concat([base, *added], ignore_index=True)
    _check_coverage(merged, expected, BASE_METHODS | PHASE3_L4_ADDITIONS)
    out_path = slate_dir / f"slates_{args.out_slates_tag}{suffix}"
    with _temp_path(out_path) as staged:
        save_slates(merged, staged)
        os.replace(staged, out_path)
    print(f"Stored {len(merged):,} rows (15 methods × {len(expected):,} instances): {out_path}", flush=True)


if __name__ == "__main__":
    main()
