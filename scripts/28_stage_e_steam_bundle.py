#!/usr/bin/env python3
"""Run the CPU-only Stage E Steam curated-bundle control on explicit input paths."""

import argparse
import csv
import json
import os
import stat
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slate_basket.data.steam_bundle import (
    DOMAIN_ROLE,
    INPUT_FILES,
    MASK_MODES,
    SPLIT_MODES,
    SPLIT_PERCENT,
    VAL_ROLE_PERCENT,
    build_steam_bundle_instances,
    fit_steam_bundle_stats,
    load_steam_bundle_data,
    split_steam_bundles,
    verify_steam_split_no_leakage,
)
from slate_basket.evaluation.bundle_metrics import (
    BOOTSTRAP_PROTOCOL,
    GROUP_ESTIMAND,
    METHODS,
    N_RESAMPLES,
    UNKNOWN_GENRE_DENOMINATOR,
    BundleSlate,
    evaluate_bundle_slates,
    paired_bundle_contrasts,
    rank_bundle_request,
)
from slate_basket.evaluation.receipts import write_receipt
from slate_basket.io import atomic_output_path

ARTIFACTS = ("slates.csv", "summary.csv", "summary.json", "paired_contrasts.csv", "receipt.json")
SLATE_HEADER = ("instance_id", "method", "slate")
DATASET = "steam_bundle"
PROTOCOL_PREFIX = "stage_e_steam_bundle"
PROTOCOL = f"{PROTOCOL_PREFIX}_v5"
LOCK_DIR = ".stage_e_steam_bundle.lock"


@contextmanager
def _output_lock(output_dir):
    """A killed writer can leave a lock; only an operator may clear it after checking."""
    output_dir.mkdir(parents=True, exist_ok=True)
    lock = output_dir / LOCK_DIR
    try:
        lock.mkdir(mode=0o700)
    except FileExistsError:
        raise FileExistsError(f"Stage E writer lock already exists: {lock}. If stale, verify no writer is active "
                              "before manually removing the empty lock directory.") from None
    try:
        yield
    finally:
        lock.rmdir()


def _unique_receipt_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _require_overwrite_owner(path):
    error = f"Refusing to overwrite: {path} must be a regular, non-symlink Stage E Steam receipt"
    try:
        metadata = path.lstat()
        if not stat.S_ISREG(metadata.st_mode):
            raise ValueError("not a regular receipt file")
        receipt = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_receipt_object)
        # Reject nonfinite numbers, including finite-syntax exponents overflowing to infinity.
        json.dumps(receipt, allow_nan=False)
    except (OSError, ValueError, RecursionError) as exc:
        raise ValueError(f"{error} (missing, unreadable, or invalid strict JSON)") from exc
    protocol = receipt.get("protocol") if isinstance(receipt, dict) else None
    if (not isinstance(protocol, str) or (protocol != PROTOCOL_PREFIX and not protocol.startswith(PROTOCOL_PREFIX + "_"))
            or receipt.get("dataset") != DATASET):
        raise ValueError(f"{error} (foreign or missing dataset/protocol)")
    return receipt, (metadata.st_dev, metadata.st_ino)


def _preflight(output_dir, *, overwrite):
    paths = {name: output_dir / name for name in ARTIFACTS}
    existing = [path for path in paths.values() if os.path.lexists(path)]
    owner = _require_overwrite_owner(paths["receipt.json"]) if existing and overwrite else None
    for path in existing:
        if not overwrite or path.is_dir():
            raise FileExistsError(f"Refusing to overwrite {path}")
    return paths, owner


def _write_slates(path, pairs, stats, catalog_item_genres):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(SLATE_HEADER)
        for instance, request in pairs:
            candidate_genres = {item: catalog_item_genres[item] for item in request.candidate_pool
                                if item in catalog_item_genres}
            for method, slate in rank_bundle_request(request, stats, candidate_genres).items():
                writer.writerow((instance.instance_id, method, json.dumps(slate, separators=(",", ":"))))


def _read_slates(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if tuple(next(reader, ())) != SLATE_HEADER:
            raise ValueError("Invalid Steam slate header")
        for instance_id, method, data in reader:
            slate = json.loads(data)
            if not isinstance(slate, list) or any(type(item) is not int or item < 0 for item in slate):
                raise ValueError("Invalid Steam stored slate item IDs")
            yield BundleSlate(instance_id, method, tuple(slate))


def run(args):
    with _output_lock(args.output_dir):
        _run_locked(args)


def _run_locked(args):
    paths, previous_owner = _preflight(args.output_dir, overwrite=args.overwrite)
    receipt_path = paths["receipt.json"]
    data = load_steam_bundle_data(args.raw_dir)
    split = split_steam_bundles(data.bundles, split_mode=args.split_mode, seed=args.seed)
    checks = verify_steam_split_no_leakage(split, split_mode=args.split_mode)
    stats = fit_steam_bundle_stats(split)
    if not stats.n_train_member_sets:
        raise ValueError("No train member sets; Stage E baselines cannot be fit")
    sizes = args.observed_sizes if args.observed_sizes is not None else (1, 2, 3)
    pairs = build_steam_bundle_instances(split, stats, seed=args.seed, mask_mode=args.mask_mode,
                                         observed_sizes=sizes, min_bundle_size=args.min_bundle_size,
                                         pool_size=args.pool_size)
    if not pairs:
        raise ValueError("No eligible test bundles under these split and mask settings")

    # Claim the rendered cohort before ExitStack publishes any named artifact.
    # A failed first publication, like a failed overwrite, leaves a recoverable claim.
    claim = {"receipt_version": 1, "status": "in_progress", "dataset": DATASET, "protocol": PROTOCOL}
    with ExitStack() as staging:
        staged = {name: staging.enter_context(atomic_output_path(paths[name], exclusive=previous_owner is None))
                  for name in ARTIFACTS if name != "receipt.json"}
        _write_slates(staged["slates.csv"], pairs, stats, data.catalog_item_genres)
        scores, summary = evaluate_bundle_slates(_read_slates(staged["slates.csv"]), pairs, data.evaluation_item_genres)
        contrasts = paired_bundle_contrasts(scores, seed=args.bootstrap_seed)
        summary.to_csv(staged["summary.csv"], index=False)
        records = summary.astype(object).where(summary.notna(), None).to_dict(orient="records")
        payload = {"domain_role": DOMAIN_ROLE, "group_estimand": GROUP_ESTIMAND,
                   "unknown_genre_denominator": UNKNOWN_GENRE_DENOMINATOR,
                   "summary": records}
        staged["summary.json"].write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        contrasts.to_csv(staged["paired_contrasts.csv"], index=False)
        if previous_owner is not None and _require_overwrite_owner(receipt_path) != previous_owner:
            raise FileExistsError(f"Refusing to overwrite: receipt changed after preflight: {receipt_path}")
        write_receipt(receipt_path, claim, overwrite=previous_owner is not None)
        claimed_receipt, claim_file = _require_overwrite_owner(receipt_path)
        if claimed_receipt != claim:
            raise FileExistsError(f"Refusing to publish: receipt claim changed: {receipt_path}")

    receipt = {
        "receipt_version": 1, "status": "ok", "protocol": PROTOCOL,
        "dataset": DATASET, "domain_role": DOMAIN_ROLE,
        "input_files": list(INPUT_FILES), "artifacts": list(ARTIFACTS), "methods": list(METHODS),
        "settings": {"seed": args.seed, "split_mode": args.split_mode, "mask_mode": args.mask_mode,
                     "observed_sizes": sorted(sizes) if args.mask_mode == "fixed_observed" else None,
                     "min_bundle_size": args.min_bundle_size, "pool_size": args.pool_size, "k": 10,
                     "split_percent": SPLIT_PERCENT, "val_role_percent": VAL_ROLE_PERCENT,
                     "bootstrap_seed": args.bootstrap_seed, "bootstrap_resamples": N_RESAMPLES},
        "audit": data.audit, "split_verification": checks, "n_train_member_sets": stats.n_train_member_sets,
        "n_train_catalog_items": len(stats.catalog), "n_test_instances": len(pairs), "n_slates": len(scores),
        "catalog_and_pool": "Retrieve top N unobserved items by train member-set frequency descending, "
                            "then item ID ascending. Present the selected items by ascending item ID; "
                            "Pool-prefix@10 follows display order, while Pop ranks by train frequency. "
                            "All hidden targets are retained, including out-of-pool items.",
        "pop_cooc": "One count per canonical train member set. Cooc probability is the mean empirical "
                    "conditional frequency given each known observed item, with marginal Pop fallback "
                    "when no observed item is known. No tuning or calibration; Cooc ties use Pop then ID.",
        "cg": "Exact greedy multilabel expected marginal coverage under independent hit probabilities; "
              "gain ties use Cooc order, including when every gain is zero. Candidate genres use only the "
              "independent steam_games.json.gz catalog; no bundle-member genres at any split.",
        "genre_protocol": "Hit-only credits exact hits; slate-union credits target genre overlap from any slate item. "
                          "Evaluation and audit use the Stage A bundle-member + games genre union. The denominator "
                          "is the known target genre union. Unknown-only targets give a missing metric.",
        "unknown_genre_denominator": UNKNOWN_GENRE_DENOMINATOR,
        "group_estimand": GROUP_ESTIMAND,
        "paired_inference": BOOTSTRAP_PROTOCOL,
    }
    if _require_overwrite_owner(receipt_path) != (claim, claim_file):
        raise FileExistsError(f"Refusing to publish: receipt claim changed: {receipt_path}")
    write_receipt(receipt_path, receipt, overwrite=True)
    print(f"Stage E PASS: {len(pairs)} test instances, {len(scores)} stored slates in {args.output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--bootstrap-seed", type=int, default=202602)
    parser.add_argument("--split-mode", choices=SPLIT_MODES, default="member_set")
    parser.add_argument("--mask-mode", choices=MASK_MODES, default="half_bundle")
    parser.add_argument("--observed-sizes", type=int, nargs="+", choices=(1, 2, 3))
    parser.add_argument("--min-bundle-size", type=int, default=4)
    parser.add_argument("--pool-size", type=int, default=200)
    parser.add_argument("--overwrite", action="store_true",
                        help="replace existing artifacts only with a valid Stage E Steam ownership receipt")
    args = parser.parse_args()
    if args.seed < 0 or args.bootstrap_seed < 0 or args.min_bundle_size < 2 or args.pool_size < 1:
        parser.error("seeds must be nonnegative, min-bundle-size >= 2 and pool-size >= 1")
    if args.observed_sizes is not None and (args.mask_mode != "fixed_observed"
                                          or len(set(args.observed_sizes)) != len(args.observed_sizes)):
        parser.error("--observed-sizes requires fixed_observed and distinct values")
    try:
        run(args)
    except (OSError, EOFError, ValueError) as exc:
        parser.exit(1, f"Stage E failed: {exc}\n")


if __name__ == "__main__":
    main()
