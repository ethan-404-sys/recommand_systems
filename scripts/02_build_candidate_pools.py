"""Step 2: Build frozen shared candidate pools A (N=200/500, with or without BCT) and record ceilings."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from fcntl import LOCK_EX, flock
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import sparse

from slate_basket.data.datasets import SUPPORTED_DATASETS
from slate_basket.data.statistics import build_user_item_history, load_training_statistics
from slate_basket.io import atomic_output_path
from slate_basket.models.l1_independent.bct import BCTRecommender
from slate_basket.retrieval.ceilings import compute_pool_ceilings
from slate_basket.retrieval.pool_builder import build_candidate_pool_for_order

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_MASKS = ("leave_one", "leave_multi_m3", "half_basket_main")
_HM_POOL_BATCH_SIZE = 4096
_HM_POOL_KEYS = ["split", "user_id", "order_id", "mask_id"]
_HM_CEILING_FIELDS = {
    "target_in_pool_rate": "target_in_pool_rate",
    "attainable_hits": "attainable_hits_k10",
    "attainable_recall": "attainable_recall_k10",
    "attainable_covered_categories": "attainable_covered_categories_k10",
    "attainable_catcov": "attainable_catcov_k10",
}
_HM_POOL_SCHEMA = pa.schema([
    ("split", pa.string()), ("user_id", pa.int64()), ("order_id", pa.int64()),
    ("mask_id", pa.string()), ("pool_id", pa.string()), ("candidate_pool", pa.list_(pa.int32())),
    *((name, pa.float64()) for name in _HM_CEILING_FIELDS),
])


def _select_eval_users(users_df: pd.DataFrame, max_users: int | None, seed: int = 202603) -> set[str]:
    if max_users is None or max_users >= len(users_df):
        return set(users_df["user_id"].tolist())
    # Stratified sample preserving val_role proportions (tuning / calibration / selection)
    rng = np.random.default_rng(seed)
    chosen: list[str] = []
    for _, grp in users_df.groupby("val_role", sort=True):
        frac = len(grp) / len(users_df)
        n_take = max(1, int(round(max_users * frac)))
        u_arr = np.sort(grp["user_id"].to_numpy())
        pick = rng.choice(u_arr, size=min(n_take, len(u_arr)), replace=False)
        chosen.extend(pick.tolist())
    return set(chosen)


class _HMSparseCooc:
    """Adapter for the shared ranker: CSR row sums that never densify to catalog width."""

    def __init__(self, matrix: sparse.csr_matrix):
        self.matrix = matrix

    def __getitem__(self, observed: list[int]):
        return _HMSparseRows(self.matrix[observed])


class _HMSparseRows:
    def __init__(self, rows: sparse.csr_matrix):
        self.rows = rows

    def sum(self, axis: int):
        if axis != 0:
            raise ValueError("H&M co-occurrence adapter only sums over observed items")
        # The CSR gather owns its buffers. Fold them into one row and compress
        # duplicate column IDs. Their ascending order matches flatnonzero on
        # the dense reference, including ties at the argpartition cutoff.
        rows = self.rows
        union = sparse.csr_matrix((rows.data, rows.indices, [0, rows.nnz]), shape=(1, rows.shape[1]))
        union.sum_duplicates()
        union.data[union.data <= 0] = 0
        union.eliminate_zeros()
        return union


def _build_hm_pool_for_order(history, observed, stats, popularity, pool_size):
    n_observed = len(set(observed))
    if pool_size > stats.n_items - n_observed:
        raise ValueError(
            f"H&M pool N={pool_size} exceeds the {stats.n_items - n_observed} unobserved catalog items"
        )
    # Even if all already-selected items precede backfills in popularity
    # order, the first N + |O| entries contain enough remaining candidates.
    return build_candidate_pool_for_order(
        history, observed, stats, popularity[:pool_size + n_observed], pool_size=pool_size,
    )


def _hm_key_batches(path: Path):
    with pq.ParquetFile(path) as parquet:
        missing = set(_HM_POOL_KEYS) - set(parquet.schema_arrow.names)
        if missing:
            raise ValueError(f"H&M {path.name} is missing key columns: {', '.join(sorted(missing))}")
        for batch in parquet.iter_batches(batch_size=_HM_POOL_BATCH_SIZE, columns=_HM_POOL_KEYS):
            yield batch.to_pandas()


def _hm_selected_mask_keys(
    path: Path, eval_users: pd.Index, mask_ids: set[str], parser: argparse.ArgumentParser,
) -> pd.MultiIndex:
    available: set[str] = set()
    selected_masks: set[str] = set()
    frames = []
    for keys in _hm_key_batches(path):
        if keys["mask_id"].isna().any():
            raise ValueError("H&M masks contain null mask_id keys")
        available.update(keys["mask_id"].unique())
        requested = keys.loc[keys["mask_id"].isin(mask_ids)]
        if requested["user_id"].isna().any():
            raise ValueError("H&M requested masks contain null user_id keys")
        selected = requested.loc[requested["user_id"].isin(eval_users)]
        if not selected.empty:
            if selected.isna().any().any():
                raise ValueError("H&M selected masks contain null keys")
            frames.append(selected)
            selected_masks.update(selected["mask_id"].unique())
    unknown = mask_ids - available - set(_DEFAULT_MASKS)
    if unknown:
        parser.error(f"unknown H&M --masks: {', '.join(sorted(unknown))}")
    if missing := mask_ids - selected_masks:
        raise ValueError(f"H&M requested masks have no rows for the selected users: {', '.join(sorted(missing))}")
    expected = pd.MultiIndex.from_frame(pd.concat(frames, ignore_index=True))
    if not expected.is_unique:
        raise ValueError("H&M selected masks contain duplicate keys")
    return expected


def _verify_hm_staged_pool_keys(path: Path, expected: pd.MultiIndex) -> None:
    # Re-read the staged file, not the records sent to the writer. The bitmap
    # checks uniqueness across row groups without loading any candidate lists.
    seen = np.zeros(len(expected), dtype=bool)
    for frame in _hm_key_batches(path):
        if frame.isna().any().any():
            raise ValueError("H&M staged pool contains null keys")
        keys = pd.MultiIndex.from_frame(frame)
        positions = expected.get_indexer(keys)
        if (positions < 0).any():
            raise ValueError("H&M staged pool contains unexpected keys")
        if not keys.is_unique or seen[positions].any():
            raise ValueError("H&M staged pool contains duplicate keys")
        seen[positions] = True
    if not seen.all():
        raise ValueError(f"H&M staged pool is missing {len(seen) - seen.sum():,} selected mask keys")


def _check_pool_targets(paths, overwrite):
    if not overwrite and (existing := [str(path) for path in paths if os.path.lexists(path)]):
        raise FileExistsError(f"Refusing to overwrite frozen pool artifacts: {', '.join(existing)}; pass --overwrite")


@contextmanager
def _stage_pool_pair(pool, ceilings, *, overwrite):
    pool.parent.mkdir(parents=True, exist_ok=True)
    lock_dir = pool.parent.parent / ".runtime"
    lock_dir.mkdir(exist_ok=True)
    with (lock_dir / f"{pool.parent.name}_{pool.stem}.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        _check_pool_targets((pool, ceilings), overwrite)
        # Both artifacts must be written successfully before publishing either.
        with (atomic_output_path(ceilings, exclusive=not overwrite) as staged_json,
              atomic_output_path(pool, exclusive=not overwrite) as staged_pool):
            yield staged_pool, staged_json


def _write_hm_candidate_pools(
    proc_dir: Path, pool_dir: Path, args: argparse.Namespace, eval_users: pd.Index, expected: pd.MultiIndex,
) -> None:
    """Stream H&M mask batches into a frozen no-BCT pool and aggregate test ceilings."""
    pool_size = args.pool_size
    tag = f"nobct_N{pool_size}"
    mask_ids = set(args.masks)
    if args.max_users is not None:
        tag += f"_subset{args.max_users}"
    elif mask_ids != set(_DEFAULT_MASKS):
        tag += "_subset"
    out_path = pool_dir / f"pools_{tag}.parquet"
    summary_path = pool_dir / f"ceilings_{tag}.json"
    _check_pool_targets((out_path, summary_path), args.overwrite)
    if pool_size < 1:
        raise ValueError("H&M --pool-size must be positive")
    stats = load_training_statistics(proc_dir)
    if pool_size > stats.n_items:
        raise ValueError(f"H&M pool N={pool_size} exceeds catalog size {stats.n_items}")
    stats = replace(stats, cooc_matrix=_HMSparseCooc(stats.cooc_matrix))
    popularity = np.argsort(-stats.item_order_counts, kind="mergesort").astype(np.int32)
    items = pd.read_parquet(proc_dir / "items.parquet", columns=["item_idx", "category_id"])
    item_to_cat = dict(items.itertuples(index=False, name=None))
    orders = pd.read_parquet(proc_dir / "orders.parquet", columns=["user_id", "items", "split"])
    val_hist = build_user_item_history(orders, include_val=False)
    test_hist = build_user_item_history(orders, include_val=True)
    del orders

    print(f"=== Building H&M [{tag}] for {len(eval_users):,} users (streaming, no BCT) ===", flush=True)
    n_rows = 0
    test_counts: dict[str, int] = {}
    test_sums: dict[str, np.ndarray] = {}
    mask_columns = [*_HM_POOL_KEYS, "observed_items", "target_items"]
    with _stage_pool_pair(out_path, summary_path, overwrite=args.overwrite) as (tmp_pool, tmp_summary):
        with pq.ParquetFile(proc_dir / "masks.parquet") as masks, pq.ParquetWriter(tmp_pool, _HM_POOL_SCHEMA) as writer:
            for batch in masks.iter_batches(batch_size=_HM_POOL_BATCH_SIZE, columns=mask_columns):
                frame = batch.to_pandas()
                selected = frame[(eval_users.get_indexer(frame["user_id"]) >= 0) & frame["mask_id"].isin(mask_ids)]
                records = []
                for row in selected.itertuples(index=False):
                    histories = val_hist if row.split == "val" else test_hist
                    pool = _build_hm_pool_for_order(
                        histories.get(row.user_id, {}), row.observed_items, stats, popularity, pool_size,
                    )
                    if len(pool) != pool_size:
                        raise RuntimeError(f"H&M order {row.order_id}: expected pool size {pool_size}, got {len(pool)}")
                    pool_set = set(pool)
                    if not pool_set.isdisjoint(row.observed_items):
                        raise RuntimeError(f"H&M order {row.order_id}: candidate pool contains observed items")
                    if len(pool_set) != len(pool):
                        raise RuntimeError(f"H&M order {row.order_id}: candidate pool contains duplicate items")
                    # Target labels only annotate the pool after retrieval.
                    ceilings = compute_pool_ceilings(row.target_items, pool, item_to_cat, k=10)
                    records.append({
                        "split": row.split, "user_id": row.user_id, "order_id": row.order_id,
                        "mask_id": row.mask_id, "pool_id": tag, "candidate_pool": pool, **ceilings,
                    })
                    if row.split == "test":
                        if row.mask_id not in test_counts:
                            test_counts[row.mask_id] = 0
                            test_sums[row.mask_id] = np.zeros(len(_HM_CEILING_FIELDS), dtype=np.float64)
                        test_counts[row.mask_id] += 1
                        test_sums[row.mask_id] += tuple(ceilings[key] for key in _HM_CEILING_FIELDS)
                if records:
                    writer.write_table(pa.Table.from_pylist(records, schema=_HM_POOL_SCHEMA))
                    n_rows += len(records)
        _verify_hm_staged_pool_keys(tmp_pool, expected)
        summary = {"retriever_bct_seed": None, "cooc_split": "train_only"}
        for mask_id, count in sorted(test_counts.items()):
            means = (test_sums[mask_id] / count).tolist()
            summary[mask_id] = {"n_orders": count, **dict(zip(_HM_CEILING_FIELDS.values(), means))}
        tmp_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {n_rows:,} pools -> {out_path}")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build frozen shared candidate pools and record ceilings.",
        epilog=("H&M uses nobct_N{N} for all users and the three core masks, nobct_N{N}_subset for "
                "mask-only subsets, and nobct_N{N}_subset{max_users} for any explicit user cap."),
    )
    parser.add_argument("--dataset", required=True, choices=SUPPORTED_DATASETS)
    parser.add_argument("--pool-size", type=int, default=200)
    parser.add_argument("--retriever-bct-seed", type=int, default=13, help="Frozen BCT checkpoint seed for retrieval")
    parser.add_argument("--seed", type=int, help="Deprecated pipeline training seed; does not select the retriever")
    parser.add_argument("--no-bct", action="store_true", help="Exclude BCT from legacy datasets; H&M never uses BCT")
    parser.add_argument("--overwrite", action="store_true", help="Explicitly replace existing frozen pool and ceilings")
    parser.add_argument("--workers", type=int, default=8, help="Thread workers for legacy datasets (H&M streams)")
    parser.add_argument(
        "--masks",
        nargs="+",
        default=list(_DEFAULT_MASKS),
        help="Mask regimes to build candidate pools for",
    )
    parser.add_argument(
        "--max-users",
        type=int,
        default=None,
        help="Optional stratified user cap for fast local iteration (default: all eligible users)",
    )
    args = parser.parse_args()

    proc_dir = PROJECT_ROOT / "data" / "processed" / args.dataset
    pool_dir = PROJECT_ROOT / "data" / "pools" / args.dataset
    if args.dataset == "hm_fashion":
        if args.max_users is not None and args.max_users <= 0:
            parser.error("H&M --max-users must be positive")
        users = pd.read_parquet(proc_dir / "users.parquet", columns=["user_id", "val_role"])
        if args.max_users is None or args.max_users >= len(users):
            eval_users = pd.Index(users["user_id"])
        else:
            eval_users = pd.Index(list(_select_eval_users(users, args.max_users)), dtype=np.int64)
        expected = _hm_selected_mask_keys(proc_dir / "masks.parquet", eval_users, set(args.masks), parser)
        if args.seed is not None:
            print(f"Ignoring legacy --seed={args.seed}: H&M always uses no-BCT retrieval.", flush=True)
        _write_hm_candidate_pools(proc_dir, pool_dir, args, eval_users, expected)
        return

    pool_tag = f"nobct_N{args.pool_size}" if args.no_bct else f"main_N{args.pool_size}"
    out_path = pool_dir / f"pools_{pool_tag}.parquet"
    summary_path = pool_dir / f"ceilings_{pool_tag}.json"
    _check_pool_targets((out_path, summary_path), args.overwrite)
    items_df = pd.read_parquet(proc_dir / "items.parquet")
    orders_df = pd.read_parquet(proc_dir / "orders.parquet")
    users_df = pd.read_parquet(proc_dir / "users.parquet")
    masks_df = pd.read_parquet(proc_dir / "masks.parquet")
    stats = load_training_statistics(proc_dir)

    item_to_cat = dict(zip(items_df["item_idx"].to_numpy(), items_df["category_id"].to_numpy()))
    top_popular_items = np.argsort(-stats.item_order_counts, kind="mergesort").astype(np.int32)

    eval_users = _select_eval_users(users_df, args.max_users)
    sub_masks = masks_df[
        masks_df["user_id"].isin(eval_users) & masks_df["mask_id"].isin(args.masks)
    ].reset_index(drop=True)

    # Zero-leakage histories: val uses train-only; test uses train+val (Sec. 4.2)
    val_hist = build_user_item_history(orders_df, include_val=False)
    test_hist = build_user_item_history(orders_df, include_val=True)

    bct: BCTRecommender | None = None
    if not args.no_bct:
        if args.seed is not None and args.seed != args.retriever_bct_seed:
            print(f"Legacy --seed={args.seed} does not affect retrieval; using BCT seed {args.retriever_bct_seed}.", flush=True)
        bct_path = PROJECT_ROOT / "outputs" / "checkpoints" / args.dataset / f"bct_seed{args.retriever_bct_seed}.pt"
        if not bct_path.exists():
            raise FileNotFoundError(
                f"BCT checkpoint not found at {bct_path}. Run scripts/03_train_models.py first or pass --no-bct."
            )
        bct = BCTRecommender.load(bct_path)
        if bct.seed != args.retriever_bct_seed or bct.n_items != len(items_df):
            raise ValueError("Retriever BCT checkpoint does not match requested seed/catalog")

    print(
        f"=== Building shared candidate pool [{pool_tag}] for {args.dataset}: "
        f"{len(eval_users):,} users, {len(sub_masks):,} masked orders (workers={args.workers}) ===",
        flush=True,
    )

    # Compute BCT top-catalog candidates in fast GPU batches when enabled
    bct_top_items: np.ndarray | None = None
    bct_top_scores: np.ndarray | None = None
    if bct is not None:
        hist_list = [
            (val_hist.get(r.user_id, {}) if r.split == "val" else test_hist.get(r.user_id, {}))
            for r in sub_masks.itertuples(index=False)
        ]
        obs_list = [list(r.observed_items) for r in sub_masks.itertuples(index=False)]
        bct_top_items, bct_top_scores = bct.topk_catalog_batch(
            hist_list, obs_list, top_n=args.pool_size + 50, batch_size=512
        )

    rows_data = list(sub_masks.itertuples(index=False))
    n_total = len(rows_data)

    def _build_chunk(bounds: tuple[int, int]) -> list[dict]:
        s_idx, e_idx = bounds
        out: list[dict] = []
        for idx in range(s_idx, e_idx):
            r = rows_data[idx]
            u_hist = val_hist.get(r.user_id, {}) if r.split == "val" else test_hist.get(r.user_id, {})
            pool = build_candidate_pool_for_order(
                user_hist_freq=u_hist,
                observed_items=r.observed_items,
                stats=stats,
                top_popular_items=top_popular_items,
                pool_size=args.pool_size,
                bct_top_items=bct_top_items[idx] if bct_top_items is not None else None,
                bct_top_scores=bct_top_scores[idx] if bct_top_scores is not None else None,
            )
            obs_set = set(int(x) for x in r.observed_items)
            assert obs_set.isdisjoint(pool), "Candidate pool contains observed items!"
            assert len(pool) == args.pool_size, f"Expected pool size {args.pool_size}, got {len(pool)}"

            ceil = compute_pool_ceilings(r.target_items, pool, item_to_cat, k=10)
            out.append(
                {
                    "split": r.split,
                    "user_id": r.user_id,
                    "order_id": r.order_id,
                    "mask_id": r.mask_id,
                    "pool_id": pool_tag,
                    "candidate_pool": pool,
                    **ceil,
                }
            )
        return out

    n_workers = max(1, min(args.workers, n_total))
    chunk_size = max(1, (n_total + n_workers * 4 - 1) // (n_workers * 4))
    chunks = [(s, min(n_total, s + chunk_size)) for s in range(0, n_total, chunk_size)]

    records: list[dict] = []
    if n_workers == 1:
        for b in chunks:
            records.extend(_build_chunk(b))
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            for part in ex.map(_build_chunk, chunks):
                records.extend(part)

    pools_df = pd.DataFrame.from_records(records)

    # Print ceiling summary on test split
    summary = {"retriever_bct_seed": args.retriever_bct_seed if bct is not None else None}
    test_p = pools_df[pools_df["split"] == "test"]
    for mid, grp in test_p.groupby("mask_id", sort=True):
        summary[str(mid)] = {
            "n_orders": int(len(grp)),
            "target_in_pool_rate": float(grp["target_in_pool_rate"].mean()),
            "attainable_hits_k10": float(grp["attainable_hits"].mean()),
            "attainable_recall_k10": float(grp["attainable_recall"].mean()),
            "attainable_covered_categories_k10": float(grp["attainable_covered_categories"].mean()),
            "attainable_catcov_k10": float(grp["attainable_catcov"].mean()),
        }
    with _stage_pool_pair(out_path, summary_path, overwrite=args.overwrite) as (tmp_pool, tmp_summary):
        pools_df.to_parquet(tmp_pool, index=False)
        tmp_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved pools -> {out_path}")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
