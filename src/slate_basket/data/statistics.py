"""Training-only popularity, co-purchase counts, NPMI, and clipped lift (Section 4.4)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse

from slate_basket.io import atomic_output_path


@dataclass
class TrainingStatistics:
    """Global statistics computed strictly from split == 'train' orders (zero val/test leakage)."""

    n_train_orders: int
    n_items: int
    item_order_counts: np.ndarray       # shape (n_items,), int64
    item_prob: np.ndarray               # shape (n_items,), float64
    high_pop_mask: np.ndarray           # top 20% training items by frequency (Table 6)
    cooc_matrix: sparse.csr_matrix      # symmetric sparse item-item co-occurrence counts (diag=0)


def build_training_statistics(
    orders: pd.DataFrame,
    n_items: int,
    min_cooc_count: int = 2,
) -> TrainingStatistics:
    """Compute global item popularity and sparse item-item co-occurrence strictly on train orders."""
    train_orders = orders[orders["split"] == "train"]
    n_train_orders = len(train_orders)

    # Build sparse order-by-item binary incidence matrix X of shape (n_train_orders, n_items)
    indptr = np.zeros(n_train_orders + 1, dtype=np.int64)
    total_nnz = int(train_orders["n_items"].sum())
    indices = np.empty(total_nnz, dtype=np.int32)
    pos = 0
    for idx, item_list in enumerate(train_orders["items"]):
        k = len(item_list)
        indices[pos : pos + k] = item_list
        pos += k
        indptr[idx + 1] = pos

    data = np.ones(total_nnz, dtype=np.float32)
    X = sparse.csr_matrix((data, indices, indptr), shape=(n_train_orders, n_items), dtype=np.float32)

    item_counts = np.asarray(X.sum(axis=0)).ravel().astype(np.int64)
    item_prob = item_counts / max(1, n_train_orders)

    # Top 20% of items observed in training orders (Table 6 high vs. low popularity definition)
    nonzero_counts = item_counts[item_counts > 0]
    pop_thresh = float(np.quantile(nonzero_counts, 0.80)) if len(nonzero_counts) > 0 else 0.0
    high_pop_mask = item_counts >= pop_thresh

    # Co-occurrence matrix C = X^T X (sparse matrix multiplication is C-speed in SciPy)
    # To keep memory bounded on Mac, prune singletons (count < min_cooc_count) and zero diagonal.
    C = (X.T @ X).tocsr()
    C.setdiag(0.0)
    if min_cooc_count > 1:
        C.data[C.data < min_cooc_count] = 0.0
    C.eliminate_zeros()

    return TrainingStatistics(
        n_train_orders=n_train_orders,
        n_items=n_items,
        item_order_counts=item_counts,
        item_prob=item_prob,
        high_pop_mask=high_pop_mask,
        cooc_matrix=C,
    )


def save_training_statistics(stats: TrainingStatistics, out_dir: Path) -> None:
    """Persist training-only statistics to disk."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with atomic_output_path(out_dir / "train_stats.npz") as staged:
        np.savez_compressed(staged, n_train_orders=np.array([stats.n_train_orders], dtype=np.int64),
                            n_items=np.array([stats.n_items], dtype=np.int64), item_order_counts=stats.item_order_counts,
                            item_prob=stats.item_prob, high_pop_mask=stats.high_pop_mask)
    with atomic_output_path(out_dir / "train_cooc.npz") as staged:
        sparse.save_npz(staged, stats.cooc_matrix)


def load_training_statistics(in_dir: Path) -> TrainingStatistics:
    """Load persisted training-only statistics."""
    z = np.load(in_dir / "train_stats.npz")
    cooc = sparse.load_npz(in_dir / "train_cooc.npz").tocsr()
    return TrainingStatistics(
        n_train_orders=int(z["n_train_orders"][0]),
        n_items=int(z["n_items"][0]),
        item_order_counts=z["item_order_counts"],
        item_prob=z["item_prob"],
        high_pop_mask=z["high_pop_mask"],
        cooc_matrix=cooc,
    )


def build_user_item_history(
    orders: pd.DataFrame,
    include_val: bool,
) -> dict[str, dict[int, int]]:
    """Build per-user item purchase frequency dicts (train-only for val eval; train+val for test eval)."""
    allowed = {"train", "val"} if include_val else {"train"}
    sub = orders[orders["split"].isin(allowed)]
    hist: dict[str, dict[int, int]] = {}
    for user_id, item_list in zip(sub["user_id"], sub["items"]):
        d = hist.get(user_id)
        if d is None:
            d = {}
            hist[user_id] = d
        for it in item_list:
            d[it] = d.get(it, 0) + 1
    return hist


def compute_clipped_lift(
    stats: TrainingStatistics,
    item_i: int,
    item_j: int,
    clip_low: float = 0.5,
    clip_high: float = 4.0,
) -> float:
    """Compute clipped training-period lift(i, j) in [0.5, 4.0] for Pairwise-Greedy (Appendix B)."""
    ci = stats.item_order_counts[item_i]
    cj = stats.item_order_counts[item_j]
    if ci == 0 or cj == 0:
        return 1.0
    cij = float(stats.cooc_matrix[item_i, item_j])
    if cij <= 0.0:
        return clip_low
    lift = (cij * stats.n_train_orders) / (float(ci) * float(cj))
    return float(np.clip(lift, clip_low, clip_high))
