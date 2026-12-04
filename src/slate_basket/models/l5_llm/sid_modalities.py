"""Phase 10B SID inputs and fail-closed mapping receipts (separate from legacy SIDs)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .semantic_ids import fit_residual_semantic_ids, format_sid, save_semantic_ids

MODALITIES = ("text_only", "behavior_only", "text_behavior")
CODEBOOK_SIZE = 128  # Match the existing L5 fit; c3 is a collision rank, not a fourth centroid.
QUANTIZER_SEED = 42
MAPPING_FILE = "item_sid_mapping.json"
SUMMARY_FILE = "sid_modality_summary.json"
COLD_RULE = "zero_behavior; fusion uses unit text with a zero behavioral half"


def train_only_titles(items, transactions, orders):
    """OR2 modal descriptions from cleaned training (customer, invoice, item) lines.

    Break modal ties lexicographically as the OR2 loader does. Use StockCode for
    items with no training description; never fall back to the full-period title.
    """
    keys = ["user_id", "order_id"]
    train = orders.loc[orders["split"].eq("train"), keys + ["items"]]
    eligible = train.explode("items").rename(columns={"items": "item_idx"}).dropna(subset=["item_idx"])
    raw_text = ["Customer ID", "Invoice", "StockCode", "Description"]
    tx = transactions[raw_text + ["Quantity", "Price"]].copy()
    for col in raw_text:
        tx[col] = tx[col].fillna("").astype(str).str.strip()
    tx["Customer ID"] = tx["Customer ID"].str.replace(r"^([0-9]+)\.0+$", r"\1", regex=True)
    q, p = (pd.to_numeric(tx[col], errors="coerce") for col in ("Quantity", "Price"))
    tx = tx.loc[q.gt(0) & np.isfinite(q) & p.gt(0) & np.isfinite(p)
                & tx["Description"].ne("") & ~tx["Invoice"].str.upper().str.startswith("C")]
    tx = tx.rename(columns=dict(zip(raw_text[:3], [*keys, "orig_product_id"], strict=True)))
    tx = tx.merge(items[["orig_product_id", "item_idx"]], on="orig_product_id", validate="many_to_one")
    tx = tx.merge(eligible, on=[*keys, "item_idx"], validate="many_to_one")
    modal = (tx.groupby(["item_idx", "Description"]).size().rename("count").reset_index()
             .sort_values(["item_idx", "count", "Description"], ascending=[True, False, True])
             .drop_duplicates("item_idx").set_index("item_idx")["Description"])
    titles = items["item_idx"].map(modal)
    return items.assign(product_name=titles.fillna(items["orig_product_id"].astype(str))), int(titles.isna().sum())


def unit_rows(vectors, n_items):
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != n_items or not vectors.shape[1] or not np.isfinite(vectors).all():
        raise ValueError("Expected one finite embedding row per catalog item")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


def modality_vectors(modality, train_counts, *, text=None, behavior=None, text_weight=0.5):
    if modality not in MODALITIES or not 0 <= text_weight <= 1:
        raise ValueError("Invalid SID modality or text weight")
    counts = np.asarray(train_counts)
    if counts.ndim != 1 or not len(counts) or counts.dtype.kind not in "iu" or (counts < 0).any():
        raise ValueError("Expected nonnegative integer training counts, in item order")
    cold = counts == 0
    dims = {"text": 0, "behavior": 0}
    if modality != "behavior_only":
        text = unit_rows(text, len(counts))
        if not np.any(text, axis=1).all():
            raise ValueError("Every text embedding must be nonzero")
        dims["text"] = text.shape[1]
    if modality != "text_only":
        behavior = np.asarray(behavior, dtype=np.float32).copy()
        if behavior.ndim != 2 or len(behavior) != len(counts):
            raise ValueError("Behavioral embeddings must align with training counts")
        behavior[cold] = 0  # Ignore arbitrary, possibly nonzero checkpoint vectors for cold items.
        behavior = unit_rows(behavior, len(counts))
        if not np.any(behavior[~cold], axis=1).all():
            raise ValueError("Warm items need nonzero learned behavioral embeddings")
        dims["behavior"] = behavior.shape[1]
    if modality == "text_only":
        vectors = text
    elif modality == "behavior_only":
        vectors = behavior
    else:
        vectors = np.concatenate([text * np.sqrt(np.float32(text_weight)),
                                  behavior * np.sqrt(np.float32(1 - text_weight))], axis=1)
        vectors[cold, :dims["text"]] = text[cold]  # Also applies at w_text=0.
        vectors = unit_rows(vectors, len(counts))
    return vectors, dict(modality=modality, text_weight=text_weight, cold_rule=COLD_RULE,
                         n_cold_items=int(cold.sum()), cold_item_share=float(cold.mean()),
                         embedding_dims={**dims, "quantized": vectors.shape[1]})


def collision_stats(mapping):
    """Pre-rate counts excess assignments / items; also report all items in shared buckets."""
    buckets = Counter(sid[:3] for sid in mapping.values())
    n = len(mapping)
    if not n:
        raise ValueError("No Semantic IDs")
    return dict(
        pre_disambiguation_collisions=n - len(buckets),
        pre_disambiguation_collision_rate=(n - len(buckets)) / n,
        pre_disambiguation_bucket_item_share=sum(x for x in buckets.values() if x > 1) / n,
        post_disambiguation_collisions=n - len(set(mapping.values())),
        post_disambiguation_collision_rate=(n - len(set(mapping.values()))) / n,
    )


def build_modality_sids(modality, item_indices, train_counts, *, text=None, behavior=None,
                        text_weight=0.5, codebook_size=CODEBOOK_SIZE):
    vectors, summary = modality_vectors(modality, train_counts, text=text, behavior=behavior,
                                        text_weight=text_weight)
    mapping, quantizer = fit_residual_semantic_ids(
        vectors, np.asarray(item_indices), codebook_size=codebook_size, seed=QUANTIZER_SEED,
    )
    return mapping, {**summary, **quantizer, **collision_stats(mapping), "sid_length": 4,
                     "disambiguation": "zero-based ascending item_idx rank within identical c0,c1,c2"}


def verify_adapter_sid_mapping(checkpoint_dir: Path, expected):
    """Require every canonical item key and SID to match, before any model load."""
    path = Path(checkpoint_dir) / MAPPING_FILE

    def unique_pairs(pairs):
        result = dict(pairs)
        if len(pairs) != len(result):
            raise ValueError(f"Duplicate item key in {path}")
        return result

    try:
        saved = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_pairs)
    except FileNotFoundError as exc:
        raise ValueError(f"Required item_idx -> SID mapping missing: {path}") from exc
    canonical = {str(item): format_sid(sid) for item, sid in expected.items()}
    if not canonical or saved != canonical:
        raise ValueError(f"Exact item_idx -> SID mapping mismatch: {path}")


def _json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_modality_sids(directory, mapping, summary):
    """Publish one complete, write-once SID directory (a common builder lock is held by the CLI)."""
    directory = Path(directory)
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as tmp:
        staged = Path(tmp) / "modality"
        save_semantic_ids(mapping, staged / "semantic_ids.parquet", summary)
        (staged / "semantic_ids.json").replace(staged / SUMMARY_FILE)
        _json(staged / MAPPING_FILE, {str(item): format_sid(sid) for item, sid in mapping.items()})
        staged.rename(directory)


def load_modality_sids(directory, *, modality, expected_items):
    """Read and cross-check all three modality artifacts without loading weights."""
    directory = Path(directory)
    # The modality summary takes the place of the legacy fixed-name sidecar.
    frame = pd.read_parquet(directory / "semantic_ids.parquet", columns=["item_idx", "c0", "c1", "c2", "c3"])
    if not frame["item_idx"].is_unique or not all(dtype.kind in "iu" for dtype in frame.dtypes):
        raise ValueError(f"Invalid item keys or codes: {directory}")
    mapping = {item: tuple(codes) for item, *codes in frame.itertuples(index=False, name=None)}
    verify_adapter_sid_mapping(directory, mapping)
    meta = json.loads((directory / SUMMARY_FILE).read_text(encoding="utf-8"))
    collision = collision_stats(mapping)
    sizes = [int(frame[c].max()) + 1 for c in ("c0", "c1", "c2", "c3")]
    ranks = Counter()
    for item, sid in sorted(mapping.items()):
        if sid[3] != ranks[sid[:3]] or max(sid[:3]) >= meta["effective_codebook_size"]:
            raise ValueError(f"Invalid quantizer codes or collision rank: {directory}, item {item}")
        ranks[sid[:3]] += 1
    if (set(mapping) != set(expected_items) or meta.get("modality") != modality
            or meta.get("sid_length") != 4 or meta.get("n_items") != len(mapping)
            or meta.get("n_codebooks") != 3 or meta.get("seed") != QUANTIZER_SEED
            or meta.get("effective_codebook_size") != min(meta["codebook_size"], len(mapping))
            or meta.get("max_c3") != sizes[3] - 1 or meta.get("vocab_sizes") != sizes
            or collision["post_disambiguation_collisions"] != 0
            or any(meta.get(key) != value for key, value in collision.items())):
        raise ValueError(f"Invalid SID modality receipt: {directory}")
    return mapping, meta
