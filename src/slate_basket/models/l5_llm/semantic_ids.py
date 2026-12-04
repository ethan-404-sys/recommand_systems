"""Shared four-token Semantic IDs fitted to item metadata, not basket interactions."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from operator import index
from pathlib import Path

import numpy as np
import pandas as pd

SID = tuple[int, int, int, int]
_CODE_COLUMNS = ("c0", "c1", "c2", "c3")
_SID_PATTERN = re.compile(r"<s0_([0-9]+)><s1_([0-9]+)><s2_([0-9]+)><s3_([0-9]+)>")
_CANONICAL_TEXT_COLUMNS = ("product_name", "category_name", "department_name", "aisle_name", "description")


def _item_texts(items_df: pd.DataFrame, text_columns: Sequence[str] | None = None) -> list[str]:
    columns = ([col for col in _CANONICAL_TEXT_COLUMNS if col in items_df]
               if text_columns is None else list(text_columns))
    missing = [col for col in columns if col not in items_df]
    if missing:
        raise ValueError(f"Missing requested item text columns: {missing}")
    if not columns:
        raise ValueError("items dataframe has no text columns")
    return [
        " | ".join(str(part).strip() for part in row if pd.notna(part) and str(part).strip())
        for row in items_df[columns].itertuples(index=False, name=None)
    ]


AMAZON_ALLOWED_TEXT_COLS = ("title", "bullet_points", "description")
_AMAZON_FORBIDDEN = re.compile(r"^(?:spec_|also_view|also_buy|also_bought|bought_together)|^(?:details|tech1|tech2)$", re.I)


def strict_amazon_item_texts(items_df: pd.DataFrame) -> list[str]:
    """Fail closed on oracle/graph columns; concatenate only approved Amazon text."""
    forbidden = [col for col in items_df.columns if _AMAZON_FORBIDDEN.search(str(col))]
    if forbidden:
        raise ValueError(f"Forbidden Amazon model columns: {forbidden}")
    columns = [col for col in AMAZON_ALLOWED_TEXT_COLS if col in items_df]
    if items_df.columns.has_duplicates:
        raise ValueError("Duplicate Amazon model columns")
    if not columns:
        raise ValueError("items dataframe has no approved Amazon text columns")

    def clean(value):
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, (tuple, list)):
            return " ".join(part for entry in value if (part := clean(entry)))
        if pd.api.types.is_scalar(value) and pd.isna(value):
            return ""
        raise ValueError("Approved Amazon text columns must contain text, text sequences or null")

    return [" | ".join(part for value in row if (part := clean(value)))
            for row in items_df[columns].itertuples(index=False, name=None)]


def encode_item_texts(
    items_df: pd.DataFrame,
    model_path: str | Path,
    batch_size: int = 256,
    device: str | None = None,
    text_columns: Sequence[str] | None = None,
) -> np.ndarray:
    """Return row-aligned, unit-normalized BGE CLS embeddings from local weights."""
    import torch
    from torch.nn import functional as F
    from transformers import AutoModel, AutoTokenizer

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    texts = _item_texts(items_df, text_columns)
    target = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if target.type == "cuda" and not torch.cuda.is_available():
        target = torch.device("cpu")
    dtype = torch.float32
    if target.type == "cuda":
        with torch.cuda.device(target):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModel.from_pretrained(str(model_path), local_files_only=True, torch_dtype=dtype)
    model.to(target).eval()
    embeddings = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            inputs = tokenizer(
                texts[start:start + batch_size], padding=True, truncation=True,
                max_length=512, return_tensors="pt",
            )
            inputs = {key: val.to(target) for key, val in inputs.items()}
            hidden = model(**inputs).last_hidden_state[:, 0]
            embeddings[start:start + len(hidden)] = F.normalize(hidden.float(), dim=-1).cpu().numpy()
    return embeddings


def _validate_sid(sid: SID) -> SID:
    try:
        c0, c1, c2, c3 = map(index, sid)
    except (TypeError, ValueError) as exc:
        raise ValueError("a Semantic ID must contain exactly four integer codes") from exc
    if min(c0, c1, c2, c3) < 0:
        raise ValueError("Semantic ID codes must be nonnegative")
    return c0, c1, c2, c3


def fit_residual_semantic_ids(
    embeddings: np.ndarray,
    item_indices: np.ndarray | None = None,
    n_codebooks: int = 3,
    codebook_size: int = 64,
    seed: int = 42,
) -> tuple[dict[int, SID], dict]:
    """Quantize three residual levels, then rank collisions by ascending item_idx."""
    from sklearn.cluster import MiniBatchKMeans
    from threadpoolctl import threadpool_limits

    if n_codebooks != 3 or codebook_size < 1:
        raise ValueError("four-token SIDs require three positive-size residual codebooks")
    vectors = np.asarray(embeddings, dtype=np.float32)
    if vectors.ndim != 2 or not all(vectors.shape) or not np.isfinite(vectors).all():
        raise ValueError("embeddings must be a nonempty finite matrix")
    ids = np.arange(len(vectors)) if item_indices is None else np.asarray(item_indices)
    if (
        ids.shape != (len(vectors),) or ids.dtype.kind not in "iu"
        or np.any(ids < 0) or len(np.unique(ids)) != len(ids)
    ):
        raise ValueError("item_indices must contain one unique nonnegative integer per embedding")

    order = np.argsort(ids)
    residual = vectors[order]  # Advanced indexing makes a copy; never mutate embeddings.
    n_clusters = min(codebook_size, len(residual))
    levels = []
    # Limit BLAS/OpenMP threads for reproducibility and avoid oversubscription on Slurm.
    with threadpool_limits(limits=1):
        for _ in range(n_codebooks):
            km = MiniBatchKMeans(
                n_clusters=n_clusters, random_state=seed, n_init=3, batch_size=4096,
            )
            labels = km.fit_predict(residual)
            levels.append(labels)
            residual -= km.cluster_centers_[labels]

    bucket_sizes: dict[tuple[int, int, int], int] = defaultdict(int)
    item_to_sid: dict[int, SID] = {}
    for item, codes in zip(ids[order], zip(*levels)):
        key = tuple(map(int, codes))
        item_to_sid[int(item)] = (*key, bucket_sizes[key])
        bucket_sizes[key] += 1
    return item_to_sid, _metadata(item_to_sid, {
        "n_codebooks": n_codebooks, "codebook_size": codebook_size,
        "effective_codebook_size": n_clusters, "seed": seed,
    })


def format_sid(sid: SID) -> str:
    c0, c1, c2, c3 = _validate_sid(sid)
    return f"<s0_{c0}><s1_{c1}><s2_{c2}><s3_{c3}>"


def parse_sid(text: str) -> SID | None:
    """Parse a single SID; reject partial IDs, wrong levels and trailing text."""
    match = _SID_PATTERN.fullmatch(text.strip())
    if match is None:
        return None
    try:
        return _validate_sid(tuple(map(int, match.groups())))
    except ValueError:
        return None


def _metadata(item_to_sid: Mapping[int, SID], meta: dict | None) -> dict:
    sizes = [0] * 4
    for sid in item_to_sid.values():
        for level, code in enumerate(sid):
            sizes[level] = max(sizes[level], code + 1)
    return {**(meta or {}), "n_items": len(item_to_sid), "max_c3": sizes[3] - 1, "vocab_sizes": sizes}


def _validated_mapping(item_to_sid: Mapping[int, SID]) -> dict[int, SID]:
    mapping = {index(item): _validate_sid(sid) for item, sid in item_to_sid.items()}
    if any(item < 0 for item in mapping) or len(set(mapping.values())) != len(mapping):
        raise ValueError("Semantic IDs must map unique nonnegative item indices to unique SIDs")
    return mapping


def save_semantic_ids(item_to_sid: Mapping[int, SID], out_path: Path, meta: dict | None = None) -> None:
    """Write the sorted catalog as parquet and metadata to its .json sibling."""
    mapping = _validated_mapping(item_to_sid)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        [(item, *mapping[item]) for item in sorted(mapping)],
        columns=("item_idx", *_CODE_COLUMNS), dtype=np.int64,
    )
    frame.to_parquet(out_path, index=False)
    out_path.with_suffix(".json").write_text(
        json.dumps(_metadata(mapping, meta), indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )


def load_semantic_ids(path: Path) -> tuple[dict[int, SID], dict]:
    path = Path(path)
    frame = pd.read_parquet(path, columns=["item_idx", *_CODE_COLUMNS])
    if frame["item_idx"].duplicated().any():
        raise ValueError("duplicate item_idx in Semantic ID parquet")
    mapping = _validated_mapping({
        item: tuple(codes) for item, *codes in frame.itertuples(index=False, name=None)
    })
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    verified = _metadata(mapping, meta)
    if any(meta.get(key) != verified[key] for key in ("n_items", "max_c3", "vocab_sizes")):
        raise ValueError("Semantic ID parquet and sidecar metadata disagree")
    return mapping, verified
