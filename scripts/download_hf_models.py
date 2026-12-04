"""Download required public HF models to /guisongxia02/pangchao/wangyihan/models and validate integrity."""

from __future__ import annotations

import argparse
import json
import os
import struct
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "180")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

from huggingface_hub import HfApi, snapshot_download

DEFAULT_MODELS = [
    ("BAAI/bge-base-en-v1.5", "bge-base-en-v1.5"),
    ("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B-Instruct"),
    ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B-Instruct"),
]


def validate_safetensors_file(path: Path) -> set[str]:
    """Validate safetensors header offsets and tensor byte sizes without loading tensors into RAM."""
    dtype_sizes = {
        "BF16": 2, "F16": 2, "F32": 4, "F64": 8,
        "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
    }
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Invalid safetensors prefix: {path}")
        header_len = struct.unpack("<Q", prefix)[0]
        if not 0 < header_len < 64 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header length ({header_len}): {path}")
        header = json.loads(f.read(header_len))
    payload_bytes = path.stat().st_size - 8 - header_len
    spans: list[tuple[int, int]] = []
    keys: set[str] = set()
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        if not 0 <= start <= end <= payload_bytes:
            raise ValueError(f"Out-of-bounds tensor offsets for {name} in {path}")
        numel = 1
        for dim in info["shape"]:
            if not isinstance(dim, int) or dim < 0:
                raise ValueError(f"Invalid tensor shape for {name} in {path}")
            numel *= dim
        dtype = info["dtype"]
        if dtype not in dtype_sizes or numel * dtype_sizes[dtype] != end - start:
            raise ValueError(f"Byte-count mismatch for {name} ({dtype}) in {path}")
        spans.append((start, end))
        keys.add(name)
    cursor = 0
    for start, end in sorted(spans):
        if start != cursor:
            raise ValueError(f"Gap or overlap in safetensors payload: {path}")
        cursor = end
    if not keys or cursor != payload_bytes:
        raise ValueError(f"Incomplete safetensors payload: {path}")
    return keys


def download_and_validate(repo: str, local_name: str, models_root: Path, endpoint: str, max_workers: int) -> dict:
    dest = models_root / local_name
    dest.mkdir(parents=True, exist_ok=True)
    print(f"[{local_name}] Querying inventory from {endpoint} ({repo})...", flush=True)
    api = HfApi(endpoint=endpoint, token=False)
    info = api.model_info(repo, files_metadata=True, timeout=60)
    # Download only essential inference/safetensors files (skip redundant legacy pytorch_model.bin / onnx / flax)
    skip_prefixes = ("onnx/", "openvino/", "flax_model", "tf_model", "rust_model")
    has_safetensors = any(s.rfilename.endswith(".safetensors") for s in info.siblings)
    files: dict[str, int] = {}
    ignore_patterns = ["onnx/*", "openvino/*", "flax_model*", "tf_model*", "rust_model*", "*.msgpack", "*.h5"]
    if has_safetensors:
        ignore_patterns.append("pytorch_model*.bin*")
    for s in info.siblings:
        r = s.rfilename
        if r.startswith(skip_prefixes) or r.endswith((".msgpack", ".h5")):
            continue
        if has_safetensors and r.startswith("pytorch_model") and ".bin" in r:
            continue
        if s.size is None:
            raise ValueError(f"Missing remote file size for {r} in {repo}")
        files[r] = int(s.size)

    for attempt in range(1, 5):
        try:
            snapshot_download(
                repo_id=repo,
                endpoint=endpoint,
                local_dir=str(dest),
                token=False,
                max_workers=max_workers,
                ignore_patterns=ignore_patterns,
            )
            break
        except Exception as exc:
            print(f"[{local_name}] Attempt {attempt}/4 failed: {type(exc).__name__}: {exc}", flush=True)
            if attempt == 4:
                raise
            time.sleep(5 * attempt)

    tensors: dict[str, set[str]] = {}
    for rel, expected_size in files.items():
        fpath = dest / rel
        if not fpath.is_file():
            raise ValueError(f"[{local_name}] Missing downloaded file: {rel}")
        actual_size = fpath.stat().st_size
        if actual_size != expected_size:
            raise ValueError(f"[{local_name}] Size mismatch for {rel}: {actual_size} != {expected_size}")
        if rel.endswith(".json"):
            json.loads(fpath.read_text(encoding="utf-8"))
        if rel.endswith(".safetensors"):
            tensors[rel] = validate_safetensors_file(fpath)

    if not tensors:
        raise ValueError(f"[{local_name}] No safetensors weights validated")

    idx_file = dest / "model.safetensors.index.json"
    if idx_file.is_file():
        wmap = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
        for key, shard in wmap.items():
            if key not in tensors.get(shard, set()):
                raise ValueError(f"[{local_name}] Missing weight {key} in shard {shard}")

    cfg = json.loads((dest / "config.json").read_text(encoding="utf-8"))
    manifest = {
        "repository": repo,
        "download_endpoint": endpoint,
        "destination": str(dest),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_bytes": sum(files.values()),
        "n_files": len(files),
        "model_type": cfg.get("model_type"),
        "validation": "file sizes, JSON syntax, safetensors headers, and shard weight_map",
    }
    (dest / "DOWNLOAD_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{local_name}] COMPLETE & VALIDATED: {manifest['n_files']} files, "
        f"{manifest['total_bytes'] / (1024**3):.2f} GiB -> {dest}",
        flush=True,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public HF models for slate_basket L4/L5.")
    parser.add_argument("--models-root", type=Path, default=Path("/guisongxia02/pangchao/wangyihan/models"))
    parser.add_argument("--link-dir", type=Path, default=Path(__file__).resolve().parent.parent / "data" / "models")
    parser.add_argument("--endpoint", default="https://hf-mirror.com")
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--only", choices=[name for _, name in DEFAULT_MODELS])
    args = parser.parse_args()

    started = time.monotonic()
    args.models_root.mkdir(parents=True, exist_ok=True)
    args.link_dir.mkdir(parents=True, exist_ok=True)

    manifests = []
    for repo, local_name in DEFAULT_MODELS:
        if args.only and local_name != args.only:
            continue
        m = download_and_validate(repo, local_name, args.models_root, args.endpoint, args.max_workers)
        manifests.append(m)
        link_path = args.link_dir / local_name
        target = args.models_root / local_name
        if link_path.is_symlink() or link_path.exists():
            if link_path.is_symlink() and link_path.resolve() == target.resolve():
                pass
            else:
                if link_path.is_symlink():
                    link_path.unlink()
                else:
                    raise ValueError(f"Non-symlink path exists at {link_path}")
        if not link_path.exists():
            link_path.symlink_to(target)
            print(f"[{local_name}] Symlinked {link_path} -> {target}", flush=True)

    elapsed = round(time.monotonic() - started, 1)
    print(f"All requested models downloaded and validated in {elapsed}s.", flush=True)


if __name__ == "__main__":
    main()
