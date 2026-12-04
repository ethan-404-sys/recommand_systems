#!/usr/bin/env python3
"""Fast structural, path, and Git-hygiene verification gate for recommand_systems.

Run before committing code or submitting Slurm jobs:
    .venv/bin/python -B scripts/verify_repo.py
"""
from __future__ import annotations

import argparse
import ast
import importlib
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

FORBIDDEN_TRACKED_EXTS = frozenset({
    ".parquet", ".npz", ".npy", ".pt", ".pth", ".ckpt", ".safetensors",
    ".pkl", ".zip", ".gz", ".tar", ".out", ".err", ".log", ".key", ".pyc",
})
FORBIDDEN_TRACKED_PREFIXES = (
    "data/raw/",
    "data/models/",
    "data/semantic_ids/",
    "outputs/checkpoints/",
    "outputs/slates/",
    "outputs/logs/",
    ".runtime/",
    ".expctl-receipts/",
)
ALLOWED_TRACKED_BASENAMES = frozenset({".gitkeep"})
FORBIDDEN_TRACKED_NAMES = frozenset({".env", "access_token", "kaggle.json", "smtp.env"})

REQUIRED_GITIGNORE_GUARDS = (
    "data/raw/**",
    "data/processed/**",
    "data/pools/**",
    "data/models/*",
    "!data/models/.gitkeep",
    "outputs/checkpoints/**",
    "outputs/slates/**",
    "outputs/logs/**",
    ".runtime/",
    ".expctl-receipts/",
    "access_token",
    "kaggle.json",
)

MAX_INDEX_BLOB_BYTES = 5 * 1024**2
LARGE_BLOB_ALLOWLIST = frozenset()
DYNAMIC_IMPORT_LIMIT = 36
SCRIPT_LINE_BASELINES = {
    "02_build_candidate_pools.py": 391,
    "11_run_l5_sharded_infer.py": 757,
    "12_run_l5_ablations.py": 1035,
    "13_run_sec9_robustness.py": 872,
    "14_audit_controls.py": 799,
    "17_run_ar_mechanisms.py": 829,
    "18_run_sid_modality_and_fig10.py": 1119,
    "19_package_manuscript_assets.py": 712,
    "20_run_tifu_cg_probe.py": 537,
    "21_run_l3xl5_and_cj_cd_probe.py": 817,
    "23_stage_a_fetch_and_audit_datasets.py": 1610,
    "24_stage_b_pool_and_obs_sweep.py": 1066,
    "25_stage_b_rq5_plugins_and_speculative.py": 1206,
}


def package_modules():
    return sorted(p for p in (REPO / "src/slate_basket").rglob("*.py") if p.name != "__init__.py")


def check_single_package() -> list[str]:
    src_dirs = sorted(
        p.name for p in (REPO / "src").iterdir()
        if p.is_dir() and not p.name.startswith("__") and not p.name.endswith(".egg-info")
    )
    if src_dirs != ["slate_basket"]:
        return [f"Expected single package ['slate_basket'] in src/, found: {src_dirs}"]
    return []


def check_required_dirs() -> list[str]:
    errors: list[str] = []
    for rel in (
        "data/raw/instacart",
        "data/raw/complete_journey",
        "data/processed",
        "data/pools",
        "data/models",
        "outputs/logs",
        "docs/CURRENT_STATE.md",
        "AGENTS.md",
    ):
        if not (REPO / rel).exists():
            errors.append(f"Missing required path: {rel}")
    venv_path = REPO / ".venv"
    if venv_path.is_symlink() and not venv_path.exists():
        errors.append(f"Broken .venv symlink -> {venv_path.readlink()}")
    return errors


def check_git_hygiene() -> list[str]:
    errors: list[str] = []
    gitignore = REPO / ".gitignore"
    if not gitignore.is_file():
        return ["Missing .gitignore at repository root"]
    gi_lines = {ln.strip() for ln in gitignore.read_text(encoding="utf-8").splitlines()}
    for guard in REQUIRED_GITIGNORE_GUARDS:
        if guard not in gi_lines:
            errors.append(f".gitignore missing required guard: {guard}")

    # The index includes both staged and already tracked paths. Use its mode to
    # reject symlinks even if the working tree differs from the staged file.
    entries = subprocess.check_output(["git", "-C", str(REPO), "ls-files", "--stage", "-z"], text=True)
    blobs = []
    for entry in filter(None, entries.split("\0")):
        metadata, rel = entry.split("\t", 1)
        mode, oid, _ = metadata.split()
        p = Path(rel)
        if (rel in {"data/models", ".expctl-receipts"}
                or rel.startswith(".expctl-receipts/")
                or (rel.startswith("data/models/") and (rel != "data/models/.gitkeep" or mode != "100644"))):
            errors.append(f"Forbidden model/runtime path tracked or staged: {rel}")
            continue
        if rel.startswith(("outputs/tables/stage_b/cache/", "outputs/reports/")) or p.name.lower().endswith(".lock"):
            errors.append(f"Forbidden cache/report/lock path tracked or staged: {rel}")
            continue
        if p.name in FORBIDDEN_TRACKED_NAMES:
            errors.append(f"Forbidden secret/credential file tracked or staged: {rel}")
            continue
        if rel.startswith(FORBIDDEN_TRACKED_PREFIXES) and p.name not in ALLOWED_TRACKED_BASENAMES:
            errors.append(f"Forbidden heavy/runtime path tracked or staged: {rel}")
            continue
        if p.suffix.lower() in FORBIDDEN_TRACKED_EXTS:
            errors.append(f"Forbidden binary/artifact extension tracked or staged: {rel}")
            continue
        if mode != "160000" and rel not in LARGE_BLOB_ALLOWLIST:
            blobs.append((oid, rel))
    if blobs:
        # Batch equivalent of cat-file -s; inspect staged content, never the working-tree size.
        sizes = subprocess.check_output(
            ["git", "-C", str(REPO), "cat-file", "--batch-check=%(objectsize)"],
            input="".join(oid + "\n" for oid, _ in blobs), text=True,
        ).splitlines()
        for (_, rel), size in zip(blobs, sizes, strict=True):
            if not size.isascii() or not size.isdigit():
                errors.append(f"Cannot inspect staged blob size: {rel}")
            elif int(size) > MAX_INDEX_BLOB_BYTES:
                errors.append(f"Tracked or staged blob exceeds 5 MiB: {rel} ({size} bytes)")
    return errors


def count_dynamic_imports(tree):
    names, runpy_names = {"spec_from_file_location"}, {"runpy"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            runpy_names.update(a.asname or a.name for a in node.names if a.name == "runpy")
        if isinstance(node, ast.ImportFrom) and node.module in {"importlib.util", "runpy"}:
            expected = "run_path" if node.module == "runpy" else "spec_from_file_location"
            names.update(a.asname or a.name for a in node.names if a.name == expected)
    return sum(
        (isinstance(f, ast.Name) and f.id in names)
        or (isinstance(f, ast.Attribute) and (
            f.attr == "spec_from_file_location"
            or (f.attr == "run_path" and isinstance(f.value, ast.Name) and f.value.id in runpy_names)
        ))
        for f in (node.func for node in ast.walk(tree) if isinstance(node, ast.Call))
    )


def check_paths_and_syntax() -> list[str]:
    errors: list[str] = []
    py_files = [
        p for d in ("src", "scripts", "tests")
        if (REPO / d).is_dir()
        for p in (REPO / d).rglob("*.py")
        if "__pycache__" not in p.parts
    ]
    modules = set(package_modules())
    dynamic_imports = 0
    for path in sorted(py_files):
        rel = str(path.relative_to(REPO))
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        if path in modules and sum(bool(line.strip()) and not line.lstrip().startswith("#") for line in lines) <= 3:
            errors.append(f"Empty/stub package module: {rel}")
        if path.parent == REPO / "scripts":
            limit = SCRIPT_LINE_BASELINES.get(path.name, 670) + 30
            if len(lines) > limit:
                errors.append(f"Script size ratchet: {rel} has {len(lines)} lines (limit {limit})")
        if rel.startswith("src/"):
            for prefix in ("/guisongxia01/", "/guisongxia02/"):
                if prefix in text:
                    errors.append(f"Hardcoded cluster path {prefix!r} in {rel}; pass paths via config/CLI")
        try:
            tree = ast.parse(text, filename=rel)
        except SyntaxError as exc:
            errors.append(f"SyntaxError in {rel}:{exc.lineno}: {exc.msg}")
            continue
        if rel.startswith(("scripts/", "tests/")):
            dynamic_imports += count_dynamic_imports(tree)
    if dynamic_imports > DYNAMIC_IMPORT_LIMIT:
        errors.append(f"Dynamic import ratchet: {dynamic_imports} calls (limit {DYNAMIC_IMPORT_LIMIT}) in scripts/tests")
    return errors


def check_imports() -> list[str]:
    sys.dont_write_bytecode = True
    src = str(REPO / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    errors: list[str] = []
    modules = ["slate_basket", *(".".join(p.relative_to(src).with_suffix("").parts) for p in package_modules())]
    for mod in modules:
        try:
            importlib.import_module(mod)
        except Exception as exc:
            errors.append(f"Failed to import {mod}: {type(exc).__name__}: {exc}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-imports", action="store_true", help="Skip runtime Python import check")
    args = parser.parse_args()

    checks = [
        ("single_package", check_single_package),
        ("required_dirs", check_required_dirs),
        ("git_hygiene", check_git_hygiene),
        ("paths_and_syntax", check_paths_and_syntax),
    ]
    if not args.skip_imports:
        checks.append(("core_imports", check_imports))

    all_errors: list[str] = []
    for label, fn in checks:
        errs = fn()
        status = "PASS" if not errs else f"FAIL ({len(errs)})"
        print(f"[{status}] {label}")
        for err in errs:
            print(f"  - {err}")
        all_errors.extend(errs)

    if all_errors:
        raise SystemExit(1)
    print("REPO_VERIFY_PASSED")


if __name__ == "__main__":
    main()
