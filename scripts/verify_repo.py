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
    ".pkl", ".zip", ".gz", ".tar", ".out", ".err", ".log", ".key",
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

CORE_MODULES = (
    "slate_basket",
    "slate_basket.verify",
    "slate_basket.data.datasets",
    "slate_basket.data.splits",
    "slate_basket.data.masking",
    "slate_basket.data.statistics",
    "slate_basket.retrieval.pool_builder",
    "slate_basket.retrieval.ceilings",
    "slate_basket.calibration.isotonic",
    "slate_basket.models.l0_frequency.pop",
    "slate_basket.models.l0_frequency.gp_topfreq",
    "slate_basket.models.l0_frequency.tifu_knn",
    "slate_basket.models.l1_independent.bct",
    "slate_basket.models.l1_independent.sasrec",
    "slate_basket.models.l2_diversity.mmr",
    "slate_basket.models.l2_diversity.dpp",
    "slate_basket.models.l3_rerank.coverage_greedy",
    "slate_basket.models.l3_rerank.pairwise_greedy",
    "slate_basket.models.l3_rerank.type_then_item",
    "slate_basket.evaluation.metrics",
    "slate_basket.evaluation.diagnostics",
    "slate_basket.evaluation.inference",
    "slate_basket.analysis.study1_misalignment",
)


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
    for entry in filter(None, entries.split("\0")):
        metadata, rel = entry.split("\t", 1)
        mode = metadata.split()[0]
        p = Path(rel)
        if (rel in {"data/models", ".expctl-receipts"}
                or rel.startswith(".expctl-receipts/")
                or (rel.startswith("data/models/") and (rel != "data/models/.gitkeep" or mode != "100644"))):
            errors.append(f"Forbidden model/runtime path tracked or staged: {rel}")
            continue
        if p.name in ALLOWED_TRACKED_BASENAMES:
            continue
        if p.name in FORBIDDEN_TRACKED_NAMES:
            errors.append(f"Forbidden secret/credential file tracked or staged: {rel}")
            continue
        if rel.startswith(FORBIDDEN_TRACKED_PREFIXES):
            errors.append(f"Forbidden heavy/runtime path tracked or staged: {rel}")
            continue
        if p.suffix.lower() in FORBIDDEN_TRACKED_EXTS:
            errors.append(f"Forbidden binary/artifact extension tracked or staged: {rel}")
    return errors


def check_paths_and_syntax() -> list[str]:
    errors: list[str] = []
    py_files = [
        p for d in ("src", "scripts", "tests")
        if (REPO / d).is_dir()
        for p in (REPO / d).rglob("*.py")
        if "__pycache__" not in p.parts
    ]
    for path in sorted(py_files):
        rel = str(path.relative_to(REPO))
        text = path.read_text(encoding="utf-8")
        try:
            ast.parse(text, filename=rel)
        except SyntaxError as exc:
            errors.append(f"SyntaxError in {rel}:{exc.lineno}: {exc.msg}")
            continue
        if rel.startswith("src/") and "/guisongxia01/" in text:
            errors.append(f"Hardcoded cluster path '/guisongxia01/' in {rel}; pass paths via config/CLI")
    return errors


def check_imports() -> list[str]:
    sys.dont_write_bytecode = True
    src = str(REPO / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    errors: list[str] = []
    for mod in CORE_MODULES:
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
