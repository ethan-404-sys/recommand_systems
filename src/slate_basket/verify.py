"""Executable scientific invariants, Run Contract checks, and 1-page evidence summary.

Design principle (Inverse Trust Pyramid):
  Encode real, conclusion-affecting failure modes as deterministic checks rather than prose rules:
  1. Split & Mask Zero-Leakage (`verify_processed_data`): disjoint val_role user splits, temporal order,
     and O cap T = empty.
  2. Study 1 Run Contract (`verify_study1_run`): Appendix C.1 diagnostics passed, finite metrics,
     order-count alignment with processed summary, calibration sanity, and empirical red-flag warnings
     (e.g., BCT collapsing below Pop, calibrated Brier worsening vs. raw Brier).
  3. One-page human-readable evidence digest printed to stdout and persisted to `run_verification_*.json`.

CLI usage:
    .venv/bin/python -m slate_basket.verify data --dataset complete_journey
    .venv/bin/python -m slate_basket.verify run --dataset complete_journey --pool-tag main_N200 --seed 13
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from pyarrow import ArrowException
from pyarrow import compute as pc
import pyarrow.parquet as pq

from slate_basket.data.datasets import SUPPORTED_DATASETS
from slate_basket.io import atomic_write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DIGEST_METHODS = (
    ("bct", "BCT", "BCT"), ("coverage_greedy", "Coverage-Greedy", "CG"),
    ("ar_gen", "AR-Gen", "AR-Gen"), ("ar_static", "AR-Static", "AR-Static"),
    ("tiger_set", "TIGER-Set", "TIGER-Set"), ("dmsg_h", "DMSG-H", "DMSG-H"),
    ("ddbc_h", "DDBC-H", "DDBC-H"),
)
PHASE3_L4_ADDITIONS = frozenset({"TIGER-Set", "DMSG-H", "DDBC-H"})


def resolve_slates_path(
    slate_dir: Path, pool_tag: str, seed: int, slates_tag: str | None = None, *,
    require_unambiguous: bool = False,
) -> tuple[str, Path]:
    """Resolve a stored-slate run; verification requires an unambiguous input."""
    suffix = f"_{pool_tag}_seed{seed}.parquet"
    prefix = f"slates_{pool_tag}_seed{seed}_"
    if require_unambiguous:
        if slates_tag is not None:
            canonical = slate_dir / f"slates_{slates_tag}{suffix}"
            alternate = slate_dir / f"{prefix}{slates_tag}.parquet"
            if not canonical.is_file() and alternate.is_file():
                return slates_tag, alternate
        elif slate_dir.is_dir():
            matches = []
            for path in sorted(slate_dir.iterdir()):
                name = path.name
                if not path.is_file():
                    continue
                if name.startswith(prefix) and name.endswith(".parquet") and len(name) > len(prefix) + 8:
                    matches.append((name[len(prefix):-8], path))
                elif name.startswith("slates_") and name.endswith(suffix) and len(name) > 7 + len(suffix):
                    matches.append((name[7:-len(suffix)], path))
            if len(matches) > 1:
                raise ValueError("Ambiguous stored slates; specify --slates-tag: "
                                 + ", ".join(path.name for _, path in matches))
            if matches:
                return matches[0]
    if slates_tag is None:
        slates_tag = next((tag for tag in ("phase3_l4", "phase2")
                           if (slate_dir / f"slates_{tag}{suffix}").is_file()), "phase1")
    return slates_tag, slate_dir / f"slates_{slates_tag}{suffix}"


def check_finite_tree(obj: Any, prefix: str = "") -> list[str]:
    """Recursively find NaN/Inf values in nested dicts/lists (ignoring None/bool/str)."""
    bad: list[str] = []
    if obj is None or isinstance(obj, (bool, str)):
        return bad
    if isinstance(obj, (int, float, np.floating, np.integer)):
        if not math.isfinite(float(obj)):
            bad.append(f"{prefix or 'root'}={obj}")
        return bad
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            bad.extend(check_finite_tree(v, key))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            bad.extend(check_finite_tree(v, f"{prefix}[{i}]"))
    return bad


def verify_processed_data(
    dataset: str,
    *,
    project_root: Path = PROJECT_ROOT,
    sample_masks: int = 5000,
) -> dict[str, Any]:
    """Verify leakage-free temporal splits, disjoint val roles, and O cap T = empty on processed tables."""
    proc_dir = project_root / "data" / "processed" / dataset
    required = ["items.parquet", "orders.parquet", "users.parquet", "masks.parquet", "summary.json", "train_stats.npz", "train_cooc.npz"]
    missing = [f for f in required if not (proc_dir / f).is_file()]
    if missing:
        raise FileNotFoundError(f"[{dataset}] Missing processed artifacts in {proc_dir}: {missing}")

    users = pd.read_parquet(proc_dir / "users.parquet")
    orders = pd.read_parquet(proc_dir / "orders.parquet", columns=["user_id", "order_seq", "split"])
    masks = pd.read_parquet(proc_dir / "masks.parquet", columns=["split", "user_id", "mask_id", "observed_items", "target_items"])
    summary = json.loads((proc_dir / "summary.json").read_text(encoding="utf-8"))

    errors: list[str] = []

    # 1. Disjoint validation roles & unique user IDs
    if not users["user_id"].is_unique:
        errors.append("users.parquet has duplicate user_id entries")
    roles = set(users["val_role"].unique().tolist())
    expected_roles = {"tuning", "calibration", "selection"}
    if roles != expected_roles:
        errors.append(f"Unexpected val_role set: {sorted(roles)} != {sorted(expected_roles)}")

    # 2. Exactly 1 val order and 1 test order per eligible user, strictly after train orders
    val_cnt = orders[orders["split"] == "val"].groupby("user_id").size()
    test_cnt = orders[orders["split"] == "test"].groupby("user_id").size()
    if len(val_cnt) != len(users) or not (val_cnt == 1).all():
        errors.append("Not every eligible user has exactly 1 validation order")
    if len(test_cnt) != len(users) or not (test_cnt == 1).all():
        errors.append("Not every eligible user has exactly 1 test order")

    max_train = orders[orders["split"] == "train"].groupby("user_id")["order_seq"].max()
    val_seq = orders[orders["split"] == "val"].set_index("user_id")["order_seq"]
    test_seq = orders[orders["split"] == "test"].set_index("user_id")["order_seq"]
    common = users["user_id"].tolist()
    if not (max_train.reindex(common) < val_seq.reindex(common)).all():
        errors.append("Temporal leakage: found train order_seq >= val order_seq")
    if not (val_seq.reindex(common) < test_seq.reindex(common)).all():
        errors.append("Temporal leakage: found val order_seq >= test order_seq")

    # 3. Sampled/full O cap T = empty check on masks
    if len(masks) > sample_masks:
        sub_m = masks.sample(n=sample_masks, random_state=42)
    else:
        sub_m = masks
    overlaps = 0
    empty_sides = 0
    for r in sub_m.itertuples(index=False):
        obs = set(int(x) for x in r.observed_items)
        tgt = set(int(x) for x in r.target_items)
        if not obs or not tgt:
            empty_sides += 1
        if not obs.isdisjoint(tgt):
            overlaps += 1
    if overlaps > 0:
        errors.append(f"Mask leakage: {overlaps} checked masks have overlapping O and T")
    if empty_sides > 0:
        errors.append(f"Invalid masks: {empty_sides} checked masks have empty O or T")

    if int(summary.get("n_eligible_users", -1)) != len(users):
        errors.append(f"summary.json n_eligible_users={summary.get('n_eligible_users')} != users.parquet ({len(users)})")

    if errors:
        raise ValueError(f"[{dataset}] Processed data verification failed: " + "; ".join(errors))

    return {
        "ok": True,
        "dataset": dataset,
        "n_eligible_users": int(len(users)),
        "val_role_counts": users["val_role"].value_counts().to_dict(),
        "masks_checked": int(len(sub_m)),
    }


def verify_study1_run(
    dataset: str,
    *,
    pool_tag: str = "main_N200",
    seed: int = 13,
    slates_tag: str | None = None,
    project_root: Path = PROJECT_ROOT,
    strict_sanity: bool = False,
) -> dict[str, Any]:
    """Verify Study 1 (RQ1) outputs against hard contract checks + empirical sanity flags.

    Hard failures (raise ValueError):
      - Missing, unreadable, empty or ambiguous stored slates
      - Stored-slate method sets disagree with Appendix C.1, including on the test split when present
      - Missing diagnostics, calibration report, summary JSON, or main Table 5 CSVs
      - Any method failing Appendix C.1 diagnostics (Recall-HR identity, pool/O leakage, duplicates, prefix)
      - Non-finite metrics in required Table 5 columns or summary JSON
      - Test order count mismatch against `data/processed/<dataset>/summary.json`

    Empirical sanity warnings (recorded in `warnings`; fail if `strict_sanity=True`):
      - BCT Recall@10 <= Pop Recall@10 on `half_basket_main` (catches severe underfitting/collapse)
      - Calibrated Brier score > raw Brier score
      - Missing Figure 4 / Figure 5 PNGs
    """
    proc_summary_path = project_root / "data" / "processed" / dataset / "summary.json"
    diag_path = project_root / "outputs" / "metrics" / f"diagnostics_{dataset}_{pool_tag}_seed{seed}.json"
    slate_dir = project_root / "outputs" / "slates" / dataset
    resolved_tag, slate_path = resolve_slates_path(slate_dir, pool_tag, seed, slates_tag, require_unambiguous=True)
    cal_path = slate_dir / f"calibration_report_{pool_tag}_seed{seed}.json"
    table_dir = project_root / "outputs" / "tables" / dataset
    fig_dir = project_root / "outputs" / "figures" / dataset
    if seed != 13:
        table_dir /= f"seed{seed}"
        fig_dir /= f"seed{seed}"
    study_summary_path = table_dir / f"study1_summary_{dataset}.json"

    errors: list[str] = []
    warnings: list[str] = []
    slate_methods: set[str] = set()
    test_methods: set[str] | None = None

    if not slate_path.is_file():
        requested = "" if slates_tag is None else f" for requested tag {slates_tag}"
        errors.append(f"Missing stored slates{requested}: {slate_path}")
    else:
        try:
            with pq.ParquetFile(slate_path) as slate:
                names = slate.schema_arrow.names
                if "method" not in names:
                    raise ValueError("missing method column")
                columns = ["method"]
                if "split" in names:
                    columns.append("split")
                    test_methods = set()
                for batch in slate.iter_batches(columns=columns):
                    methods = batch.column(0)
                    slate_methods.update(pc.unique(methods).to_pylist())
                    if test_methods is not None:
                        test = pc.filter(methods, pc.equal(batch.column(1), "test"))
                        test_methods.update(pc.unique(test).to_pylist())
            if not slate_methods:
                errors.append(f"Empty stored slates: {slate_path}")
        except (OSError, ValueError, ArrowException) as exc:
            errors.append(f"Unreadable stored slates: {slate_path}: {exc}")
    for label, path in (
        ("processed summary", proc_summary_path),
        ("Appendix C.1 diagnostics", diag_path),
        ("calibration report", cal_path),
        ("Study 1 summary JSON", study_summary_path),
    ):
        if not path.is_file():
            errors.append(f"Missing {label}: {path}")
    if errors:
        raise ValueError(f"[{dataset}] Run contract check failed: " + "; ".join(errors))

    proc_summary = json.loads(proc_summary_path.read_text(encoding="utf-8"))
    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    study_summary = json.loads(study_summary_path.read_text(encoding="utf-8"))

    # 1. Appendix C.1 diagnostics gate
    if slate_methods != set(diag):
        errors.append(f"Stored slates and Appendix C.1 diagnostics report different method sets: {slate_path}")
    if test_methods is not None:
        if not test_methods:
            errors.append(f"Stored slates have no test split: {slate_path}")
        elif test_methods != set(diag):
            errors.append(f"Stored slate test split does not cover all diagnostic methods: {slate_path}")
    failed_methods = [m for m, rep in diag.items() if not rep.get("passed", False)]
    if not diag:
        errors.append("Diagnostics report is empty")
    elif failed_methods:
        errors.append(f"Appendix C.1 diagnostics failed for methods: {failed_methods}")
    summary_methods = study_summary.get("methods")
    if summary_methods is not None and set(summary_methods) != set(diag):
        errors.append("Study 1 and Appendix C.1 diagnostics report different method sets")
    if resolved_tag == "phase3_l4" and (
        len(diag) != 15 or not PHASE3_L4_ADDITIONS.issubset(diag) or summary_methods is None
    ):
        errors.append("Phase 3 L4 requires all 15 methods in Appendix C.1 and Study 1, including the three new L4 methods")

    # 2. Calibration finiteness & improvement sanity
    raw_brier = float(cal.get("raw_brier", float("nan")))
    cal_brier = float(cal.get("calibrated_brier", float("nan")))
    if not (math.isfinite(raw_brier) and math.isfinite(cal_brier)):
        errors.append(f"Non-finite Brier scores in calibration report: raw={raw_brier}, cal={cal_brier}")
    elif cal_brier > raw_brier + 1e-6:
        warnings.append(f"Calibration worsened Brier score: raw={raw_brier:.5f} -> cal={cal_brier:.5f}")

    # 3. Required Table 5 CSVs, finiteness, and order-count alignment
    expected_users = int(proc_summary["n_eligible_users"])
    regimes_digest: dict[str, Any] = {}
    for mask_id in ("half_basket_main", "leave_multi_m3", "leave_one"):
        t5_path = table_dir / f"table5_{dataset}_{mask_id}.csv"
        if not t5_path.is_file():
            errors.append(f"Missing Table 5 CSV: {t5_path}")
            continue
        tbl = pd.read_csv(t5_path)
        methods_tbl = tbl[tbl["level"] != "Ceiling"].copy()
        if methods_tbl.empty:
            errors.append(f"Empty method rows in {t5_path}")
            continue
        if methods_tbl["method"].duplicated().any():
            errors.append(f"Duplicate method rows in {t5_path.name}")
            continue

        req_cols = ["hits", "recall", "covered_categories", "catcov"]
        bad_required = []
        for col in req_cols:
            if col not in methods_tbl.columns or not np.isfinite(methods_tbl[col].to_numpy(dtype=np.float64)).all():
                bad_required.append(f"Non-finite or missing column '{col}' in {t5_path.name}")
        if bad_required:
            errors.extend(bad_required)
            continue
        if summary_methods is not None and set(methods_tbl["method"]) != set(summary_methods):
            errors.append(f"{t5_path.name} and Study 1 summary report different method sets")

        reg_info = study_summary.get("regimes", {}).get(mask_id, {})
        n_test = int(reg_info.get("n_test_orders", -1))
        if n_test != expected_users:
            errors.append(f"[{mask_id}] n_test_orders={n_test} != n_eligible_users={expected_users}")

        # Build compact digest
        top_rec = methods_tbl.sort_values("recall", ascending=False).iloc[0]
        top_cov = methods_tbl.sort_values("catcov", ascending=False).iloc[0]
        sp_all = reg_info.get("spearman_all", {})
        bad_sp = check_finite_tree(sp_all, f"{mask_id}.spearman_all")
        if bad_sp:
            errors.append(f"Non-finite Spearman stats: {bad_sp}")

        bct_row = methods_tbl[methods_tbl["method"] == "BCT"]
        pop_row = methods_tbl[methods_tbl["method"] == "Pop"]
        if mask_id == "half_basket_main" and not bct_row.empty and not pop_row.empty:
            bct_rec = float(bct_row["recall"].iloc[0])
            pop_rec = float(pop_row["recall"].iloc[0])
            if bct_rec <= pop_rec:
                warnings.append(
                    f"[half_basket_main] BCT Recall@10 ({bct_rec:.4f}) <= Pop ({pop_rec:.4f}): check BCT convergence!"
                )

        keyed = methods_tbl.set_index("method")
        method_metrics = {
            key: {metric: round(float(keyed.at[method, metric]), 4) for metric in ("recall", "catcov")}
            if method in keyed.index else None
            for key, method, _ in _DIGEST_METHODS
        }
        regimes_digest[mask_id] = {
            "n_test_orders": n_test,
            "n_methods": int(len(methods_tbl)),
            "spearman_rho": round(float(sp_all.get("spearman_rho", float("nan"))), 4),
            "spearman_ci95": [
                round(float(sp_all.get("ci_low", float("nan"))), 4),
                round(float(sp_all.get("ci_high", float("nan"))), 4),
            ],
            "best_recall": {"method": str(top_rec["method"]), "value": round(float(top_rec["recall"]), 4)},
            "best_catcov": {"method": str(top_cov["method"]), "value": round(float(top_cov["catcov"]), 4)},
            **method_metrics,
            "val_selection": reg_info.get("model_selection_table7", {}),
        }

    # 4. Optional evidence may be absent, but a present artifact must be finite.
    optional_artifacts: dict[str, str] = {}
    optional_checks = [
        ("Study 2", f"study2_summary_{dataset}.json"),
        ("Study 3 Panel B summary", f"study3_panel_b_{dataset}.json"),
        ("Study 3 Panel B (Table 9)", f"table9_panel_b_{dataset}.csv"),
    ]
    if dataset == "complete_journey":
        optional_checks.append(("Section 8", "economic_value_summary_complete_journey.json"))
    for label, filename in optional_checks:
        path = table_dir / filename
        if not path.is_file():
            continue
        try:
            if path.suffix == ".csv":
                frame = pd.read_csv(path)
                numbers = frame.select_dtypes(include="number")
                if frame.empty or numbers.empty or frame.isna().any().any():
                    raise ValueError("empty table, missing values, or no numeric columns")
                # Also catch non-finite literals in mixed-type columns.
                bad = check_finite_tree(numbers.to_dict(orient="list"))
                for col in frame.select_dtypes(exclude="number"):
                    literals = frame[col].astype(str).str.strip().str.lower()
                    if literals.isin({"inf", "+inf", "-inf", "infinity", "+infinity", "-infinity", "nan"}).any():
                        bad.append(str(col))
            else:
                summary = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(summary, dict) or not summary:
                    raise ValueError("expected a nonempty summary object")
                bad = check_finite_tree(summary)
            if bad:
                raise ValueError(f"non-finite values: {bad}")
        except ValueError as exc:
            errors.append(f"Invalid {label} artifact {path.name}: {exc}")
            optional_artifacts[label] = "FAIL"
        else:
            optional_artifacts[label] = "PASS"

    # 5. Expected figures present & non-empty
    for mask_id in ("half_basket_main", "leave_multi_m3"):
        for fig_name in (f"fig4_rank_bump_{dataset}_{mask_id}.png", f"fig5_equal_hits_{dataset}_{mask_id}.png"):
            fpath = fig_dir / fig_name
            if not fpath.is_file() or fpath.stat().st_size == 0:
                warnings.append(f"Missing or empty figure: {fpath}")

    if strict_sanity and warnings:
        errors.extend(warnings)

    report = {
        "ok": len(errors) == 0,
        "dataset": dataset,
        "pool_tag": pool_tag,
        "seed": seed,
        "slates_tag": resolved_tag,
        "verified_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "diagnostics_methods_passed": len(diag) - len(failed_methods),
        "diagnostics_methods_total": len(diag),
        "calibration_brier": {"raw": round(raw_brier, 5), "calibrated": round(cal_brier, 5)},
        "regimes": regimes_digest,
        "optional_artifacts": optional_artifacts,
        "warnings": warnings,
        "errors": errors,
    }

    out_path = project_root / "outputs" / "metrics" / f"run_verification_{dataset}_{pool_tag}_seed{seed}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_path, report)

    if errors:
        raise ValueError(f"[{dataset}] Run verification FAILED: " + "; ".join(errors))
    return report


def format_evidence_digest(report: Mapping[str, Any]) -> str:
    """Format a compact 1-screen verification & evidence summary for human review."""
    lines = [
        f"=== RQ1 Verification & Evidence Digest: {report['dataset']} "
        f"[{report.get('slates_tag', 'phase1')} | {report['pool_tag']} | seed={report['seed']}] ===",
        f"Status: {'PASS' if report['ok'] else 'FAIL'} | "
        f"App C.1: {report['diagnostics_methods_passed']}/{report['diagnostics_methods_total']} methods passed | "
        f"Brier: {report['calibration_brier']['raw']:.5f} -> {report['calibration_brier']['calibrated']:.5f}",
    ]
    for mask_id, info in report.get("regimes", {}).items():
        sel = info.get("val_selection") or {}
        methods = "".join(
            f" | {label}={info[key]['recall']:.4f}/{info[key]['catcov']:.4f}"
            for key, _, label in _DIGEST_METHODS
            if info.get(key)
        )
        lines.append(
            f"  [{mask_id}] n={info['n_test_orders']:,} | rho={info['spearman_rho']:.3f} {info['spearman_ci95']} | "
            f"TopRec={info['best_recall']['method']}({info['best_recall']['value']:.4f}) | "
            f"TopCov={info['best_catcov']['method']}({info['best_catcov']['value']:.4f}){methods}"
        )
        if sel:
            dcov = sel.get("test_delta_catcov", {})
            lines.append(
                f"    Table7 selection: Rec->{sel.get('chosen_by_val_recall')} vs Cov->{sel.get('chosen_by_val_catcov')} | "
                f"test dCatCov={dcov.get('mean', 0.0):+.4f} [{dcov.get('ci_low', 0.0):+.4f}, {dcov.get('ci_high', 0.0):+.4f}]"
            )
    for label, status in report.get("optional_artifacts", {}).items():
        lines.append(f"  {label}: {status}")
    if report.get("warnings"):
        lines.append("Warnings:")
        for w in report["warnings"]:
            lines.append(f"  ! {w}")
    else:
        lines.append("Warnings: none")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify recommand_systems processed data or Study 1 run outputs.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_data = sub.add_parser("data", help="Verify zero-leakage splits & masks on processed dataset.")
    p_data.add_argument("--dataset", required=True, choices=SUPPORTED_DATASETS)

    p_run = sub.add_parser("run", help="Verify Study 1 (RQ1) outputs & print evidence digest.")
    p_run.add_argument("--dataset", required=True, choices=SUPPORTED_DATASETS)
    p_run.add_argument("--pool-tag", default="main_N200")
    p_run.add_argument("--seed", type=int, default=13)
    p_run.add_argument("--slates-tag", help="Required when multiple stored slate files match this pool and seed.")
    p_run.add_argument("--strict-sanity", action="store_true", help="Treat empirical sanity warnings as hard errors")

    args = parser.parse_args()
    if args.cmd == "data":
        rep = verify_processed_data(args.dataset)
        print(json.dumps(rep, indent=2))
    else:
        rep = verify_study1_run(
            args.dataset,
            pool_tag=args.pool_tag,
            seed=args.seed,
            slates_tag=args.slates_tag,
            strict_sanity=args.strict_sanity,
        )
        print(format_evidence_digest(rep))


if __name__ == "__main__":
    main()
