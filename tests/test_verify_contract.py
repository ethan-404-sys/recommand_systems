"""Unit tests for executable verification gates (slate_basket.verify)."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import pytest

from slate_basket.analysis.study1_misalignment import METHOD_ORDER
from slate_basket.verify import check_finite_tree, format_evidence_digest, resolve_slates_path, verify_study1_run


def test_check_finite_tree_detects_nan_and_inf() -> None:
    assert check_finite_tree({"a": 1.0, "b": [0.5, None, "ok", True]}) == []
    bad = check_finite_tree({"a": float("nan"), "nested": {"x": float("inf")}})
    assert len(bad) == 2


def test_verify_study1_run_flags_bct_collapse_and_passes_valid_run(tmp_path: Path) -> None:
    ds = "complete_journey"
    (tmp_path / "data" / "processed" / ds).mkdir(parents=True)
    (tmp_path / "outputs" / "metrics").mkdir(parents=True)
    (tmp_path / "outputs" / "slates" / ds).mkdir(parents=True)
    (tmp_path / "outputs" / "tables" / ds).mkdir(parents=True)
    (tmp_path / "outputs" / "figures" / ds).mkdir(parents=True)

    (tmp_path / "data" / "processed" / ds / "summary.json").write_text(
        json.dumps({"n_eligible_users": 100}), encoding="utf-8"
    )
    (tmp_path / "outputs" / "metrics" / f"diagnostics_{ds}_main_N200_seed13.json").write_text(
        json.dumps({"Pop": {"passed": True}, "BCT": {"passed": True}}), encoding="utf-8"
    )
    (tmp_path / "outputs" / "slates" / ds / "calibration_report_main_N200_seed13.json").write_text(
        json.dumps({"raw_brier": 0.02, "calibrated_brier": 0.015}), encoding="utf-8"
    )

    regimes = {}
    for mid in ("half_basket_main", "leave_multi_m3", "leave_one"):
        # Intentionally simulate BCT collapsing below Pop on half_basket_main
        bct_rec = 0.03 if mid == "half_basket_main" else 0.12
        pd.DataFrame(
            [
                {"level": "L0", "method": "Pop", "hits": 0.5, "recall": 0.05, "covered_categories": 0.4, "catcov": 0.06},
                {"level": "L1", "method": "BCT", "hits": 0.3, "recall": bct_rec, "covered_categories": 0.3, "catcov": 0.04},
                {"level": "L3", "method": "Coverage-Greedy", "hits": 0.8, "recall": 0.10, "covered_categories": 0.9, "catcov": 0.14},
            ]
        ).to_csv(tmp_path / "outputs" / "tables" / ds / f"table5_{ds}_{mid}.csv", index=False)
        regimes[mid] = {
            "n_test_orders": 100,
            "spearman_all": {"spearman_rho": 0.5, "ci_low": 0.2, "ci_high": 0.8},
        }
    (tmp_path / "outputs" / "tables" / ds / f"study1_summary_{ds}.json").write_text(
        json.dumps({"regimes": regimes}), encoding="utf-8"
    )
    for mid in ("half_basket_main", "leave_multi_m3"):
        (tmp_path / "outputs" / "figures" / ds / f"fig4_rank_bump_{ds}_{mid}.png").write_bytes(b"PNG")
        (tmp_path / "outputs" / "figures" / ds / f"fig5_equal_hits_{ds}_{mid}.png").write_bytes(b"PNG")

    rep = verify_study1_run(ds, project_root=tmp_path)
    assert rep["ok"] is True
    assert any("BCT Recall@10" in w for w in rep["warnings"])
    digest = format_evidence_digest(rep)
    assert "complete_journey" in digest and "BCT Recall@10" in digest

    with pytest.raises(ValueError, match="BCT Recall@10"):
        verify_study1_run(ds, project_root=tmp_path, strict_sanity=True)

    # A failed Phase 2 launch must not validate the old Phase 1 summaries.
    with pytest.raises(ValueError, match="Missing stored slates for requested tag phase2"):
        verify_study1_run(ds, project_root=tmp_path, slates_tag="phase2")


def test_resolve_slates_path_prefers_phase3_l4_and_honors_explicit_tag(tmp_path: Path) -> None:
    pool, seed = "main_N200", 13
    for tag in ("phase1", "phase2", "phase3_l4"):
        path = tmp_path / f"slates_{tag}_{pool}_seed{seed}.parquet"
        path.touch()
        assert resolve_slates_path(tmp_path, pool, seed) == (tag, path)
    assert resolve_slates_path(tmp_path, pool, seed, "phase2") == (
        "phase2", tmp_path / "slates_phase2_main_N200_seed13.parquet",
    )
    assert resolve_slates_path(tmp_path, pool, 29)[0] == "phase1"


@pytest.mark.parametrize("phase", ["phase2", "phase3_l4"])
def test_digest_and_optional_checks_use_seed_scoped_artifacts(tmp_path: Path, phase: str) -> None:
    ds, tag, seed = "complete_journey", "main_N200", 29
    proc = tmp_path / "data" / "processed" / ds
    slates = tmp_path / "outputs" / "slates" / ds
    tables = tmp_path / "outputs" / "tables" / ds / f"seed{seed}"
    figures = tmp_path / "outputs" / "figures" / ds / f"seed{seed}"
    metrics = tmp_path / "outputs" / "metrics"
    for directory in (proc, slates, tables, figures, metrics):
        directory.mkdir(parents=True)

    def write_json(path, payload):
        path.write_text(json.dumps(payload), encoding="utf-8")

    entries = [("L4", "AR-Static"), ("L4", "AR-Gen")]
    if phase == "phase3_l4":
        entries.extend((level, method) for level, method in METHOD_ORDER if level != "L5" and (level, method) not in entries)
    methods = [method for _, method in entries]
    write_json(proc / "summary.json", {"n_eligible_users": 100})
    write_json(metrics / f"diagnostics_{ds}_{tag}_seed{seed}.json", {m: {"passed": True} for m in methods})
    write_json(slates / f"calibration_report_{tag}_seed{seed}.json", {"raw_brier": 0.02, "calibrated_brier": 0.015})
    for slate_tag in {"phase1", "phase2", phase}:
        (slates / f"slates_{slate_tag}_{tag}_seed{seed}.parquet").touch()
    regimes = {}
    for mask in ("half_basket_main", "leave_multi_m3", "leave_one"):
        pd.DataFrame([
            {"level": level, "method": m, "hits": 1.0, "recall": 0.11 + i / 100,
             "covered_categories": 0.7, "catcov": 0.13 + i / 100}
            for i, (level, m) in enumerate(entries)
        ]).to_csv(tables / f"table5_{ds}_{mask}.csv", index=False)
        regimes[mask] = {"n_test_orders": 100, "spearman_all": {"spearman_rho": 0.5, "ci_low": 0.2, "ci_high": 0.8}}
        if mask != "leave_one":
            for fig in ("fig4_rank_bump", "fig5_equal_hits"):
                (figures / f"{fig}_{ds}_{mask}.png").write_bytes(b"PNG")
    write_json(tables / f"study1_summary_{ds}.json", {"regimes": regimes, "methods": methods})
    study2_path = tables / f"study2_summary_{ds}.json"
    panel_b_path = tables / f"table9_panel_b_{ds}.csv"
    write_json(study2_path, {"slot_budgets": [1, 5, 10, 20]})
    write_json(tables / f"economic_value_summary_{ds}.json", {"rate": 0.5})
    panel_b_path.write_text("method_a,catcov_delta_mean\nAR-Gen,0.01\n", encoding="utf-8")

    report = verify_study1_run(ds, project_root=tmp_path, seed=seed, strict_sanity=True)
    assert report["slates_tag"] == phase
    digest = format_evidence_digest(report)
    for value in ("AR-Gen=0.1200/0.1400", "AR-Static=0.1100/0.1300", "Study 2: PASS",
                  "Study 3 Panel B (Table 9): PASS", "Section 8: PASS"):
        assert value in digest
    assert verify_study1_run(ds, project_root=tmp_path, seed=seed, slates_tag="phase1")["slates_tag"] == "phase1"

    if phase == "phase3_l4":
        assert "App C.1: 15/15 methods passed" in digest
        for method in ("TIGER-Set", "DMSG-H", "DDBC-H"):
            i = methods.index(method)
            assert f"{method}={0.11 + i / 100:.4f}/{0.13 + i / 100:.4f}" in digest
        diag_path = metrics / f"diagnostics_{ds}_{tag}_seed{seed}.json"
        phase2_methods = set(methods) - {"TIGER-Set", "DMSG-H", "DDBC-H"}
        write_json(diag_path, {m: {"passed": True} for m in phase2_methods})
        with pytest.raises(ValueError, match="Phase 3 L4 requires all 15 methods"):
            verify_study1_run(ds, project_root=tmp_path, seed=seed)
        write_json(diag_path, {m: {"passed": True} for m in methods})

    panel_b_path.write_text("method_a,catcov_delta_mean\nAR-Gen,inf\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Table 9.*non-finite"):
        verify_study1_run(ds, project_root=tmp_path, seed=seed)

    panel_b_path.unlink()
    write_json(study2_path, {"nested": [float("nan")]})
    with pytest.raises(ValueError, match="Study 2.*non-finite"):
        verify_study1_run(ds, project_root=tmp_path, seed=seed)
