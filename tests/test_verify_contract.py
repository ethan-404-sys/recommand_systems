"""Unit tests for executable verification gates (slate_basket.verify)."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import pytest

from slate_basket.analysis.study1_misalignment import METHOD_ORDER
from slate_basket.evaluation.slate_store import save_slates
from slate_basket.verify import check_finite_tree, format_evidence_digest, resolve_slates_path, verify_study1_run


def test_check_finite_tree_detects_nan_and_inf() -> None:
    assert check_finite_tree({"a": 1.0, "b": [0.5, None, "ok", True]}) == []
    bad = check_finite_tree({"a": float("nan"), "nested": {"x": float("inf")}})
    assert len(bad) == 2


def _write_slate(path: Path, *, methods=("Pop",), dataset="complete_journey", seed=13, empty=False) -> None:
    row = dict(dataset=dataset, split="test", method=None, level="L0", checkpoint="fixture",
               seed=seed, user_id="u1", order_id="o1", mask_id="half_basket_main", pool_id="main_N200",
               k=10, slate=list(range(10)), latency_ms=1.0, forward_passes=0)
    frame = pd.DataFrame([dict(row, method=method) for method in methods])
    save_slates(frame.iloc[:0] if empty else frame, path)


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
        json.dumps({m: {"passed": True} for m in ("Pop", "BCT", "Coverage-Greedy")}), encoding="utf-8"
    )
    (tmp_path / "outputs" / "slates" / ds / "calibration_report_main_N200_seed13.json").write_text(
        json.dumps({"raw_brier": 0.02, "calibrated_brier": 0.015}), encoding="utf-8"
    )
    _write_slate(tmp_path / "outputs" / "slates" / ds / "slates_phase1_main_N200_seed13.parquet",
                 methods=("Pop", "BCT", "Coverage-Greedy"))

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


@pytest.mark.parametrize(("defect", "pattern"), [
    ("missing", "Missing stored slates"), ("empty", "Empty stored slates"),
    ("invalid", "Unreadable stored slates"), ("ambiguous", "Ambiguous stored slates.*--slates-tag"),
])
def test_verify_run_rejects_invalid_untagged_slate(tmp_path, defect, pattern):
    slates = tmp_path / "outputs/slates/complete_journey"
    slates.mkdir(parents=True)
    main = slates / "slates_phase1_main_N200_seed13.parquet"
    if defect == "empty":
        _write_slate(main, empty=True)
    elif defect == "invalid":
        main.write_text("not parquet")
    elif defect == "ambiguous":
        _write_slate(main)
        _write_slate(slates / "slates_main_N200_seed13_phase2.parquet")
    with pytest.raises(ValueError, match=pattern):
        verify_study1_run("complete_journey", project_root=tmp_path)


@pytest.mark.parametrize(("defect", "pattern"), [
    ("subset", "Stored slates and Appendix C.1 diagnostics report different method sets"),
    ("test_subset", "Stored slate test split does not cover all diagnostic methods"),
    ("no_test", "Stored slates have no test split"),
])
def test_verify_run_binds_stored_methods_to_full_diagnostics(tmp_path, defect, pattern):
    ds = "complete_journey"
    methods = [method for level, method in METHOD_ORDER if level != "L5"]
    assert len(methods) == 15
    slates = tmp_path / "outputs/slates" / ds
    metrics = tmp_path / "outputs/metrics"
    tables = tmp_path / "outputs/tables" / ds
    proc = tmp_path / "data/processed" / ds
    for directory in (slates, metrics, tables, proc):
        directory.mkdir(parents=True)
    (proc / "summary.json").write_text('{"n_eligible_users": 1}')
    (metrics / f"diagnostics_{ds}_main_N200_seed13.json").write_text(
        json.dumps({method: {"passed": True} for method in methods}),
    )
    (slates / "calibration_report_main_N200_seed13.json").write_text('{"raw_brier": 0.2, "calibrated_brier": 0.1}')
    regimes = {}
    for mask in ("half_basket_main", "leave_multi_m3", "leave_one"):
        pd.DataFrame(dict(method=methods, level="L1", recall=0.5, catcov=0.5, hits=1.0, covered_categories=1.0)
                     ).to_csv(tables / f"table5_{ds}_{mask}.csv", index=False)
        regimes[mask] = dict(n_test_orders=1, spearman_all=dict(spearman_rho=0.5, ci_low=0.2, ci_high=0.8))
    (tables / f"study1_summary_{ds}.json").write_text(json.dumps(dict(methods=methods, regimes=regimes)))
    path = slates / "slates_phase2_panel_b_main_N200_seed13.parquet"
    frame = pd.DataFrame({"method": methods, "split": "test"})
    frame.drop(columns="split").to_parquet(path, index=False)
    assert verify_study1_run(ds, project_root=tmp_path, slates_tag="phase2_panel_b")["ok"]
    if defect == "subset":
        frame = frame.iloc[:3]
    else:
        first_val = 0 if defect == "no_test" else 3
        frame.loc[first_val:, "split"] = "val"
    frame.to_parquet(path, index=False)
    with pytest.raises(ValueError, match=pattern):
        verify_study1_run(ds, project_root=tmp_path, slates_tag="phase2_panel_b")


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


@pytest.mark.parametrize(("ds", "phase"), [("complete_journey", "phase2"), ("complete_journey", "phase3_l4"),
                                          ("instacart", "phase2")])
def test_digest_and_optional_checks_use_seed_scoped_artifacts(tmp_path: Path, ds: str, phase: str) -> None:
    tag, seed = "main_N200", 29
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
        _write_slate(slates / f"slates_{slate_tag}_{tag}_seed{seed}.parquet", methods=methods, dataset=ds, seed=seed)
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
    write_json(tables / "economic_value_summary_complete_journey.json",
               {"rate": 0.5 if ds == "complete_journey" else float("nan")})
    panel_b_path.write_text("method_a,catcov_delta_mean\nAR-Gen,0.01\n", encoding="utf-8")

    def verify(**kwargs):
        return verify_study1_run(ds, project_root=tmp_path, seed=seed, slates_tag=phase, **kwargs)

    report = verify(strict_sanity=True)
    assert report["slates_tag"] == phase
    digest = format_evidence_digest(report)
    for value in ("AR-Gen=0.1200/0.1400", "AR-Static=0.1100/0.1300", "Study 2: PASS",
                  "Study 3 Panel B (Table 9): PASS"):
        assert value in digest
    assert ("Section 8: PASS" in digest) == (ds == "complete_journey")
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
            verify()
        write_json(diag_path, {m: {"passed": True} for m in methods})

    panel_b_path.write_text("method_a,catcov_delta_mean\nAR-Gen,inf\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Table 9.*non-finite"):
        verify()

    panel_b_path.unlink()
    write_json(study2_path, {"nested": [float("nan")]})
    with pytest.raises(ValueError, match="Study 2.*non-finite"):
        verify()
