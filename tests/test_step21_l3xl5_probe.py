"""CPU-only contracts for Step 21; never load a checkpoint or initialize CUDA."""

import builtins
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/21_run_l3xl5_and_cj_cd_probe.py"


@pytest.fixture
def probe():
    spec = importlib.util.spec_from_file_location("step21_probe", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def options(probe, mode="l3xl5_hybrid", dataset="complete_journey", *extra):
    return probe.parse_args(["--mode", mode, "--dataset", dataset, *extra])


def focal(probe, ids=(1, 2, 3), *, split="test"):
    records = []
    for u in ids:
        records.append(dict(user_id=u, order_id=u * 10 + (split == "test"), split=split, mask_id=probe.MASK,
                            candidate_pool=list(range(12)), target_items=[0, 1], n_target=2,
                            observed_items=[12, 13], n_observed=2, val_role="calibration"))
    return pd.DataFrame(records)


def test_cli_freezes_checkpoints_cohorts_and_bench_defaults(probe):
    a = options(probe, "l3xl5_hybrid", "instacart", "--cohort", "out_of_pilot2k")
    assert a.sft_checkpoint.name == "llm_sid_gen_qwen1p5b_pilot2k_full_seed13"
    assert a.covrl_checkpoint.name == "llm_sid_gen_covrl_qwen1p5b_pilot2k_full_main_N200_seed13"
    assert a.exact_batch_size == 32
    b = options(probe, "cj_decoder_decomp")
    assert b.run_tag == "step7-cj-full" and b.infer_batch_size == 16
    assert b.sft_checkpoint.name == "llm_sid_gen_qwen1p5b_full_seed13"
    t = options(probe, "timing_bench")
    assert (t.n_bench_orders, t.warmup_orders, t.precision, t.infer_batch_size) == (256, 16, "fp32", 1)
    with pytest.raises(SystemExit):
        options(probe, "l3xl5_hybrid", "instacart", "--cohort", "full")
    with pytest.raises(SystemExit):
        options(probe, "cj_decoder_decomp", "online_retail_ii")


def test_disjoint_sampling_is_keyed_and_deterministic(probe):
    panel = focal(probe, tuple(range(20)))
    pilot = focal(probe, (0, 1, 2, 3, 200, 201))
    a = probe.choose_disjoint(panel, pilot, n=8)
    b = probe.choose_disjoint(panel.iloc[::-1], pilot.iloc[::-1], n=8)
    assert a.equals(b)
    assert len(a) == 8 and set(a.order_id).isdisjoint(pilot.order_id)
    assert set(a.order_id).issubset(panel.order_id)
    with pytest.raises(ValueError, match="cannot supply"):
        probe.choose_disjoint(panel, pilot, n=17)


def test_isotonic_plateau_ties_and_proposition_two(probe):
    pool = [9, 4, 8, 3, 5, 6, 7, 1, 0, 2, 10, 11]
    # Gains tie across uncovered categories at slot 1 and after the first
    # category shrinks. llm_tie must not retain incidental pool order.
    cats = {i: (i % 3) for i in pool}
    values = {i: -20.0 + i for i in pool}
    values[4] = values[11]
    p = np.full(len(pool), 0.5)
    llm = probe.select_cg(pool, p, cats, [values[i] for i in pool])
    assert llm[:3] == [4, 11, 9]
    assert llm == probe.select_cg(pool[::-1], p, cats, [values[i] for i in pool[::-1]])
    assert probe.select_cg(pool, p, cats)[:3] == [9, 4, 8]
    # Top-K remains the historical no-prefix decoder: true LLM ties are stable.
    assert probe.topk([11, 4, 2], [-1, -1, -2])[:2] == [11, 4]


def test_calibration_only_temperature_and_candidate_brier_ece(probe):
    cal = focal(probe, split="val")
    scores = [np.linspace(-3, -10, 12), np.linspace(-2, -8, 12), np.linspace(-2, -12, 12)]
    labels = [np.arange(12) < 2 for _ in scores]
    fit = probe.probability_fit(cal, scores, labels)
    raw, adjusted = probe.hit_probs(scores[0], 99, fit)
    assert fit["tau"] > 0 and fit["m_by_observed"] == {"2": 2}
    np.testing.assert_allclose(raw, probe.m_formula(scores[0], 2, fit["tau"]))
    assert (np.diff(adjusted) <= 0).all()
    assert (adjusted >= 1e-7).all() and (adjusted <= 1 - 1e-7).all()
    assert fit["fit_raw_brier"] <= np.mean((probe.m_formula(np.stack(scores), [2, 2, 2], 1)
                                          - np.stack(labels)) ** 2)
    metrics = probe.brier_ece([np.array([0.2, 0.3, 0.8])], [np.array([0, 1, 1])])
    assert metrics["brier"] == pytest.approx((0.04 + 0.49 + 0.04) / 3)
    assert metrics["ece"] == pytest.approx(1.1 / 3)
    for invalid in (cal.assign(split="test"), cal.assign(val_role=["calibration", "tuning", "calibration"])):
        with pytest.raises(ValueError, match="only distinct val/calibration"):
            probe.probability_fit(invalid, scores, labels)


def test_score_once_per_order_and_reject_pool_order_mismatch(probe):
    a = options(probe)
    f = focal(probe)
    calls = []

    def score(h, o, pool):
        calls.append((h, o, pool))
        return [-float(i + 1) for i in pool]

    stored = probe.score_rows(a, f, {i: {99: i} for i in f.user_id}, score, role="test")
    assert len(calls) == len(f)
    scores, labels = probe.validated_scores(a, stored.iloc[::-1], f, role="test")
    assert scores[0].tolist() == [-float(i + 1) for i in range(12)]
    assert labels[0].sum() == 2
    stored.at[0, "candidate_pool"] = list(reversed(stored.at[0, "candidate_pool"]))
    with pytest.raises(ValueError, match="misaligned"):
        probe.validated_scores(a, stored, f, role="test")


def test_calibration_history_excludes_val_even_for_same_test_user(probe, tmp_path, monkeypatch):
    a = options(probe)
    monkeypatch.setattr(probe, "ROOT", tmp_path)
    proc = probe.guide.proc_path(tmp_path, a.dataset)
    proc.mkdir(parents=True)
    pd.DataFrame({"split": ["train", "val", "test", "train"], "user_id": [1, 1, 1, 2],
                  "items": [[100, 100], [200], [300], [400]]}).to_parquet(proc / "orders.parquet")
    h_test, h_cal = probe.histories(a, test=focal(probe, (1,)), cal=focal(probe, (1, 2), split="val"))
    assert h_test == {1: {100: 2, 200: 1}}
    assert h_cal == {1: {100: 2}, 2: {400: 1}}


def forbid_torch(monkeypatch):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] == "torch":
            raise AssertionError("Disk verification tried to import Torch")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)


def test_hybrid_verify_only_rebuilds_scores_metrics_and_c1(probe, tmp_path, monkeypatch, capsys):
    decoder = probe.step7()
    monkeypatch.setattr(probe, "ROOT", tmp_path)
    # Reuse real Step 7 helpers from the repo even though outputs are isolated.
    monkeypatch.setattr(probe, "step7", lambda: decoder)
    forbid_torch(monkeypatch)
    a = options(probe)
    t, c = focal(probe), focal(probe, split="val")
    cats = {i: i % 4 for i in range(12)}
    hist = {1: {0: 1}, 2: {1: 1}, 3: {0: 1, 1: 1}}
    for name, func in {
        "test_focal": lambda _: t, "calibration_focal": lambda _: c,
        "native_catalog": lambda _: cats, "histories": lambda *_, **__: (hist, {}),
        "baseline_slates": lambda *_, **__: (pd.DataFrame(), {}),
    }.items():
        monkeypatch.setattr(probe, name, func)
    paths = probe.output_paths(a)

    def raw(f, role):
        return probe.score_rows(a, f, hist, lambda h, o, pool: [-float((i + len(h)) % 12 + 1) for i in pool],
                                role=role)

    probe.guide.write_artifact(paths["scores"], pd.concat([raw(c, "calibration"), raw(t, "test")]))
    fit, brier, generated = probe.rebuild_hybrid(a, paths, t, c)
    probe.guide.write_artifact(paths["slates"], generated)
    table, evidence = probe.hybrid_analysis(a, pd.read_parquet(paths["slates"]), t, hist, cats, {})
    probe.guide.write_artifact(paths["table"], table)
    probe.guide.write_artifact(paths["summary"], dict(probe.identity(a), **evidence, calibration=fit,
                                                      test_calibration=brier, precision="bf16", slurm_job_id="fixture"))
    assert evidence["n_bootstrap"] == 2000
    assert table.loc[table.metric.eq("Explore-Recall@10"), "n_users"].eq(2).all()
    argv = ["--mode", a.mode, "--dataset", a.dataset, "--verify-only"]
    probe.main(argv)
    assert "PASS: verified" in capsys.readouterr().out
    generated.at[0, "slate"] = [99, *generated.at[0, "slate"][1:]]
    probe.guide.write_artifact(paths["slates"], generated)
    with pytest.raises(ValueError, match="reconstruction"):
        probe.main(argv)


def test_decoder_slot1_and_timing_telemetry_without_torch(probe, monkeypatch):
    forbid_torch(monkeypatch)
    dec = probe.step7()
    audit = dec["Slot1Audit"]()
    audit.record_c(1, [100], [3, 4], [-3, -4], 3)
    audit.compare_d(1, [100], [3, 4], [-3, -4], 3)
    assert audit.diffs == {1: 0.0} and not audit.c
    a = options(probe, "timing_bench", "complete_journey", "--n-bench-orders", "3")
    f = focal(probe)
    settings = probe.timing_settings(a, "NVIDIA A800")
    orders = [dict(key, latency_ms=ms, slate=list(range(10)))
              for key, ms in zip(probe.keys_records(f), [1.0, 2.0, 9.0])]
    timing = {m: dict(orders=orders, peak_vram_bytes=2**20) for m in probe.BENCH_METHODS}
    table, checks = probe.timing_evidence(a, f, timing, settings)
    assert table["p50_ms"].eq(2.0).all()
    assert table["p95_ms"].iloc[0] == pytest.approx(8.3)
    assert table["gpu_sec_per_1k_orders"].eq(4.0).all()
    assert table["peak_vram_mb"].eq(1.0).all()
    assert all(c["passed"] for c in checks.values())
    timing[probe.BENCH_METHODS[-1]] = dict(orders=orders[:-1], peak_vram_bytes=2**20)
    with pytest.raises(ValueError, match="focal key set"):
        probe.timing_evidence(a, f, timing, settings)


def test_timing_verify_only_rechecks_serialized_protocol(probe, tmp_path, monkeypatch, capsys):
    decoder = probe.step7()
    monkeypatch.setattr(probe, "ROOT", tmp_path)
    monkeypatch.setattr(probe, "step7", lambda: decoder)
    monkeypatch.setitem(probe.SIZES, "complete_journey", 3)
    f, cal = focal(probe), focal(probe, split="val")
    monkeypatch.setattr(probe, "masks", lambda *_: f)
    monkeypatch.setattr(probe, "with_pools", lambda _, rows: rows)
    monkeypatch.setattr(probe, "calibration_focal", lambda _: cal)
    forbid_torch(monkeypatch)
    argv = ["--mode", "timing_bench", "--dataset", "complete_journey", "--n-bench-orders", "2",
            "--warmup-orders", "1", "--verify-only"]
    a = probe.parse_args(argv)
    paths = probe.output_paths(a)
    settings = probe.timing_settings(a, "NVIDIA A800")
    keys = probe.keys_records(f)
    orders = [dict(key, latency_ms=2.0, slate=list(range(10))) for key in keys[1:]]
    measures = {m: dict(orders=orders, peak_vram_bytes=2**20) for m in probe.BENCH_METHODS}
    table, checks = probe.timing_evidence(a, f.iloc[1:], measures, settings)
    receipt = dict(probe.identity(a), **settings, diagnostics=checks, slurm_job_id="fixture",
                   n_full_orders=len(f), sample_keys=keys, measurements=measures,
                   benchmark_table=table.to_dict(orient="records"), parameter_dtypes=["torch.float32"],
                   calibration=dict(fit_split="val", fit_role="calibration", n_fit_orders=len(cal), tau=2.0))
    probe.guide.write_artifact(paths["table"], table)
    probe.guide.write_artifact(paths["summary"], receipt)
    probe.main(argv)
    assert "PASS: verified" in capsys.readouterr().out
    receipt["gpu_model"] = "NVIDIA L40"
    probe.guide.write_artifact(paths["summary"], receipt)
    with pytest.raises(ValueError, match="hardware or protocol"):
        probe.main(argv)


def test_cj_verify_only_demands_exact_slot1_scores(probe, tmp_path, monkeypatch, capsys):
    decoder = probe.step7()
    monkeypatch.setattr(probe, "ROOT", tmp_path)
    monkeypatch.setattr(probe, "step7", lambda: decoder)
    f = focal(probe)
    monkeypatch.setattr(probe, "test_focal", lambda _: f)
    a = probe.cj_args(options(probe, "cj_decoder_decomp"))
    job = "fixture"
    levels = decoder["decoder_levels"](a)
    arms = (decoder["ARM_A"], decoder["ARM_C"], decoder["ARM_D"], decoder["ARM_E"])
    cats = {i: i % 3 for i in range(12)}
    hist = {1: {0: 1}, 2: {1: 1}, 3: {12: 1}}
    items = pd.DataFrame({"item_idx": list(cats), "category_id": list(cats.values())})
    proc = probe.guide.proc_path(tmp_path, a.dataset)
    proc.mkdir(parents=True)
    items.to_parquet(proc / "items.parquet")
    monkeypatch.setattr(decoder["common"], "histories_for", lambda *_: hist)
    monkeypatch.setattr(decoder["common"], "metric_input",
                        lambda *_: (cats, {}, SimpleNamespace(high_pop_mask=np.ones(12, dtype=bool))))
    # Let endpoint_report read an independent baseline; the actual ordered
    # comparison and exact score checks remain the original Step 7 logic.
    frames = []
    for method, level in levels.items():
        path = a.covrl_checkpoint if method == arms[3] else a.sft_checkpoint
        slate = [0, *range(2, 11)] if method == arms[2] else list(range(10))
        frames.append(f[probe.KEYS].assign(
            method=method, level=level, checkpoint=str(path), k=10, dataset=a.dataset,
            pool_id=probe.POOL, seed=probe.SEED, run_tag=a.run_tag, step7_job_id=job, latency_ms=2.0,
            slate=[slate] * len(f), forward_passes=pd.NA, slot1_abs_score_diff=0.0,
            **dict(zip(decoder["common"].AUDIT, (10, 0, 0, 0), strict=True)),
        ))
    stored = pd.concat(frames, ignore_index=True)
    controls = stored.loc[~stored["method"].isin(a.arms)]
    monkeypatch.setattr(probe, "cj_controls", lambda *_: [controls])
    parent = stored.loc[stored["method"].eq(arms[0])].assign(method=decoder["PARENT"])
    monkeypatch.setitem(decoder["endpoint_report"].__globals__, "stored_reference", lambda *_: parent)
    forbid_torch(monkeypatch)
    paths = probe.output_paths(a)
    probe.guide.write_artifact(paths["slates"], stored)
    table, slots, evidence = probe.cj_analysis(a, stored, f, hist, items, job)
    assert evidence["c_to_d"]["recall"]["mean"] == -0.5
    probe.guide.write_artifact(paths["table"], table)
    probe.guide.write_artifact(paths["slots"], slots)
    probe.guide.write_artifact(paths["summary"], dict(probe.identity(a), **evidence, slurm_job_id=job))
    argv = ["--mode", a.mode, "--dataset", a.dataset, "--verify-only"]
    probe.main(argv)
    assert "PASS: verified" in capsys.readouterr().out
    stored.loc[stored["method"].eq(arms[2]), "slot1_abs_score_diff"] = 1e-5
    probe.guide.write_artifact(paths["slates"], stored)
    with pytest.raises(ValueError, match="exact C/D score-vector"):
        probe.main(argv)
