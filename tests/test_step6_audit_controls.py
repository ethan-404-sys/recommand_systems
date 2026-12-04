"""Step 6 contracts with synthetic orders, no checkpoints or GPU work."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from slate_basket.calibration.isotonic import HitProbabilityCalibrator
from slate_basket.evaluation.diagnostics import run_pre_analysis_checks
from slate_basket.models.l5_llm import llm_rerank, llm_sid_gen

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def audit():
    namespace = runpy.run_path(str(ROOT / "scripts/14_audit_controls.py"))
    return SimpleNamespace(**namespace)


def test_c1_short_legal_pool_and_exact_keys():
    keys = ["split", "user_id", "order_id", "mask_id"]
    masks = pd.DataFrame([("test", "a", "1", "m"), ("test", "b", "2", "m")], columns=keys)
    masks = masks.assign(observed_items=[[0], [0]], target_items=[[1], [3]])
    pools = masks[keys].assign(candidate_pool=[[0, 1, 2], [3, 4]])
    rows = masks[keys].assign(method="m", slate=[[1, 2], [3, 4]])
    assert run_pre_analysis_checks(rows, masks, pools)["m"]["passed"]
    assert run_pre_analysis_checks(rows, masks, pools, expected_keys=masks)["m"]["passed"]
    short = rows.assign(slate=[[1], [3, 4]])
    assert run_pre_analysis_checks(short, masks, pools)["m"]["short_slate_violations"] == 1
    missing = run_pre_analysis_checks(rows.iloc[:1], masks, pools, expected_keys=masks)["m"]
    assert not missing["passed"] and missing["missing_keys"] == 1
    duplicate = run_pre_analysis_checks(pd.concat([rows, rows.iloc[:1]]), masks, pools, expected_keys=masks)["m"]
    assert not duplicate["passed"] and duplicate["duplicate_keys"] == 1
    foreign = rows.assign(order_id=["1", "unknown"])
    extra = run_pre_analysis_checks(foreign, masks, pools, expected_keys=masks)["m"]
    assert not extra["passed"] and extra["unexpected_keys"] == extra["missing_keys"] == 1
    with pytest.raises(ValueError, match="expected keys"):
        run_pre_analysis_checks(rows.iloc[:0], masks, pools, expected_keys=masks)


def test_sid_mapping_roundtrip_and_swap_with_unchanged_vocab(tmp_path, monkeypatch, caplog):
    items = pd.DataFrame({"item_idx": [1, 2], "product_name": ["one", "two"], "category_id": [0, 0],
                          "category_name": ["food", "food"]})
    mapping = {1: (0, 0, 0, 0), 2: (0, 0, 0, 1)}
    cls = llm_sid_gen.LLMSIDGenRecommender
    rec = cls(items, mapping)
    rec._added_ids = [1, 2]
    monkeypatch.setattr(llm_sid_gen, "_save_adapter", lambda *args, **kwargs: None)
    monkeypatch.setattr(llm_sid_gen, "_load_config", lambda *args: (
        rec.config, {"sid_vocabulary": rec.sid_vocabulary, "sid_token_ids": rec._added_ids},
    ))
    monkeypatch.setattr(cls, "_prepare_vocabulary", lambda self: rec._added_ids)
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(
        PeftModel=SimpleNamespace(from_pretrained=lambda model, path: "loaded")))
    rec.save(tmp_path)
    path = tmp_path / "item_sid_mapping.json"
    assert json.loads(path.read_text()) == {str(i): sid for i, sid in rec.sids.items()}
    assert cls.load(tmp_path, items, dict(reversed(list(mapping.items())))).model == "loaded"
    with pytest.raises(ValueError, match="item_idx -> SID"):
        cls.load(tmp_path, items, {1: mapping[2], 2: mapping[1]})
    path.unlink()
    assert cls.load(tmp_path, items, mapping).model == "loaded"
    assert "Legacy SID adapter" in caplog.text


def test_each_neural_constructor_immediately_follows_seed():
    tree = ast.parse((ROOT / "scripts/03_train_models.py").read_text())
    models = {"BCTRecommender", "SASRecRecommender", "ARGenRecommender"}
    found = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if not isinstance(body, list):
            continue
        for previous, current in zip(body, body[1:]):
            value = getattr(current, "value", None)
            if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id in models:
                assert ast.unparse(previous) == "seed_everything(args.seed)"
                found.add(value.func.id)
    assert found == models


def test_pool_retriever_seed_is_explicit_and_recorded():
    tree = ast.parse((ROOT / "scripts/02_build_candidate_pools.py").read_text())
    cli = next(n for n in ast.walk(tree) if isinstance(n, ast.Call) and n.args
               and isinstance(n.args[0], ast.Constant) and n.args[0].value == "--retriever-bct-seed")
    assert next(k.value.value for k in cli.keywords if k.arg == "default") == 13
    assert "bct_seed{args.retriever_bct_seed}.pt" in ast.unparse(tree)
    assert "'retriever_bct_seed': args.retriever_bct_seed" in ast.unparse(tree)


@pytest.fixture
def repo_guard():
    return runpy.run_path(str(ROOT / "scripts/verify_repo.py"))


def test_gitignore_and_index_guard(monkeypatch, repo_guard):
    ignored = subprocess.run(
        ["git", "check-ignore", "--no-index", "data/models/Qwen2.5-1.5B-Instruct",
         "data/models/weights", "data/models/.gitkeep", ".expctl-receipts/nested/.gitkeep"],
        cwd=ROOT, check=True, text=True, capture_output=True,
    ).stdout.splitlines()
    assert set(ignored) == {"data/models/Qwen2.5-1.5B-Instruct", "data/models/weights",
                            ".expctl-receipts/nested/.gitkeep"}
    verify = repo_guard["check_git_hygiene"]
    entries = ("120000 object 0\tdata/models/.gitkeep\0"
               "100644 object 0\tdata/models/some weight\nfile\0"
               "100644 object 0\t.expctl-receipts/.gitkeep\0")
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: entries)
    errors = verify()
    assert len(errors) == 3 and all("Forbidden model/runtime" in err for err in errors)


def test_git_guard_checks_staged_sizes_and_runtime_paths(monkeypatch, repo_guard):
    def git(args, **kwargs):
        if args[-3:] == ["ls-files", "--stage", "-z"]:
            return ("100644 one 0\tguard.lock\0"
                    "100644 two 0\toutputs/tables/stage_b/cache/.gitkeep\0"
                    "100644 three 0\toutputs/reports/report.md\0"
                    "100644 four 0\tdocs/large.txt\0"
                    "100644 five 0\tdocs/limit.txt\0")
        assert args[-2:] == ["cat-file", "--batch-check=%(objectsize)"] and kwargs["input"] == "four\nfive\n"
        return "5242881\n5242880\n"

    monkeypatch.setattr(subprocess, "check_output", git)
    errors = repo_guard["check_git_hygiene"]()
    assert len(errors) == 4
    assert all(any(name in error for error in errors) for name in (
        "guard.lock", "stage_b/cache/.gitkeep", "outputs/reports/report.md", "docs/large.txt",
    ))


def test_repo_ratchets_report_new_stub_paths_and_sprawl(tmp_path, monkeypatch, repo_guard):
    check = repo_guard["check_paths_and_syntax"]
    monkeypatch.setitem(check.__globals__, "REPO", tmp_path)
    package = tmp_path / "src/slate_basket"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "stub.py").write_text('# ignored\n"stub"\n')
    (package / "paths.py").write_text('paths = ("/guisongxia01/example", "/guisongxia02/example")\npass\npass\npass\n')
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "giant.py").write_text("import runpy as rp\n" + 'rp.run_path("example")\n' * 37 + "\n" * 663)
    errors = check()
    assert len(errors) == 5
    assert all(any(fragment in error for error in errors) for fragment in (
        "stub.py", "/guisongxia01/", "/guisongxia02/", "701 lines", "37 calls",
    ))


def test_pool_prefix_copy_rates_and_paired_users(audit):
    assert audit.copy_rates([1, 2, 3], [1, 2, 3], 3) == (True, 1)
    assert audit.copy_rates([2, 1, 3], [1, 2, 3], 3) == (False, 1)
    assert audit.copy_rates([2, 1, 4], [1, 2, 3], 3) == (False, 2 / 3)
    atom = np.array([[0, 1], [0, 1], [1, 0]])
    data = np.repeat(atom[:, :, None], 4, axis=2).astype(float)
    _, contrasts = audit.paired_metrics(data, ["a", "a", "b"], ["base", "new"], [("new", "base")])
    recall = contrasts[0]["metrics"]["recall"]
    assert recall == {"mean": pytest.approx(1 / 3), "ci_low": -1.0, "ci_high": 1.0, "n_users": 2}


def test_permutation_determinism_and_real_rerank_index_fallback(audit, monkeypatch):
    a = audit.permutation_indices(20, 13, "order A", "shuffled")
    np.testing.assert_array_equal(a, audit.permutation_indices(20, 13, "order A", "shuffled"))
    assert sorted(a.tolist()) == list(range(20))
    assert not np.array_equal(a, audit.permutation_indices(20, 13, "order B", "shuffled"))
    assert audit.permutation_indices(3, 13, "order A", "reversed").tolist() == [2, 1, 0]
    pool = np.array([11, 12, 13, 14])
    logits = np.array([9.0, 2.0, 6.0, 1.0])
    indices = audit.permutation_indices(len(pool), 13, "order A", "reversed")
    tok = SimpleNamespace(eos_token_id=1, pad_token_id=0, decode=lambda *a, **kw: "1,1,99]}")
    rec = llm_rerank.LLMRerankRecommender(dict.fromkeys(pool, "item"), model=object(), tokenizer=tok)
    monkeypatch.setattr(rec, "_compact_prompt_ids", lambda *a, **kw: [7])
    monkeypatch.setattr(llm_rerank, "_generate", lambda *a, **kw: [[0]])
    res, audits = rec.generate_slates_batch([{}], [[]], [pool[indices]], [logits[indices]], k=3)
    assert res == [[14, 11, 13]]  # index 1 -> presented item 14; fallback -> highest original logits
    assert audits[0]["fallback_slots"] == 2 and audits[0]["invalid_or_dup_count"] == 2


def test_stored_pilot_keys_not_a_new_sample(audit):
    keys = pd.DataFrame([("test", str(i), str(i + 10), audit.MASK) for i in range(2003)], columns=audit.KEYS)
    selected = keys.iloc[3:].sample(frac=1, random_state=13)
    result = audit.select_pilot(keys, selected)
    assert set(result["user_id"]) == set(selected["user_id"])
    bad = selected.copy()
    bad.iloc[0, 2] = "wrong order"
    with pytest.raises(ValueError, match="pilot keys"):
        audit.select_pilot(keys, bad)
    assert audit.use_pilot(audit.parse_args(["--mode", "rerank_perm", "--dataset", "instacart", "--max-orders", "2000"]))


def test_three_probability_arms_and_heldout_brier(audit):
    calibrator = HitProbabilityCalibrator()
    calibrator.fit_expected_m(np.array([1, 2]), np.array([2, 3]))
    calibrator.fit_isotonic(np.array([.1, .2, .5, .8]), np.array([0, 0, 1, 1]))
    before = calibrator.iso.y_thresholds_.copy()
    logits = np.array([[0., np.log(3.)], [1., 1.]])
    arms = audit.probability_arms(logits, [1, 2], calibrator)
    expected = 1 - np.power(1 - np.array([[.25, .75], [.5, .5]]), [[2], [3]])
    np.testing.assert_allclose(arms[audit.ARMS[0]], expit(logits))
    np.testing.assert_allclose(arms[audit.ARMS[1]], expected)
    np.testing.assert_allclose(arms[audit.ARMS[2]], calibrator.transform(expected.ravel()).reshape(2, 2))
    heldout = np.array([[1, 0], [0, 1]])
    for probabilities in arms.values():
        acc = audit.Reliability()
        acc.update(probabilities[:1], heldout[:1])
        acc.update(probabilities[1:], heldout[1:])
        result = acc.report()
        assert result["brier"] == pytest.approx(np.square(probabilities - heldout).mean())
        assert len(result["bins"]) == 10 and sum(row["count"] for row in result["bins"]) == heldout.size
    np.testing.assert_array_equal(calibrator.iso.y_thresholds_, before)


def test_reliability_bin_edges_and_exact_tie_rate(audit):
    acc = audit.Reliability()
    acc.update([[0., .5, .5, 1.]], [[0, 1, 0, 1]])
    result = acc.report()
    assert result["plateau_tie_rate"] == .5
    assert result["orders_with_probability_ties_rate"] == 1
    assert result["bins"][5]["count"] == 2
    assert result["bins"][9]["mean_prediction"] == 1
    assert result["ece"] == 0
    assert result["brier"] == .125


def test_small_cpu_run_writes_stored_slate_and_disjoint_fit_evidence(tmp_path, audit, monkeypatch):
    ds = "complete_journey"
    namespace = audit.run.__globals__
    monkeypatch.setitem(namespace, "ROOT", tmp_path)
    monkeypatch.setitem(audit.COUNTS, ds, 3)
    monkeypatch.delitem(audit.AUDITED_PREFIX_CATCOV, ds)
    monkeypatch.setenv("SLURM_JOB_ID", "synthetic")
    proc = tmp_path / "data" / "processed" / ds
    pool_dir = tmp_path / "data" / "pools" / ds
    proc.mkdir(parents=True)
    pool_dir.mkdir(parents=True)
    pd.DataFrame({"item_idx": range(201), "category_id": np.arange(201) % 7}).to_parquet(proc / "items.parquet")
    users = pd.DataFrame({"user_id": ["a", "b", "c"], "val_role": ["calibration", "selection", "tuning"]})
    users.to_parquet(proc / "users.parquet")
    masks, orders = [], []
    for i, uid in enumerate(users["user_id"], 1):
        orders.append(("train", uid, [0, 3]))
        val_targets = {"a": [1, 3], "b": [2], "c": [3, 4]}
        for split, target in (("val", val_targets[uid]), ("test", [3, 199, 200])):
            masks.append((split, uid, f"{uid}-{split}", audit.MASK, [0], target, 1, len(target)))
            orders.append((split, uid, [0, *target]))
    masks = pd.DataFrame(masks, columns=[*audit.KEYS, "observed_items", "target_items", "n_observed", "n_target"])
    masks.to_parquet(proc / "masks.parquet")
    pd.DataFrame(orders, columns=["split", "user_id", "items"]).to_parquet(proc / "orders.parquet")
    masks[audit.KEYS].assign(pool_id=audit.POOL, candidate_pool=[list(range(1, 201))] * len(masks)).to_parquet(
        pool_dir / "pools_main_N200.parquet")
    test, val = audit.load_histories(proc, users["user_id"], ["a", "b"])
    assert 1 in test["a"] and 1 not in val["a"] and 200 not in test["a"]

    class FakeBCT:
        def score_batch_candidates(self, histories, observed, pools):
            assert all(list(o) == [0] for o in observed)
            return np.tile(np.linspace(1, 0, 200), (len(pools), 1))

    def load_bct(dataset, n_items, device):
        assert (dataset, n_items, device) == (ds, 201, "cpu")
        return FakeBCT()

    monkeypatch.setitem(namespace, "load_bct", load_bct)
    model_rows = audit.slate_rows(
        masks[masks["split"].eq("test")], ds, audit.RERANK, "L5", audit.MODEL,
        [list(range(1, 11)), list(range(10, 0, -1)), list(range(11, 21))],
        raw_valid_count=10, invalid_or_dup_count=0, fallback_slots=0,
    ).assign(latency_ms=10.)
    source = audit.source_slates(ds)
    source.parent.mkdir(parents=True)
    model_rows.to_parquet(source)

    for mode in ("pool_prefix", "calibration_arms"):
        command = ["--mode", mode, "--dataset", ds]
        audit.main(command)
        audit.main([*command, "--verify-only", "--expected-job-id", "synthetic"])
        with pytest.raises(ValueError, match="stale or mismatched"):
            audit.main([*command, "--verify-only", "--expected-job-id", "wrong"])

    prefix_paths = audit.artifact_paths("pool_prefix", ds)
    prefix = json.loads(prefix_paths["summary"].read_text())
    assert prefix["order_controls"][audit.RERANK]["exact_order_copy_rate_vs_original"] == 1 / 3
    assert prefix["order_controls"][audit.RERANK]["set_overlap_at_10_vs_original"] == 2 / 3
    cal_paths = audit.artifact_paths("calibration_arms", ds)
    report = json.loads(cal_paths["summary"].read_text())
    assert report["fit"]["n_users"] == 1 and report["fit"]["global_expected_m"] == 2
    assert {key: val["sample"] for key, val in report["reliability"].items()} == audit.FIT_LABELS
    reliability = pd.read_csv(cal_paths["reliability"])
    assert len(reliability) == 90
    assert reliability.groupby(["split", "arm"])["count"].sum()["test"].eq(600).all()
    raw = expit(np.linspace(1, 0, 200))
    y = np.isin(np.arange(1, 201), [3, 199, 200])
    assert report["reliability"]["test"]["arms"]["raw_bct_sigmoid"]["brier"] == pytest.approx(np.square(raw - y).mean())
    selection = masks[masks["split"].eq("val")].assign(val_role=["calibration", "selection", "tuning"])
    with pytest.raises(ValueError, match="calibration role only"):
        audit.fit_calibrator(selection, val, FakeBCT(), {})


@pytest.mark.parametrize(("args", "resources"), [
    (["--mode", "pool_prefix"], ("--cpus-per-task=4", "--mem=32G", None)),
    (["--mode", "calibration_arms", "--dataset", "online_retail_ii"], ("--cpus-per-task=2", "--mem=16G", None)),
    (["--mode", "rerank_perm", "--dataset", "instacart", "--pilot-from-slates"],
     ("--cpus-per-task=4", "--mem=32G", "--gres=gpu:1")),
])
def test_submit_dry_run_resources(args, resources):
    result = subprocess.run(["bash", "scripts/slurm/submit_step6_audit_expctl.sh", "--dry-run",
                             "--skip-local-tests", *args], cwd=ROOT, check=True, text=True, capture_output=True)
    for resource in resources:
        if resource is None:
            assert "#SBATCH --gres" not in result.stdout
        else:
            assert f"#SBATCH {resource}" in result.stdout
    assert "#SBATCH --exclude=gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu43,gpu48" in result.stdout
    assert "scripts/14_audit_controls.py --verify-only" in result.stdout
