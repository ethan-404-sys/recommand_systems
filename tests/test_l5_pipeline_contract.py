"""CPU contracts for taxonomy, frozen test pairing and L5 run receipts."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("l5_stage", ROOT / "scripts/09_run_l5_stage.py")
stage = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stage)


@pytest.mark.parametrize(("dataset", "taxonomy", "expected"), [
    ("complete_journey", "product.csv", 307),
    ("instacart", "aisles.csv", 134),
])
def test_real_category_names_cover_full_catalog(dataset, taxonomy, expected):
    items_path = ROOT / "data" / "processed" / dataset / "items.parquet"
    raw_dir = ROOT / "data" / "raw" / dataset
    if not items_path.is_file() or not (raw_dir / taxonomy).is_file():
        pytest.skip(f"{dataset} corpus is not installed")
    items = pd.read_parquet(items_path)
    names = stage.load_category_names(dataset, items, raw_dir)
    assert len(names) == expected
    assert set(names) == set(items["category_id"])
    assert all(isinstance(name, str) and name == " ".join(name.split()) and name for name in names.values())
    assert len({name.casefold() for name in names.values()}) == expected
    if dataset == "instacart":
        assert names[24] == "fresh fruits"
    else:
        assert names[0] == "(CORP USE ONLY)"
        assert names[306] == "YOGURT"


def test_taxonomy_normalizes_and_disambiguates_labels(tmp_path):
    items = pd.DataFrame({"category_id": [2, 6, 8, 9, 2]})
    (tmp_path / "aisles.csv").write_text("aisle_id,aisle\n2, Fruit \n6,fruit\n8,Fruit (2)\n9,    \n")
    names = stage.load_category_names("instacart", items, tmp_path)
    assert names == {2: "Fruit (2) (2)", 6: "fruit (6)", 8: "Fruit (2)", 9: "Unspecified category"}
    with pytest.raises(ValueError, match="Missing or ambiguous"):
        stage.load_category_names("instacart", pd.DataFrame({"category_id": [123]}), tmp_path)


def test_hm_taxonomy_reads_processed_names_without_raw_files(tmp_path):
    raw = tmp_path / "data/raw"
    path = raw.parent / "processed/hm_fashion/category_names.parquet"
    path.parent.mkdir(parents=True)
    pd.DataFrame({"category_id": [82], "category_name": [" Short   sleeve "]}).to_parquet(path, index=False)
    assert stage.load_category_names("hm_fashion", pd.DataFrame({"category_id": [82]}), raw) == {82: "Short sleeve"}


@pytest.fixture
def catalog_cohort():
    users = pd.DataFrame({
        "user_id": [f"u{i:02}" for i in range(17)],
        "val_role": ["tuning"] * 8 + ["calibration"] * 5 + ["selection"] * 4,
    })
    masks = users[["user_id"]].assign(
        split="test", mask_id=stage.MASK, order_id=[f"order{i}" for i in range(len(users))],
        observed_items=[[0]] * len(users), target_items=[[1, 2, 3]] * len(users), n_target=3,
        candidate_pool=[[1, 2, 3, 4]] * len(users),
    )
    return masks, users


def test_stratified_cohort_is_exact_deterministic_and_ignores_targets(catalog_cohort):
    masks, users = catalog_cohort
    extra = pd.concat([masks, masks.assign(split="val"), masks.assign(mask_id="leave_one")])
    actual = stage.select_test_cohort(extra, users, 7)
    changed = extra.sample(frac=1, random_state=3).assign(target_items=[[4]] * len(extra))
    repeated = stage.select_test_cohort(changed, users.sample(frac=1, random_state=5), 7)
    pd.testing.assert_frame_equal(actual[stage.KEYS], repeated[stage.KEYS])
    assert actual["val_role"].value_counts().to_dict() == {"tuning": 3, "calibration": 2, "selection": 2}
    assert len(stage.select_test_cohort(extra, users, 0)) == 17
    with pytest.raises(ValueError, match="exactly one focal test order"):
        stage.select_test_cohort(masks.iloc[1:], users, 7)


@pytest.fixture
def paired_slates(catalog_cohort):
    masks, users = catalog_cohort
    focal = stage.select_test_cohort(masks, users, 7)
    base = pd.concat([
        masks[stage.KEYS].assign(
            method=m, level=level,
            slate=[{"Pop": [3, 4, 2], "BCT": [1, 4, 2]}.get(m, [1, 2, 4])] * len(masks),
            latency_ms=3.0,
        )
        for m, level in stage.BASE_LEVELS.items() if m not in stage.L4_ADDITIONS
    ], ignore_index=True)
    # Remove an order outside the focal sample and add an out-of-scope mask row.
    extra_uid = next(u for u in users["user_id"] if u not in set(focal["user_id"]))
    base = pd.concat([base.loc[base["user_id"].ne(extra_uid)], base.iloc[:1].assign(mask_id="leave_one")])
    l5 = pd.concat([
        focal[stage.KEYS].assign(
            method=m, level="L5", slate=[[1, 3]] * len(focal), latency_ms=4.0,
            raw_valid_count=1, invalid_or_dup_count=int(m == "LLM-Rerank"), fallback_slots=1,
        )
        for m in stage.METHODS
    ], ignore_index=True)
    l5 = l5.assign(dataset="instacart", checkpoint="synthetic", seed=13, pool_id="main_N200", k=2, forward_passes=1)
    return base, l5, focal


def _evaluate(base, l5, focal, **kwargs):
    return stage.evaluate_paired(
        base, l5, focal, {0: 0, 1: 7, 2: 7, 3: 9, 4: 5},
        {user: {1: 3} for user in focal["user_id"]}, SimpleNamespace(high_pop_mask=np.zeros(5, dtype=bool)),
        base_tag=kwargs.get("base_tag", "phase2"), methods=stage.METHODS, k=2, n_bootstrap=50,
    )


@pytest.mark.parametrize("run_tag", ["", "qwen1p5b_full"])
def test_paired_table_audits_and_receipt(paired_slates, tmp_path, monkeypatch, capsys, run_tag):
    base, l5, focal = paired_slates
    args = SimpleNamespace(dataset="instacart", pool_tag="main_N200", seed=13, k=2,
                           max_test_orders=len(focal), methods=stage.METHODS, run_tag=run_tag)
    monkeypatch.setattr(stage, "PROJECT_ROOT", tmp_path)
    slate, table_path, summary_path, baseline = stage._paths(args)
    stage.save_slates(l5, slate)
    table, summary = _evaluate(base, stage.load_slates(slate), focal)
    suffix = f"_{run_tag}" if run_tag else ""
    assert slate.name == f"slates_l5_{run_tag or 'stage'}_main_N200_seed13_n7.parquet"
    assert table_path.name == f"table5_l5_pilot7{suffix}_instacart.csv"
    assert summary_path.name == f"l5_stage_summary{suffix}_instacart.json"
    assert len(table) == 15
    assert table["n_orders"].eq(7).all()
    assert table.set_index("method").loc["LLM-Rerank", "p95_latency_ms"] == 4
    assert summary["n_users"] == summary["n_test_orders"] == 7
    assert summary["methods"]["Pop"]["recall"]["mean"] == pytest.approx(1 / 3)
    assert summary["methods"]["BCT"]["catcov"]["mean"] == 0.5
    metrics = summary["methods"]["LLM-Rerank"]
    assert metrics["recall"]["mean"] == pytest.approx(2 / 3)
    assert metrics["catcov"]["ci_low"] == metrics["catcov"]["ci_high"] == 1
    assert metrics["repeat_recall"]["mean"] == 1
    assert metrics["explore_recall"]["mean"] == 0.5
    assert summary["latency"]["LLM-Rerank"]["p50_ms"] == summary["latency"]["LLM-Rerank"]["p95_ms"] == 4
    assert summary["l5_audit"]["LLM-Rerank"]["invalid_or_dup_rate"] == 0.5
    assert summary["l5_audit"]["LLM-Cat->Item"]["fallback_rate"] == 0.5
    assert summary["spearman"]["all"]["n_methods"] == 15
    assert summary["spearman"]["no_pop"]["n_methods"] == 14
    for result in summary["spearman"].values():
        assert result["n_valid_bootstrap"] == 50
        assert -1 <= result["ci_low"] <= result["spearman_rho"] <= result["ci_high"] <= 1
    assert all(check["passed"] for check in summary["diagnostics"].values())

    summary.update(dataset=args.dataset, pool_tag=args.pool_tag, seed=args.seed, k=args.k,
                   max_test_orders=args.max_test_orders, full_test_orders=17, base_tag="phase2", slurm_job_id="123")
    # Historical 7B receipts have no run_tag key.
    if run_tag:
        summary["run_tag"] = run_tag
    table_path.parent.mkdir(parents=True)
    table.to_csv(table_path, index=False)
    stage._write_json(summary_path, summary)
    assert stage._verify_outputs(args, job_id="123") == json.loads(summary_path.read_text())
    with pytest.raises(ValueError, match="does not match this job"):
        stage._verify_outputs(args, job_id="outdated")
    monkeypatch.setenv("EXPCTL_SLURM_JOB_ID", "123")
    argv = ["09_run_l5_stage.py", "--verify-only", "--dataset", "instacart", "--k", "2",
            "--max-test-orders", "7", "--run-tag", run_tag, "--cat-train-examples", "0",
            "--sid-align-examples", "0", "--sid-sft-examples", "0"]
    monkeypatch.setattr(sys, "argv", argv)
    stage.main()
    assert json.loads(capsys.readouterr().out) == summary
    if run_tag:
        legacy_args = SimpleNamespace(**{**vars(args), "run_tag": ""})
        *legacy, legacy_baseline = stage._paths(legacy_args)
        assert legacy_baseline == baseline
        assert all(not path.exists() for path in legacy)
        stage._write_json(summary_path, {**summary, "run_tag": ""})
        with pytest.raises(ValueError, match="does not match this job"):
            stage.main()


@pytest.mark.parametrize("tag", ["../pilot", "white space", "stage"])
def test_cli_rejects_invalid_or_colliding_run_tags(tag, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["09_run_l5_stage.py", "--dataset", "instacart", "--verify-only",
                                    "--run-tag", tag])
    with pytest.raises(SystemExit, match="2"):
        stage.main()
    assert "run-tag" in capsys.readouterr().err


@pytest.mark.parametrize("method", stage.METHODS[1:])
def test_adapter_provenance_rejects_changed_training_config(method, tmp_path, monkeypatch):
    is_cat = method == stage.METHODS[1]
    args = SimpleNamespace(
        run_tag="qwen1p5b_full", model_dir=Path("data/models/Qwen2.5-1.5B-Instruct"), seed=13, k=10,
        epochs=3, train_batch_size=16, grad_accum_steps=1, learning_rate=1e-4, include_history_counts=True,
        cat_train_examples=0, sid_align_examples=0, sid_align_epochs=2, sid_sft_examples=0,
        force_retrain=False, infer_batch_size=8,
    )
    checkpoint = stage._adapter_path(tmp_path, method, args)
    prefix = "llm_cat_item" if is_cat else "llm_sid_gen"
    assert checkpoint.name == f"{prefix}_qwen1p5b_full_seed13"
    legacy = stage._adapter_path(tmp_path, method, SimpleNamespace(**{**vars(args), "run_tag": ""}))
    assert legacy.name == f"{prefix}_seed13"
    cls = stage.cat.LLMCatItemRecommender if is_cat else stage.sid.LLMSIDGenRecommender
    rec = SimpleNamespace(config=SimpleNamespace(batch_size=1))
    monkeypatch.setattr(cls, "load", lambda *a, **kw: rec)
    checkpoint.mkdir()
    config = stage._adapter_config(method, args)
    expected = dict(seed=13, epochs=3, train_batch_size=16, gradient_accumulation_steps=1,
                    learning_rate=1e-4, include_history_counts=True)
    expected.update(dict(max_train_examples=0, max_target_categories=10) if is_cat else
                    dict(alignment_examples=0, alignment_epochs=2, sft_examples=0,
                         max_target_sids=10, max_new_tokens=128))
    assert config == expected
    stage._write_json(checkpoint / "l5_training.json",
                      {"config": config, "model_path": str(stage.PROJECT_ROOT / args.model_dir)})
    loaded, name, training = stage._adapter(method, None, None, None, None, args, tmp_path)
    assert loaded is rec and name == checkpoint.name and training["reused"]
    assert loaded.config.batch_size == args.infer_batch_size
    changes = {"epochs": 4, "train_batch_size": 8, "grad_accum_steps": 2, "learning_rate": 2e-4,
               "include_history_counts": False, "model_dir": Path("data/models/Qwen2.5-7B-Instruct")}
    changes.update({"cat_train_examples": 1} if is_cat else
                   {"sid_align_epochs": 1, "sid_align_examples": 1, "sid_sft_examples": 1})
    for key, value in changes.items():
        changed = SimpleNamespace(**{**vars(args), key: value})
        with pytest.raises(ValueError, match="Training config differs"):
            stage._adapter(method, None, None, None, None, changed, tmp_path)
    assert not legacy.exists()


def test_slurm_dry_run_preserves_methods_resources_and_full_instacart_cap(tmp_path):
    model = tmp_path / "Qwen local"
    model.mkdir()
    (model / "DOWNLOAD_MANIFEST.json").write_text("{}")
    result = subprocess.run([
        "bash", str(ROOT / "scripts/slurm/submit_phase3_l5_expctl.sh"), "--dataset", "instacart",
        "--max-test-orders", "0", "--run-tag", "-full", "--model-dir", str(model),
        "--mem", "48G", "--time", "1-02:00:00", "--methods", "LLM-Cat->Item", "LLM-SID-Gen",
        "--force-retrain", "--skip-local-tests", "--dry-run",
    ], capture_output=True, text=True, check=True)
    assert f"PASS: model download manifest {model}/DOWNLOAD_MANIFEST.json" in result.stderr
    assert f"export PYTHONPATH={ROOT}/src" in result.stderr
    assert "--run-tag=-full --methods LLM-Cat-\\>Item LLM-SID-Gen" in result.stderr
    for value in ["#SBATCH --mem=48G", "#SBATCH --time=1-02:00:00", "MAX_TEST_ORDERS=0",
                  "RUN_TAG=-full", "FORCE_RETRAIN=1"]:
        assert value in result.stdout


def test_l4_expansion_is_paired_when_available(paired_slates):
    base, l5, focal = paired_slates
    additions = [focal[stage.KEYS].assign(method=m, level="L4", slate=[[1, 2]] * len(focal), latency_ms=2.0)
                 for m in sorted(stage.L4_ADDITIONS)]
    table, _ = _evaluate(pd.concat([base, *additions], ignore_index=True), l5, focal, base_tag="phase3_l4")
    assert set(table["method"]) == set(stage.BASE_LEVELS) | set(stage.METHODS)


@pytest.mark.parametrize(("bad_slate", "reason"), [([0, 1], "Appendix"), ([1, 99], "Appendix"),
                                                   ([1, 1], "Appendix"), ([1], "length")])
def test_invalid_l5_slates_fail_before_scoring(paired_slates, bad_slate, reason):
    base, l5, focal = paired_slates
    l5.at[0, "slate"] = bad_slate
    with pytest.raises(ValueError, match=reason):
        _evaluate(base, l5, focal)


def test_missing_or_duplicate_baseline_orders_are_not_silently_dropped(paired_slates):
    base, l5, focal = paired_slates
    key = base["user_id"].eq(focal.iloc[0]["user_id"]) & base["mask_id"].eq(stage.MASK) & base["method"].eq("BCT")
    for amended in (base.loc[~key], pd.concat([base, base.loc[key]])):
        with pytest.raises(ValueError, match="exactly one slate per focal"):
            _evaluate(amended, l5, focal)


def test_tuning_early_stop_restores_best_adapter(monkeypatch):
    class FakeTrainer:
        def __init__(self, *, model, callbacks, train_dataset, eval_dataset, args, **kwargs):
            self.model, self.callback = model, callbacks[0]
            assert args.eval_strategy == "epoch"
            assert train_dataset == ["train"] and eval_dataset == ["tuning"]

        def train(self):
            for epoch, loss in enumerate((3.0, 1.0, 2.0, 0.5), start=1):
                with stage.torch.no_grad():
                    self.model.weight.fill_(epoch)
                control = SimpleNamespace(should_training_stop=False)
                self.callback.on_evaluate(None, SimpleNamespace(epoch=epoch), control, {"eval_loss": loss}, self.model)
                if control.should_training_stop:
                    break
            assert epoch == 3

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        Trainer=FakeTrainer, TrainerCallback=object, TrainingArguments=SimpleNamespace,
    ))
    monkeypatch.setattr(stage.cat, "_make_dataset", lambda tokenizer, examples, limit, encoder: examples)
    model = stage.torch.nn.Linear(1, 1, bias=False)
    model.config = SimpleNamespace(use_cache=True)
    rec = SimpleNamespace(model=model, tokenizer=None, config=stage.cat.LLMCatItemConfig(epochs=4, bf16=False))
    log = stage._fit_tuning_stage(rec, ["train"], ["tuning"], None)
    assert model.weight.item() == 2
    assert model.config.use_cache and not model.training
    assert log == {"best_tuning_loss": 1.0, "best_epoch": 2.0, "n_tuning_examples": 1, "n_train_examples": 1}
