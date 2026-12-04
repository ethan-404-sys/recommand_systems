"""Offline CovRL contracts; no downloaded models, CUDA jobs, or real artifacts."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from slate_basket.models.l5_llm.llm_cat_item import _adapter
from slate_basket.models.l5_llm.llm_covrl import (
    LLMCovRLRecommender, build_rollout_baskets, covered_categories_count, group_advantages,
)
from slate_basket.models.l5_llm.llm_sid_gen import LLMSIDGenConfig, LLMSIDGenRecommender


def test_reward_counts_distinct_target_categories_regardless_of_order_or_exact_item_hits():
    categories = {0: 7, 1: 8, 2: 7, 3: 8, 4: 9}
    assert covered_categories_count([2, 2, 3, 4], [1, 0, 0], categories) == 2
    assert covered_categories_count([4, 3, 2, 2], [0, 1], categories) == 2
    assert covered_categories_count([4, 4], [0, 1], categories) == 0


def test_zero_variance_advantages_are_exactly_zero():
    assert torch.equal(group_advantages([3, 3, 3, 3]), torch.zeros(4))
    nonzero = group_advantages([0, 2, 0, 2])
    assert nonzero.isfinite().all() and nonzero.mean() == 0
    assert nonzero.tolist() == pytest.approx([-1, 1, -1, 1])


@pytest.fixture
def order_data():
    orders = pd.DataFrame([
        ("train", "a", "early", 1, [8]), ("train", "a", "rollout", 2, [0, 1, 2, 3]),
        ("train", "a", "later", 3, [12]), ("train", "a", "later-again", 4, [12]),
        ("val", "a", "a-val", 5, [2, 14]), ("test", "a", "a-test", 6, [0, 13]),
        ("val", "b", "b-val", 8, [1, 10]), ("val", "c", "c-val", 1, [3, 11]),
        *(("train", "b", f"b-{i}", i, [i]) for i in range(1, 8)),
    ], columns=["split", "user_id", "order_id", "order_seq", "items"])
    masks = pd.DataFrame([
        ("a", "a-val", "val", "half_basket_main", [2], [14]),
        ("a", "a-val", "val", "leave_one", [2], [13]),
        ("a", "a-test", "test", "half_basket_main", [0], [13]),
        ("b", "b-val", "val", "half_basket_main", [1], [10]),
        ("c", "c-val", "val", "half_basket_main", [3], [11]),
    ], columns=["user_id", "order_id", "split", "mask_id", "observed_items", "target_items"])
    users = pd.DataFrame({"user_id": ["a", "b", "c"], "val_role": ["tuning", "calibration", "selection"]})
    return orders, masks, users


def test_training_only_pool_history_and_tuning_role(order_data):
    orders, masks, users = order_data
    opts = dict(k=2, pool_size=6, seed=13)
    rollout, tuning = build_rollout_baskets(orders, masks, users, range(15), **opts)
    assert [b.order_id for b in rollout] == ["rollout"]
    b = rollout[0]
    assert b.history == {8: 1} and set(b.target) <= set(b.pool)
    assert set(b.pool).isdisjoint({10, 11, 12, 13, 14} | set(b.observed))
    assert len(b.pool) == len(set(b.pool)) == 6
    assert [b.order_id for b in tuning] == ["a-val"]
    assert tuning[0].history[12] == 2 and 14 not in tuning[0].pool
    assert set(tuning[0].observed).isdisjoint(tuning[0].pool)
    changed_orders = orders.loc[orders["split"].eq("train")].sample(frac=1, random_state=3)
    changed_masks = masks.loc[masks["order_id"].eq("a-val") & masks["mask_id"].eq("half_basket_main")]
    assert (rollout, tuning) == build_rollout_baskets(changed_orders, changed_masks, users, range(15), **opts)
    with pytest.raises(ValueError, match="tuning"):
        build_rollout_baskets(orders, masks.loc[~masks["user_id"].eq("a")], users, range(15), **opts)


def test_default_pool_is_exact_n200(order_data):
    orders, masks, users = order_data
    more_train = pd.DataFrame({"split": "train", "user_id": "b", "order_seq": range(20, 250),
                               "order_id": [f"train-{i}" for i in range(20, 250)],
                               "items": [[i] for i in range(20, 250)]})
    rollout, tuning = build_rollout_baskets(pd.concat([orders, more_train]), masks, users, range(250))
    for basket in [*rollout, *tuning]:
        assert len(basket.pool) == len(set(basket.pool)) == 200
        assert set(basket.pool).isdisjoint(basket.observed)
    assert set(rollout[0].pool).isdisjoint({10, 11, 12, 13, 14})


class TinyTokenizer:
    pad_token_id, eos_token_id = 0, 1
    padding_side = "right"

    def __init__(self):
        self.special = {}

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [i for piece in re.findall(r"<s[0-3]_\d+>|.", text, re.S)
                for i in ([self.special[piece]] if piece in self.special else
                          [2 if c == " " else 3 + (ord(c) % 60) for c in piece])]

    def add_tokens(self, tokens, special_tokens):
        assert special_tokens and not self.special
        self.special = {s: 64 + i for i, s in enumerate(tokens)}
        return len(tokens)

    def convert_tokens_to_ids(self, tokens):
        return [self.special[t] for t in tokens]


def tiny_model():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9)
        return Qwen2ForCausalLM(Qwen2Config(
            vocab_size=128, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=96,
            pad_token_id=0, eos_token_id=1, bos_token_id=1,
        ))


@pytest.fixture
def one_torch_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.mark.parametrize("top_p", [1.0, 0.9])
def test_tiny_grpo_round_trip_freezes_initial_sft_reference(tmp_path, order_data, one_torch_thread, top_p):
    items = pd.DataFrame({"item_idx": range(15), "category_id": range(15),
                          "product_name": [f"item{i}" for i in range(15)],
                          "category_name": [f"cat{i}" for i in range(15)]})
    sids = {i: (i // 5, i % 5, 0, i) for i in range(15)}
    cfg = LLMSIDGenConfig(bf16=False, use_item_text=False, max_seq_length=64,
                          max_new_tokens=12, r=2, include_history_counts=True)
    sft = LLMSIDGenRecommender(items, sids, cfg, model=tiny_model(), tokenizer=TinyTokenizer())
    sid_ids = sft._prepare_vocabulary()
    sft.model = _adapter(sft.model, cfg, token_indices=sid_ids, adapt_head=True)
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(10)
        for name, parameter in sft.model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(std=0.04)
            if "trainable_tokens_delta" in name:
                parameter.add_(0.05)
    parent = tmp_path / "initial_sft"
    sft.save(parent)
    rec = LLMCovRLRecommender.from_sft(parent, items, sids, model=tiny_model(), tokenizer=TinyTokenizer(),
                                       num_generations=12, top_p=top_p, learning_rate=0.02, epochs=2)
    assert rec.config.include_history_counts
    assert any("trainable_tokens_delta" in name for name, p in rec.model.named_parameters() if p.requires_grad)
    train, _ = build_rollout_baskets(*order_data, sids, k=2, pool_size=6)
    basket = train[0]
    torch.manual_seed(11)
    rollout = rec._sample_group(basket, 2)
    for slate in rollout.slates:
        assert len(slate) == len(set(slate)) == 2
        assert set(slate) <= set(basket.pool) - set(basket.observed)
    with torch.no_grad():
        initial = rec._logprobs(rollout)
        with rec.model.disable_adapter():
            raw = rec._logprobs(rollout)
    assert initial.isfinite().all() and not torch.allclose(raw, initial)
    torch.testing.assert_close(rollout.old_logprobs, initial, atol=1e-6, rtol=1e-6)

    reference_calls = []
    actual_reference = rec._reference_logprobs

    def check_reference(current_rollout, params, snapshot):
        with torch.no_grad():
            before = rec._logprobs(current_rollout)
            reference = actual_reference(current_rollout, params, snapshot)
            assert torch.equal(before, rec._logprobs(current_rollout))
            expected = sft.model.eval()(input_ids=current_rollout.ids, use_cache=False).logits
            length = current_rollout.allowed.shape[1]
            legal = expected[:, -length - 1:-1].gather(-1, current_rollout.allowed.clamp_min(0))
            legal = (legal / rec.config.temperature).masked_fill(current_rollout.allowed.lt(0), -torch.inf)
            expected = legal.log_softmax(-1).gather(-1, current_rollout.selected[..., None]).squeeze(-1)
            assert reference.allclose(expected, atol=1e-6)
            reference_calls.append(not reference.allclose(before, atol=1e-6))
            return reference

    rec._reference_logprobs = check_reference
    log = rec.fit(*order_data, k=2, pool_size=6)
    assert log["n_train"] == log["n_tuning"] == 1 and log["val_role"] == "tuning"
    assert all(epoch["updates"] == 2 for epoch in log["epochs"])
    assert log["best_epoch"] == 1  # Both tuning epochs tie; keep the earlier one.
    assert reference_calls == [False, True]
    assert not rec._logprobs(rollout).allclose(initial)
    out = tmp_path / "covrl"
    rec.save(out)
    meta = json.loads((out / "slate_config.json").read_text())
    assert meta["sft_parent"] == str(parent) and meta["sid_token_ids"] == sid_ids
    assert meta["sid_vocabulary"] == sft.sid_vocabulary and meta["config"]["include_history_counts"]
    loaded = LLMCovRLRecommender.load(out, items, sids, model=tiny_model(), tokenizer=TinyTokenizer())
    assert loaded._logprobs(rollout).allclose(rec._logprobs(rollout))
    inputs = [basket.history, {6: 3}], [basket.observed, [1]], [basket.pool, [4, 6, 7]], [[0.] * 6, [0.] * 3]
    slates, audits = loaded.generate_slates_batch(*inputs, k=2)
    assert (slates, audits) == rec.generate_slates_batch(*inputs, k=2)
    for i, (slate, audit) in enumerate(zip(slates, audits, strict=True)):
        assert len(slate) == len(set(slate)) == 2 and set(slate) <= set(inputs[2][i]) - set(inputs[1][i])
        assert audit == {"constrained_generated_count": 2, "fallback_slots": 0}
    if top_p == 1:
        no_signal = LLMCovRLRecommender.from_sft(parent, items, sids, model=tiny_model(), tokenizer=TinyTokenizer())
        zero_log = no_signal.fit(*order_data, k=2, pool_size=2)
        assert zero_log["epochs"][0]["zero_variance_groups"] == 1
        assert zero_log["epochs"][0]["updates"] == 0
        torch.testing.assert_close(no_signal._logprobs(rollout), initial)


@pytest.fixture
def runner(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts" / "10_run_l5_covrl.py"
    spec = importlib.util.spec_from_file_location("covrl_runner", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    return module


def test_runner_persists_full_paired_table_and_read_only_receipt(runner, tmp_path, monkeypatch, capsys):
    stage = runner.stage
    dataset = "complete_journey"
    parent = tmp_path / "llm_sid_gen_sft_seed13"
    sft_path = tmp_path / "step2.parquet"
    proc = tmp_path / "data" / "processed" / dataset
    pools_dir = tmp_path / "data" / "pools" / dataset
    proc.mkdir(parents=True)
    pools_dir.mkdir(parents=True)
    users = pd.DataFrame({"user_id": ["a", "b", "c"], "val_role": ["tuning", "calibration", "selection"]})
    focal_masks = users[["user_id"]].assign(order_id=["test-a", "test-b", "test-c"], split="test",
                                             mask_id=stage.MASK, observed_items=[[0]] * 3,
                                             target_items=[[1, 2]] * 3, n_target=2)
    val_masks = focal_masks.assign(split="val", order_id=["val-a", "val-b", "val-c"])
    items = pd.DataFrame({"item_idx": range(16), "category_id": range(16)})
    users.to_parquet(proc / "users.parquet")
    items.to_parquet(proc / "items.parquet")
    pd.concat([focal_masks, val_masks]).to_parquet(proc / "masks.parquet")
    pd.concat([val_masks, focal_masks, val_masks.assign(split="train", order_id=["tr-a", "tr-b", "tr-c"])])[
        ["user_id", "order_id", "split"]].assign(items=[[0, 1]] * 9, order_seq=[2] * 3 + [3] * 3 + [1] * 3).to_parquet(
            proc / "orders.parquet")
    focal_masks[stage.KEYS].assign(pool_id="main_N200", candidate_pool=[list(range(1, 16))] * 3).to_parquet(
        pools_dir / "pools_main_N200.parquet")

    def slates(method, level, output):
        return focal_masks[stage.KEYS].assign(dataset=dataset, method=method, level=level, checkpoint=parent.name,
                                              seed=13, pool_id="main_N200", k=10, slate=[output] * 3,
                                              latency_ms=4.0, forward_passes=10, raw_valid_count=10,
                                              invalid_or_dup_count=0, fallback_slots=0)

    full_baseline = pd.concat([slates(m, level, list(range(2, 12))) for m, level in stage.BASE_LEVELS.items()])
    runner.save_slates(full_baseline, tmp_path / "outputs" / "slates" / dataset /
                       "slates_phase3_l4_main_N200_seed13.parquet")
    runner.save_slates(pd.concat([slates(m, "L5", list(range(3, 13))) for m in stage.METHODS]), sft_path)

    class FakeRecommender:
        sft_parent = str(parent)
        item_to_category = items.set_index("item_idx")["category_id"].to_dict()

        def fit(self, train, tuning, users, *, k):
            assert k == 10 and set(train["split"]) == {"train"}
            assert tuning["user_id"].tolist() == ["a"] and set(tuning["split"]) == {"val"}
            return {"val_role": "tuning", "epochs": [{"updates": 2}]}

        def save(self, path):
            path.mkdir()
            (path / "slate_config.json").write_text(json.dumps({"sft_parent": self.sft_parent}))
            (path / "adapter_config.json").write_text("{}")
            (path / "adapter_model.safetensors").write_bytes(b"offline fixture")

        def generate_slates_batch(self, histories, observed, pools, scores, k):
            assert all(h == {0: 2, 1: 2} for h in histories)
            assert all(list(o) == [0] for o in observed) and all(list(p) == list(range(1, 16)) for p in pools)
            return [list(range(1, 11)), list(range(1, 11)), list(range(3, 13))], [
                {"constrained_generated_count": k, "fallback_slots": 0}] * len(histories)

    monkeypatch.setattr(runner.LLMCovRLRecommender, "from_sft", lambda *a, **kw: FakeRecommender())
    monkeypatch.setattr(runner, "load_semantic_ids", lambda path: (dict.fromkeys(range(16)), {}))
    monkeypatch.setattr(stage, "load_category_names", lambda *a: {})
    monkeypatch.setattr(runner, "load_training_statistics", lambda path: SimpleNamespace(high_pop_mask=np.zeros(16, bool)))
    monkeypatch.setattr(runner.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(runner.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setenv("SLURM_JOB_ID", "test-job")
    argv = ["--dataset", dataset, "--run-tag", "offline", "--sft-checkpoint", str(parent), "--l5-sft-slates", str(sft_path)]
    runner.main(argv)
    capsys.readouterr()
    args = SimpleNamespace(dataset=dataset, run_tag="offline", pool_tag="main_N200", seed=13, max_test_orders=0)
    slate_path, table_path, summary_path, checkpoint = runner.paths(args)
    assert slate_path.name == "slates_l5_covrl_offline_main_N200_seed13.parquet"
    assert table_path.name == "table5_l5_covrl_stage_offline_complete_journey.csv"
    table = pd.read_csv(table_path)
    # The 18 pre-existing comparators and the added method total 19, not 18.
    assert len(table) == 19 and len(table[table["method"].ne(runner.METHOD)]) == 18
    receipt_files = (slate_path, table_path, summary_path, checkpoint / "slate_config.json")
    mtime = [path.stat().st_mtime_ns for path in receipt_files]

    def gpu_must_not_run(*args, **kwargs):
        pytest.fail("verify-only touched GPU code")

    monkeypatch.setattr(runner.torch.cuda, "is_available", gpu_must_not_run)
    monkeypatch.setenv("EXPCTL_SLURM_JOB_ID", "test-job")
    runner.main([*argv, "--verify-only"])
    summary = json.loads(capsys.readouterr().out)
    assert [path.stat().st_mtime_ns for path in receipt_files] == mtime
    assert summary["n_bootstrap"] == 2000 and len(summary["diagnostics"]) == 19
    assert all(v["passed"] and v["n_slates"] == 3 for v in summary["diagnostics"].values())
    assert summary["l5_audit"][runner.METHOD]["raw_valid_count"] == 30
    assert summary["latency"][runner.METHOD]["p50_ms"] > 0
    for metric in ("recall", "catcov"):
        contrast = summary["paired_contrasts"][runner.CONTRAST][metric]
        assert contrast["mean"] == pytest.approx(2 / 3) and contrast["n_users"] == 3
        assert contrast["ci_low"] == 0 and contrast["ci_high"] == 1

    monkeypatch.setenv("EXPCTL_SLURM_JOB_ID", "wrong-job")
    with pytest.raises(ValueError, match="job, cohort"):
        runner.main([*argv, "--verify-only"])
    monkeypatch.setenv("EXPCTL_SLURM_JOB_ID", "test-job")
    altered = runner.load_slates(slate_path)
    altered.at[0, "slate"] = np.arange(9, 19)
    runner.save_slates(altered, slate_path)
    with pytest.raises(ValueError, match="frozen cohort diagnostics"):
        runner.main([*argv, "--verify-only"])
