"""Step 4 contracts: CPU fixtures, real parquet receipts, and tiny Qwen KV parity."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("step4_ablations_test", ROOT / "scripts/12_run_l5_ablations.py")
ab = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ab)
step = ab.common

from slate_basket.evaluation.slate_store import load_slates, save_slates
from slate_basket.models.l5_llm import llm_cat_item as cat, llm_rerank as rerank, llm_sid_gen as sid


def write_parquet(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    monkeypatch.setattr(step, "ROOT", tmp_path)
    _, args = step.parse_args(["--dataset", "complete_journey", "--run-tag", "triple", "--methods",
                               "LLM-Rerank", "--num-shards", "3", "--same-job-shards", "--merge-shards"])
    users = pd.DataFrame({"user_id": [f"u{i}" for i in reversed(range(7))],
                          "val_role": ["tuning", "selection", "calibration", "tuning",
                                       "calibration", "selection", "tuning"]})
    masks = users[["user_id"]].assign(
        split="test", mask_id=step.MASK, order_id=[f"test-{u}" for u in users["user_id"]],
        observed_items=[[0]] * len(users), target_items=[[1, 13]] * len(users), n_target=2,
    )
    val = masks.assign(split="val", order_id=[f"val-{u}" for u in users["user_id"]], target_items=[[3, 5]] * 7)
    pool = masks[step.KEYS].assign(candidate_pool=[list(range(1, 15))] * 7, pool_id=args.pool_tag)
    orders = pd.concat([
        masks[["user_id"]].assign(split=split, order_id=[f"{split}-{u}" for u in users["user_id"]],
                                  order_seq=idx, items=[items + [1] if split == "val" and int(u[1:]) % 2 else items
                                                        for u in users["user_id"]])
        for idx, (split, items) in enumerate([("train", [0, 1, 2]), ("val", [0, 5]), ("test", [0, 1, 13])])
    ], ignore_index=True)
    items = pd.DataFrame({"item_idx": range(15), "product_name": [f"SKU_{i}" for i in range(15)],
                          "category_id": [i % 3 for i in range(15)]})
    proc = step.proc_dir(args)
    write_parquet(users, proc / "users.parquet")
    write_parquet(pd.concat([masks, val], ignore_index=True), proc / "masks.parquet")
    write_parquet(items, proc / "items.parquet")
    write_parquet(orders, proc / "orders.parquet")
    np.savez(proc / "train_stats.npz", high_pop_mask=np.array([i <= 5 for i in range(15)]))
    write_parquet(pool, tmp_path / f"data/pools/{args.dataset}/pools_{args.pool_tag}.parquet")
    base = pd.concat([
        masks[step.KEYS].assign(
            method=method, level=level, dataset=args.dataset, pool_id=args.pool_tag, seed=args.seed,
            checkpoint="frozen", k=step.K, slate=[list(range(2, 12))] * 7, latency_ms=2.0, forward_passes=1,
        )
        for method, level in step.BASE_LEVELS.items()
    ], ignore_index=True)
    write_parquet(pd.concat([base, base.assign(mask_id="leave_one")], ignore_index=True), step.baseline_path(args))
    sids = {i: (i, 0, 0, i) for i in range(len(items))}
    return args, masks, users, items, sids


class DeterministicModel:
    def generate_slates_batch(self, histories, observed, pools, scores, k):
        slates = [pool[:k] if h[1] == 1 else pool[-k:] for h, pool in zip(histories, pools, strict=True)]
        return slates, [{"raw_valid_count": k, "fallback_slots": 0} for _ in slates]


@pytest.mark.parametrize("method", step.METHODS)
def test_native_method_batch_audits_are_normalized(method):
    def regular(histories, observed, pools, scores, k):
        assert method != "LLM-Cat->Item", "Cat convenience API discards audit data"
        row = {"fallback_slots": 2}
        row["constrained_generated_count" if method.startswith("LLM-SID") else "raw_valid_count"] = k - 2
        return [list(range(k))], [row]

    def cat_audit(histories, observed, pools, scores, k):
        assert method == "LLM-Cat->Item"
        return [list(range(k))], [{"raw_valid_count": k - 2, "invalid_or_dup_count": 0, "fallback_slots": 2}]

    rec = SimpleNamespace(generate_slates_batch=regular, generate_slates_with_audit=cat_audit)
    slates, counts = step.normal_generator(method, rec)([{}], [[]], [list(range(10))], [[]], ["order"])
    assert slates == [list(range(10))]
    assert counts == [dict(zip(step.AUDIT, (8, 0, 0, 2)))]


def fake_inputs(args, focal, history, items):
    assert all(5 in h and 13 not in h for h in history.values()), "history crossed its target split"
    return [history[u] for u in focal["user_id"]], list(focal["observed_items"]), [
        list(p) for p in focal["candidate_pool"]
    ], [np.zeros(len(p)) for p in focal["candidate_pool"]]


def prepare_shards(args, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "501")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(step, "model_inputs", fake_inputs)
    monkeypatch.setattr(step, "load_recommender", lambda *a: DeterministicModel())
    for idx in reversed(range(args.num_shards)):
        args.shard_idx = idx
        step.run_shard(args, "501")


def test_three_shards_equal_single_shard_and_full_table(corpus, monkeypatch):
    args, _, _, _, _ = corpus
    prepare_shards(args, monkeypatch)
    focal, _ = step.eligible_cohort(args)
    assert focal["user_id"].tolist() == [f"u{i}" for i in range(7)]
    assert step.shard_slice(focal, 3, 1)["user_id"].tolist() == ["u1", "u4"]
    three = step.merge_shards(args, focal, job_id="501")
    single = SimpleNamespace(**{**vars(args), "num_shards": 1, "run_tag": "single"})
    prepare_shards(single, monkeypatch)
    whole = step.merge_shards(single, focal, job_id="501")
    parity = [*step.KEYS, "method", "slate", *step.AUDIT]
    pd.testing.assert_frame_equal(three[parity], whole[parity])
    assert list(three["slate"].iloc[0]) != list(three["slate"].iloc[1])
    with pytest.raises(FileExistsError):
        step.run_shard(single, "501")
    step.run_merge(args, "501")
    step.run_merge(single, "501")
    table_columns = ["method", "recall", "catcov", "recall_ci_low", "delta_recall_ci_high"]
    pd.testing.assert_frame_equal(*(pd.read_csv(step.paths(a)[1])[table_columns] for a in (args, single)))
    report = step.verify_outputs(args, job_id="501")
    assert report["n_bootstrap"] == 2000 and report["n_eligible_users"] == 7
    assert len(report["methods"]) == 16 and all(c["passed"] for c in report["diagnostics"].values())
    assert (report["paired_deltas"]["LLM-Rerank"]["recall"]["ci_low"] == 0.5)


@pytest.mark.parametrize("failure", ["missing", "duplicate_file", "overlap", "duplicate_row", "wrong_job"])
def test_merge_rejects_missing_duplicate_or_foreign_shards(corpus, monkeypatch, failure):
    args, _, _, _, _ = corpus
    prepare_shards(args, monkeypatch)
    focal, _ = step.eligible_cohort(args)
    a, b = (step.shard_path(args, i) for i in [0, 1])
    if failure == "missing":
        b.unlink()
    elif failure == "duplicate_file":
        save_slates(load_slates(a), b.with_name("shard_3_of_3.parquet"))
    elif failure == "overlap":
        # Lie about the shard index; overlap must still fail on focal keys.
        save_slates(load_slates(a).iloc[:2].assign(shard_idx=1), b)
    elif failure == "wrong_job":
        save_slates(load_slates(b).assign(shard_job_id="500"), b)
    else:
        rows = load_slates(b)
        save_slates(pd.concat([rows, rows.iloc[:1]], ignore_index=True), b)
    with pytest.raises(ValueError, match="shard|focal orders"):
        step.merge_shards(args, focal, job_id="501")


def test_table5_verify_only_is_read_only_and_rejects_stale_receipt(corpus, monkeypatch, capsys):
    args, *_ = corpus
    prepare_shards(args, monkeypatch)
    step.run_merge(args, "501")
    monkeypatch.delenv("SLURM_JOB_ID")
    monkeypatch.setenv("EXPCTL_SLURM_JOB_ID", "501")
    options = ["--dataset", args.dataset, "--run-tag", args.run_tag, "--num-shards", "3",
               "--same-job-shards", "--methods", "LLM-Rerank", "--verify-only"]
    monkeypatch.setattr(step, "run_merge", lambda *_: pytest.fail("verification tried to merge"))
    capsys.readouterr()
    step.main(options)
    assert json.loads(capsys.readouterr().out)["slurm_job_id"] == "501"
    monkeypatch.setenv("EXPCTL_SLURM_JOB_ID", "500")
    with pytest.raises(ValueError, match="Receipt job"):
        step.main(options)
    monkeypatch.setenv("EXPCTL_SLURM_JOB_ID", "501")
    summary_path = step.paths(args)[2]
    report = json.loads(summary_path.read_text())
    report["diagnostics"]["BCT"]["obs_leak_violations"] = 1
    summary_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Appendix C.1"):
        step.main(options)


@pytest.mark.parametrize("variant", ab.TRAINED)
def test_training_ablation_changes_only_one_factor_and_never_uses_test(corpus, monkeypatch, variant):
    args, _, users, items, sids = corpus
    reference = sid.LLMSIDGenConfig(include_history_counts=True, alignment_examples=4, sft_examples=5)
    train, val, tuning = ab.training_rows(args, users)
    assert set(train["split"]) == {"train"}
    assert set(val["user_id"]) == set(tuning["user_id"])
    assert set(val["split"]) == {"val"} and set(tuning["val_role"]) == {"tuning"}
    calls = []

    def vocabulary(self):
        self.model = SimpleNamespace(config=SimpleNamespace(tie_word_embeddings=True))
        return [1, 2, 3, 4]

    def alignment(model, tokenizer, cfg, dataset, *, epochs):
        examples = dataset.examples
        assert any("SKU_" in prompt and "<s0_" in output for prompt, output in examples)
        calls.append("alignment")

    def basket(rec, train_examples, tune_examples, encoder):
        calls.append("basket")
        assert len(train_examples) == 5 and len(tune_examples) == 3
        assert all(("SKU_" in prompt) == (variant != "no_item_text") for prompt, _ in tune_examples)
        assert all("test-" not in prompt and "SKU_13" not in prompt for prompt, _ in tune_examples)
        return {"n_train_examples": len(train_examples), "n_tuning_examples": len(tune_examples),
                "best_tuning_loss": 0.5, "best_epoch": 1}

    def save(rec, path):
        path.mkdir()
        (path / "adapter_model.safetensors").touch()

    monkeypatch.setattr(sid.LLMSIDGenRecommender, "_prepare_vocabulary", vocabulary)
    monkeypatch.setattr(sid.LLMSIDGenRecommender, "save", save)
    monkeypatch.setattr(cat, "_adapter", lambda model, *a, **kw: model)
    monkeypatch.setattr(cat, "_train_stage", alignment)
    monkeypatch.setattr(step.stage(), "_fit_tuning_stage", basket)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    rec, meta = ab.fit_ablation(variant, args, reference, items, {i: f"Cat {i}" for i in range(3)},
                                sids, (train, val, tuning))
    expected = ["alignment", "basket"] if variant == "no_item_text" else ["basket"]
    assert calls == expected
    diff = {name for name, value in asdict(reference).items() if getattr(rec.config, name) != value}
    assert diff == {"device", "model_path", "use_item_text" if variant == "no_item_text" else "use_alignment_stage"}
    assert meta["val_role"] == "tuning" and meta["training_split"] == "train"


def test_cached_no_generated_context_matches_naive_full_qwen_forward(monkeypatch):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(42)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=40, hidden_size=24, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
    )).eval()
    prompt = [4, 5, 6, 7, 8]
    sids = [[3, 7, 19, 37], [3, 7, 19, 34], [8, 7, 19, 37], [5, 7, 19, 37], [2, 9, 14, 30]]
    with torch.inference_mode():
        naive = []
        for item in sids:
            logits = model(input_ids=torch.tensor([prompt + item[:-1]]), use_cache=False).logits[0, -4:]
            naive.append(logits.log_softmax(-1)[torch.arange(4), torch.tensor(item)].sum().item())
    calls = []
    forward = model.forward

    def spy(input_ids, **kwargs):
        calls.append((tuple(input_ids.shape), kwargs.get("past_key_values") is not None))
        return forward(input_ids=input_ids, **kwargs)

    monkeypatch.setattr(model, "forward", spy)
    cached = ab.cached_sid_logprobs(model, prompt, sids, chunk_size=2)
    np.testing.assert_allclose(cached, naive, rtol=0, atol=3e-6)
    assert calls == [((1, 5), False), ((2, 3), True), ((2, 3), True), ((1, 3), True)]


def test_no_generated_context_uses_only_prefix_and_ranks_distinct_unobserved_items(monkeypatch):
    class Tok:
        def encode(self, text, **kwargs):
            return [int(x) for x in text.split()]

    rec = SimpleNamespace(model=object(), tokenizer=Tok(), sids={i: f"{i} 8 9 10" for i in range(16)})
    monkeypatch.setattr(ab, "basket_prompt", lambda rec, h, o: [91] + list(h) + list(o))
    used = []

    def score(model, prompt, tokens, *, chunk_size):
        used.append((prompt, tokens))
        return [t[0] for t in tokens]

    monkeypatch.setattr(ab, "cached_sid_logprobs", score)
    generator = ab.no_generated_context(rec, 3)
    slates, audit = generator([[4]], [[15]], [[*range(3, 16), 14]], [[float("nan")]], ["ignored"])
    assert slates == [list(range(14, 4, -1))]
    assert used == [([91, 4, 15], [[i, 8, 9, 10] for i in range(3, 15)])]
    assert audit == [dict(zip(step.AUDIT, (step.K, 0, 0, 0)))]


def test_unconstrained_pre_fill_counts_all_attempts_and_repairs_only_deficit():
    sids = {sid._canonical_sid((i, 0, 0, i)): i for i in range(15)}
    tokens = list(sids)
    unknown = sid._canonical_sid((99, 0, 0, 99))
    text = f"{tokens[2]} {tokens[2]} {tokens[0]} {tokens[14]} {unknown} <s0_7>{tokens[3]}"
    pool = list(range(13))
    slate, audit = ab.parse_free_output(text, sids, pool, [0], pool)
    assert slate == [2, 3, *range(12, 4, -1)]
    assert audit == dict(zip(step.AUDIT, (2, 3, 2, 8)))
    selected, full = ab.parse_free_output(" ".join(tokens[1:13]), sids, pool, [0], None)
    assert selected == list(range(1, 11))
    assert full["raw_valid_count"] == 12 and full["fallback_slots"] == 0
    assert ab.parse_free_output("", sids, pool, [0], pool)[1]["fallback_slots"] == 10


def test_free_decoding_and_order_id_only_prompt_never_use_trie_or_leak_h_o(monkeypatch):
    class Tokenizer:
        eos_token_id, pad_token_id = 0, 99

        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return list(text.encode())

        def decode(self, tokens, *, skip_special_tokens):
            assert not skip_special_tokens
            assert tokens == [10]
            return sid._canonical_sid((1, 0, 0, 1))

    captures = []

    def generate(model, tokenizer, prompts, max_new_tokens, processor=None):
        assert processor is None
        captures.append([bytes(p).decode() for p in prompts])
        return [[10, 0, 99]] * len(prompts)

    monkeypatch.setattr(rerank, "_generate", generate)
    rec = SimpleNamespace(
        tokenizer=Tokenizer(), model=object(), sids={1: sid._canonical_sid((1, 0, 0, 1))},
        config=SimpleNamespace(max_new_tokens=20, max_seq_length=200),
        format_prompt=lambda h, o, k: f"INFERENCE {h} {o} {k}",
    )
    h, o, pool, scores = [["SECRET-HISTORY"]], [[123456]], [list(range(1, 13))], [list(range(12))]
    _, audit = ab.free_decoder(rec, order_only=True)(h, o, pool, scores, ["ID-X"])
    ab.free_decoder(rec)(h, o, pool, scores, ["ID-X"])
    assert captures == [["Order ID: ID-X"], ["INFERENCE ['SECRET-HISTORY'] [123456] 10"]]
    assert audit == (dict(zip(step.AUDIT, (1, 0, 0, 9))),)


def test_table10_receipt_and_raw_memorization_exclude_bct_fill(corpus, monkeypatch, capsys, tmp_path):
    shard_args, _, _, items, sids = corpus
    flags = ["--dataset", shard_args.dataset, "--run-tag", "table10-test", "--sft-checkpoint", "parent",
             "--max-test-orders", "5", "--include-history-counts"]
    _, args = ab.parse_args(flags)
    cfg = sid.LLMSIDGenConfig(model_path=str(args.model_dir), include_history_counts=True)
    parent = tmp_path / args.sft_checkpoint
    parent.mkdir()
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        (parent / name).touch()
    (parent / "slate_config.json").write_text(json.dumps({"config": asdict(cfg)}))
    (parent / "l5_training.json").write_text(json.dumps({"val_role": "tuning", "config": {"seed": args.seed}}))
    monkeypatch.setattr(step, "catalog", lambda *_, **kw: (items, {}, sids))
    monkeypatch.setattr(step, "model_inputs", fake_inputs)
    monkeypatch.setattr(step, "load_recommender", lambda *a: DeterministicModel())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    def fit(variant, args, ref, *rest):
        path = ab.adapter_path(args, variant)
        path.mkdir(parents=True)
        metadata = {"config": asdict(ab.ablation_config(ref, variant, args)),
                    "n_alignment_examples": int(variant == "no_item_text") * 10,
                    "n_train_examples": 7, "n_tuning_examples": 3, "training_split": "train", "val_role": "tuning"}
        (path / "step4_training.json").write_text(json.dumps(metadata))
        (path / "adapter_model.safetensors").touch()
        return DeterministicModel(), metadata

    def raw(h, obs, pools, scores, order_ids):
        # Target item 1 occurs solely in the BCT tail; raw accepted prefix is item 2.
        return [[2, 1, *range(3, 11)] for _ in h], [dict(zip(step.AUDIT, (1, 0, 0, 9))) for _ in h]

    monkeypatch.setattr(ab, "fit_ablation", fit)
    monkeypatch.setattr(ab, "no_generated_context", lambda rec, _: step.normal_generator(ab.PARENT, rec))
    monkeypatch.setattr(ab, "free_decoder", lambda *a, **kw: raw)
    ab.run(args, "502")
    monkeypatch.setenv("EXPCTL_SLURM_JOB_ID", "502")
    monkeypatch.setattr(ab, "run", lambda *_: pytest.fail("receipt tried to train"))
    capsys.readouterr()
    ab.main([*flags, "--verify-only"])
    report = json.loads(capsys.readouterr().out)
    assert set(report["l5_audit"]) == {ab.PARENT, *ab.ABLATIONS}
    assert report["n_eligible_users"] == 7 and report["n_users"] == 5
    assert report["memorization_probe_pre_fill"]["recall"]["memorization_probe"] == 0
    assert report["methods"]["memorization_probe"]["recall"]["mean"] == 0.5
    assert report["l5_audit"]["no_constrained_decoding"]["fallback_slots"] == 45
    with pytest.raises(ValueError, match="locked reference"):
        ab.main([*flags, "--verify-only", "--epochs", "999"])
    ab.paths(args)[0].unlink()
    with pytest.raises(FileNotFoundError):
        ab.main([*flags, "--verify-only"])
