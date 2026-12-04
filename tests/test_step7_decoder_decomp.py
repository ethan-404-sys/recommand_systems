"""CPU-only Step 7 contracts; no pretrained weights or GPU."""
from __future__ import annotations

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

AB = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/12_run_l5_ablations.py"))
STEP = AB["common"]
A, B, C, D, E = AB["DECODER_ARMS"]


class ToyTokenizer:
    eos_token_id = 0
    pad_token_id = 1
    chat_template = "fixture"
    space = 2

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        return f"chat:{messages[0]['content']}:assistant"

    def encode(self, text, *, add_special_tokens=False):
        import re

        assert not add_special_tokens
        if text == " ":
            return [self.space]
        if text.startswith("<s"):
            return [4 + int(level) * 16 + int(code) for level, code in re.findall(r"<s(\d)_(\d+)>", text)]
        assert text.startswith("chat:") and text.endswith(":assistant")
        return [3, 17, 6]


class ToyLM:
    device = torch.device("cpu")

    def __init__(self):
        self.forwards = []
        self.generations = []

    def eval(self):
        return self

    def __call__(self, input_ids, *, attention_mask, past_key_values=None, use_cache, logits_to_keep):
        prefix = input_ids[:, :0] if past_key_values is None else past_key_values[0][0][:, 0, :, 0]
        self.forwards.append((tuple(input_ids.shape), prefix.shape[1]))
        ids = torch.cat((prefix, input_ids), dim=1)
        assert attention_mask.shape == ids.shape and use_cache
        context = (ids.cumsum(-1)[:, -logits_to_keep:] * 13 % 72).unsqueeze(-1)
        logits = -.015 * (torch.arange(72) - context).square().float()
        return SimpleNamespace(logits=logits, past_key_values=((ids[:, None, :, None], ids[:, None, :, None]),))

    def generate(self, *, input_ids, logits_processor, **kwargs):
        self.generations.append(kwargs)
        processor, = logits_processor
        output = input_ids
        logits = torch.arange(72, dtype=torch.float32).expand(len(output), -1)
        width = output.shape[1]
        for _ in range(kwargs["max_new_tokens"]):
            chosen = processor(output, logits).argmax(-1)
            output = torch.cat((output, chosen[:, None]), dim=-1)
            if chosen.eq(kwargs["eos_token_id"]).all():
                break
        self.last_suffix = output[0, width:].tolist()
        return output


@pytest.fixture
def rec():
    from slate_basket.models.l5_llm.llm_sid_gen import LLMSIDGenConfig, LLMSIDGenRecommender

    items = pd.DataFrame({"item_idx": range(15), "product_name": [f"sku-{i}" for i in range(15)],
                          "category_id": [i % 3 for i in range(15)]})
    sids = {i: (i // 4, i % 4, 1, i) for i in range(len(items))}
    return LLMSIDGenRecommender(items, sids, LLMSIDGenConfig(batch_size=1),
                                category_names={i: f"cat-{i}" for i in range(3)},
                                model=ToyLM(), tokenizer=ToyTokenizer())


def test_exact_arms_slot1_prefix_and_legality(rec):
    from slate_basket.models.l5_llm.llm_sid_gen import TokenTrieLogitsProcessor

    pool = [*range(14, -1, -1), 7]  # Also exercise duplicate input and observed exclusion.
    histories, obs = [{1: 2, 8: 1}], [[0, 4]]
    inputs = (histories, obs, [pool], [None], ["order"])
    visited, captured = [], {}
    audit = AB["Slot1Audit"]()

    def trace(model, prompt, ids, *, chunk_size):
        visited.append((list(prompt), tuple(ids)))
        return AB["cached_sid_logprobs"](model, prompt, ids, chunk_size=chunk_size)

    def hook(name, callback):
        def record(order, prompt, items, scores, winner):
            captured[name] = (tuple(prompt), tuple(items), tuple(scores), winner)
            callback(order, prompt, items, scores, winner)
        return record

    c = AB["exact_decoder"](rec, keep_prefix=True, chunk_size=4, scorer=trace,
                            on_slot1=hook(C, audit.record_c))
    d = AB["exact_decoder"](rec, keep_prefix=False, chunk_size=4, scorer=trace,
                            on_slot1=hook(D, audit.compare_d))
    [c_slate], [c_audit] = c(*inputs)
    [d_slate], [d_audit] = d(*inputs)
    assert len(visited) == 11
    assert len([p for _, p in rec.model.forwards if not p]) == 11  # one prefill per prefix
    assert all(shape[0] <= 4 and shape[1] == 3 for shape, p in rec.model.forwards if p)
    c_prompt, c_items, c_scores, _ = captured[C]
    d_prompt, d_items, d_scores, _ = captured[D]
    assert c_prompt == d_prompt and c_items == d_items
    np.testing.assert_allclose(c_scores, d_scores, atol=1e-5, rtol=0)
    assert c_slate[0] == d_slate[0] and audit.diffs == {"order": 0.0} and not audit.c
    assert c_audit == d_audit == dict(zip(STEP.AUDIT, (10, 0, 0, 0), strict=True))
    eligible = list(dict.fromkeys(i for i in pool if i not in obs[0]))
    assert len(set(c_slate)) == 10 and set(c_slate) <= set(eligible)
    assert d_slate == sorted(eligible, key=dict(zip(d_items, d_scores)).__getitem__, reverse=True)[:10]

    prefix = list(c_prompt)
    for (actual_prompt, legal_sids), item in zip(visited[:10], c_slate, strict=True):
        assert actual_prompt == prefix
        assert legal_sids == tuple(tuple(rec.tokenizer.encode(rec.sids[i])) for i in eligible)
        prefix += [*rec.tokenizer.encode(rec.sids[item]), rec.tokenizer.space]
        eligible.remove(item)
    # The original greedy grammar accepts C's exact serialized sequence.
    grammar = TokenTrieLogitsProcessor(rec.tokenizer, [rec.sids[i] for i in c_items], k=10)
    assert grammar.decode(0, [*prefix[len(c_prompt):-1], rec.tokenizer.eos_token_id]) == [
        rec.sids[i] for i in c_slate
    ]


def test_cached_score_matches_direct_four_token_log_probability(rec):
    model = rec.model
    prompt = [3, 17, 6]
    tokens = [rec.tokenizer.encode(rec.sids[i]) for i in range(7)]
    cached = AB["cached_sid_logprobs"](model, prompt, tokens, chunk_size=3)
    direct = []
    for sid in tokens:
        ids = torch.tensor([[*prompt, *sid[:3]]])
        out = model(ids, attention_mask=torch.ones_like(ids), use_cache=True, logits_to_keep=4)
        direct.append(out.logits[0].log_softmax(-1)[torch.arange(4), sid].sum().item())
    np.testing.assert_allclose(cached, direct, atol=1e-5, rtol=0)


def test_slot1_gate_checks_all_scores_and_the_winner():
    audit = AB["Slot1Audit"]()
    audit.record_c("o", [1], [3, 4], [-1, -2], 3)
    with pytest.raises(ValueError, match="max_abs_score_diff"):
        audit.compare_d("o", [1], [3, 4], [-1, -2.0002], 3)
    audit.record_c("p", [1], [3, 4], [-1, -1], 3)
    with pytest.raises(ValueError, match="item_match=False"):
        audit.compare_d("p", [1], [3, 4], [-1, -1], 4)


def test_slot1_report_checks_parquet_slate_alignment(tmp_path):
    focal = pd.DataFrame([dict(split="test", mask_id=STEP.MASK, user_id=f"u{i}", order_id=f"o{i}") for i in range(2)])
    slates = [[i, *range(2, 11)] for i in range(2)]
    rows = pd.concat([focal.assign(method=C, slate=slates),
                      focal.assign(method=D, slate=slates, slot1_abs_score_diff=[0, 1e-5]).iloc[::-1]])
    path = tmp_path / "slates.parquet"
    rows.to_parquet(path, index=False)
    stored = pd.read_parquet(path)
    args = SimpleNamespace(arms=(C, D))
    report = AB["slot1_report"](stored, focal, args)
    assert report["slot1_exact_item_match_rate"] == 1.0
    assert report["slot1_max_abs_score_diff"] == 1e-5
    stored.loc[stored["method"].eq(D), "slot1_abs_score_diff"] = 0.0002
    with pytest.raises(ValueError, match="equivalence failed"):
        AB["slot1_report"](stored, focal, args)


def test_greedy_penalty_forwarded_without_other_changes(rec):
    inputs = ([{1: 2}], [[0]], [list(range(15))], [[0.0] * 15], ["order"])
    legacy = STEP.normal_generator(AB["PARENT"], rec)(*inputs)
    a = AB["greedy_decoder"](rec, 1.1)(*inputs)
    b = AB["greedy_decoder"](rec, 1.0)(*inputs)
    assert legacy == a == b  # The mock's logits don't apply the penalty.
    default, with_penalty, no_penalty = rec.model.generations
    assert with_penalty.pop("repetition_penalty") == 1.1
    assert no_penalty.pop("repetition_penalty") == 1.0
    assert default.keys() == with_penalty.keys() == no_penalty.keys()
    for k, value in default.items():
        assert (torch.equal(value, with_penalty[k]) and torch.equal(value, no_penalty[k])
                if isinstance(value, torch.Tensor) else value == with_penalty[k] == no_penalty[k])
    assert rec.model.last_suffix[-1] == rec.tokenizer.eos_token_id
    assert rec.model.last_suffix[4:-1:5] == [rec.tokenizer.space] * 9


def test_slot_diagnostics_schema_and_monotonicity(tmp_path):
    focal = pd.DataFrame([dict(split="test", mask_id=STEP.MASK, user_id="u", order_id="o",
                               target_items=[1, 2, 10])])
    cats = {i: i % 3 for i in range(11)}
    cats[2] = cats[1]
    stored = focal[STEP.KEYS].assign(method=C, slate=[list(range(1, 11))])
    diagnostics = AB["slot_diagnostics"](stored, focal, {"u": {1: 1, 3: 2}}, cats)
    path = tmp_path / "slots.csv"
    diagnostics.to_csv(path, index=False)
    rows = pd.read_csv(path)
    assert tuple(rows.columns) == AB["SLOT_COLUMNS"]
    assert rows["slot"].tolist() == list(range(1, 11))
    assert (rows[["cumulative_recall", "cumulative_catcov", "unique_category_count"]].diff().iloc[1:] >= 0).all().all()
    assert rows["marginal_item_hit_rate"].tolist() == [1, 1, *([0] * 7), 1]
    assert rows["marginal_new_category_hit_rate"].tolist() == [1, *([0] * 9)]
    assert rows["repeat_item_selection_rate"].sum() == 2
    np.testing.assert_array_equal(rows["repeat_item_selection_rate"] + rows["new_item_selection_rate"], 1)
    assert rows.iloc[-1]["cumulative_recall"] == rows.iloc[-1]["cumulative_catcov"] == 1.0


def test_bootstrap_is_paired_with_exactly_2000_user_resamples():
    _, args = AB["parse_args"](["--mode", "decoder_decomp", "--dataset", "online_retail_ii", "--run-tag", "toy"])
    focal = pd.DataFrame([dict(split="test", mask_id=STEP.MASK, user_id=f"u{i}", order_id=f"o{i}",
                               target_items=[0, 1], n_target=2) for i in range(3)])
    nohit, both, repeat = list(range(2, 12)), list(range(10)), [0, *range(2, 11)]
    stored = pd.concat([
        focal[STEP.KEYS].assign(method=m, level=level, slate=[both, repeat, nohit] if m == B else [nohit] * 3,
                                latency_ms=100, **dict(zip(STEP.AUDIT, (10, 0, 0, 0), strict=True)))
        for m, level in AB["decoder_levels"](args).items()
    ], ignore_index=True)
    histories = {u: {0: 1} for u in focal["user_id"]}
    metric_inputs = ({i: i for i in range(12)}, {}, SimpleNamespace(high_pop_mask=np.zeros(12, dtype=bool)))
    table, contrasts = AB["decoder_statistics"](stored, focal, histories, metric_inputs, args)
    assert len(contrasts) == 18
    sample = np.array([1.0, .5, 0])
    rng = np.random.default_rng(STEP.BOOTSTRAP_SEED)
    expected = sample[rng.integers(3, size=(2000, 3))].mean(axis=1)
    delta = contrasts[f"{B} - {A}"]["recall"]
    assert delta == dict(mean=.5, ci_low=np.quantile(expected, .025), ci_high=np.quantile(expected, .975),
                         n_users=3, n_valid_resamples=2000)
    slots = AB["slot_diagnostics"](stored, focal, histories, metric_inputs[0])
    AB["validate_decoder_tables"](table, slots, args, len(focal))


def test_cli_defaults_keep_legacy_mode_and_lock_instacart_adapter():
    _, old = AB["parse_args"](["--dataset", "online_retail_ii", "--run-tag", "old", "--sft-checkpoint", "dummy"])
    _, new = AB["parse_args"](["--mode", "decoder_decomp", "--dataset", "instacart", "--run-tag", "new"])
    assert old.mode == "ablations" and old.infer_batch_size == 8 and old.sid_score_batch_size == 32
    assert new.arms == (A, B, C, D, E) and new.max_orders == 0 and new.infer_batch_size == 16
    assert new.sft_checkpoint.name == "llm_sid_gen_qwen1p5b_pilot2k_full_seed13"
    assert new.covrl_checkpoint.name == "llm_sid_gen_covrl_qwen1p5b_pilot2k_full_main_N200_seed13"
