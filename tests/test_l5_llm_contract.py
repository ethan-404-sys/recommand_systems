"""Stage-1 L5 contracts, using tiny greedy models and no downloaded weights."""

from __future__ import annotations

import re
from collections import Counter
from random import Random

import pandas as pd
import pytest
import torch

from slate_basket.models.l5_llm.llm_cat_item import (
    CategoryTrieLogitsProcessor,
    LLMCatItemConfig,
    LLMCatItemRecommender,
    _basket_examples,
    _make_dataset,
)
from slate_basket.models.l5_llm.llm_rerank import (
    LLMRerankConfig,
    LLMRerankRecommender,
    extract_slate_indices,
)
from slate_basket.models.l5_llm.llm_sid_gen import (
    LLMSIDGenConfig,
    LLMSIDGenRecommender,
    TokenTrieLogitsProcessor,
)


class CharTokenizer:
    pad_token_id, eos_token_id = 0, 1
    padding_side = "right"

    def __init__(self):
        self.vocab, self.inverse = {}, {}

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        ids = []
        for symbol in re.findall(r"<s[0-3]_\d+>|.", text, re.S):
            token = self.vocab.setdefault(symbol, len(self.vocab) + 2)
            self.inverse[token] = symbol
            ids.append(token)
        return ids

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.inverse[i] for i in ids if i not in (0, 1))


class TinyCausalLM:
    device = "cpu"

    def __init__(self, tokenizer, scripts):
        self.tokenizer = tokenizer
        self.scripts = [tokenizer.encode(s) + [tokenizer.eos_token_id] for s in scripts]
        self.calls = []

    def eval(self):
        return self

    def generate(self, input_ids, attention_mask, *, max_new_tokens, pad_token_id, eos_token_id,
                 logits_processor=(), **kwargs):
        assert kwargs["do_sample"] is False and kwargs["num_beams"] == 1
        assert kwargs["forced_eos_token_id"] is None
        assert self.tokenizer.padding_side == "left"
        assert torch.all(attention_mask[:, 1:] >= attention_mask[:, :-1])
        assert torch.all(input_ids[~attention_mask.bool()] == pad_token_id)
        self.calls.append((input_ids.clone(), attention_mask.clone()))
        width = input_ids.shape[1]
        ended = torch.zeros(input_ids.shape[0], dtype=torch.bool)
        for step in range(max_new_tokens):
            # Deliberately propose the scripted (possibly invalid) token first.
            scores = torch.zeros((len(ended), 2048))
            for row, script in enumerate(self.scripts[:len(ended)]):
                scores[row, script[min(step, len(script) - 1)]] = 10
            for processor in logits_processor:
                scores = processor(input_ids, scores)
            next_ids = torch.where(ended, pad_token_id, scores.argmax(-1))
            input_ids = torch.cat((input_ids, next_ids[:, None]), dim=1)
            ended |= next_ids == eos_token_id
            if ended.all():
                break
        assert input_ids.shape[1] - width <= max_new_tokens
        return input_ids


@pytest.fixture
def catalog():
    return pd.DataFrame({
        "item_idx": [10, 11, 12, 13, 14, 15, 16, 17],
        "product_name": ["Observed yogurt", "Apples", "Bananas", "Bread", "Rice",
                         "Future secret", "Calibration secret", "Selection secret"],
        "category_id": [1, 2, 2, 3, 4, 5, 6, 7],
        "category_name": ["dairy", "fruit", "fruit", "bakery", "bakery goods",
                          "future", "calibration", "selection"],
    })


@pytest.fixture
def basket_tables():
    orders = pd.DataFrame([
        ("train", "a", 2, [11, 12, 13, 14]),
        ("train", "a", 1, [10]),
        ("val", "a", 3, [13, 14]),
        ("test", "a", 4, [10, 15]),
        ("val", "b", 3, [10, 16]),
        ("val", "c", 3, [10, 17]),
    ], columns=["split", "user_id", "order_seq", "items"])
    masks = pd.DataFrame([
        ("val", "a", "half_basket_main", [13], [14]),
        ("val", "a", "leave_one", [13], [15]),
        ("test", "a", "half_basket_main", [10], [15]),
        ("val", "b", "half_basket_main", [10], [16]),
        ("val", "c", "half_basket_main", [10], [17]),
    ], columns=["split", "user_id", "mask_id", "observed_items", "target_items"])
    users = pd.DataFrame([("a", "tuning"), ("b", "calibration"), ("c", "selection")],
                         columns=["user_id", "val_role"])
    return orders, masks, users


@pytest.fixture
def sids(catalog):
    return {i: (0 if i < 14 else 1, 0, 0, i) for i in catalog.item_idx}


def _assert_slate(slate, pool, observed, k):
    assert len(slate) == len(set(slate)) == k
    assert set(slate) <= set(pool) - set(observed)


@pytest.mark.parametrize(("text", "expected"), [
    ('Reasoning [9]. Answer: ```json\n{"slate": [2, "3", 2, true, 0, 1.1, 4]}\n```', [2, 3]),
    ("Here: {'slate': [3, 2, -1, 5,]}", [3, 2]),
    ("Ignore [1]. Here's {'slate': [3, 'noise', 2,]}", [3, 2]),
    ("[2 3 1]", [2, 3]),
    ("2, 3, 1", [2, 3]),
    ("There are 4 candidates; I like option 2.", []),
])
def test_extract_slate_indices(text, expected):
    assert extract_slate_indices(text, pool_size=3, k=2) == expected


@pytest.mark.parametrize(("text", "expected"), [
    ('{"slate": [3, 1, 5', [3, 1, 5]),
    ('Ignore [2]. {"slate": [3, 1, 5,', [3, 1, 5]),
    ('{"slate": [3, 1, 5.5, 2', [3, 1]),
])
def test_extract_truncated_slate_keeps_only_leading_integers(text, expected):
    assert extract_slate_indices(text, pool_size=5, k=5) == expected


def test_rerank_prompts_repair_and_audit(catalog):
    tok = CharTokenizer()
    model = TinyCausalLM(tok, ['2,2,1,99,"oops",4]}', "no usable output"])
    titles = dict(zip(catalog.item_idx, catalog.product_name))
    titles[12] = "Bananas extra long\nwith embedded whitespace"
    config = LLMRerankConfig(max_history_items=2, max_title_chars=12)
    rec = LLMRerankRecommender(titles, config, model=model, tokenizer=tok)
    pools, obs = [[10, 11, 13, 14, 14, 12], [11, 12, 13, 14]], [[10], []]
    prompt = rec.format_prompt({11: 2, 10: 1, 12: 3}, [10], pools[0], 3)
    assert "Bananas; Apples" in prompt and "6. Bananas" in prompt
    assert "Candidate pool (N=6, select exactly K=3" in prompt
    assert "embedded" not in prompt
    slates, audits = rec.generate_slates_batch(
        [{12: 3, 11: 2}, {}], obs, pools, [[90, 0, 8, 1, 4, 3], [4, 4, 2, 1]], k=3,
    )
    assert slates == [[11, 14, 13], [11, 12, 13]]
    wanted_audits = [(2, 4, 1), (0, 0, 3)]
    for i, (slate, audit) in enumerate(zip(slates, audits)):
        _assert_slate(slate, pools[i], obs[i], 3)
        assert tuple(audit[n] for n in ("raw_valid_count", "invalid_or_dup_count", "fallback_slots")) == wanted_audits[i]
        assert audit["latency_ms"] >= 0
    assert len(model.calls) == 1 and model.calls[0][0].shape[0] == 2
    assert not model.calls[0][1][1, 0]


@pytest.mark.parametrize("prefill_enabled", [True, False])
def test_rerank_prefill_prompt_and_parse_at_token_cap(prefill_enabled):
    tok = CharTokenizer()
    prefix = '{"slate": ['
    continuation = "3, 1, 5]}"
    script = continuation if prefill_enabled else prefix + continuation
    config = LLMRerankConfig(max_new_tokens=len(script) - 2)
    assert config.assistant_prefill == prefix and config.max_prompt_tokens == 3600
    if not prefill_enabled:
        config.assistant_prefill = ""
    model = TinyCausalLM(tok, [script])
    pool = [10, 11, 12, 13, 14]
    rec = LLMRerankRecommender({i: "Tomatoes" for i in pool}, config, model=model, tokenizer=tok)
    slates, audits = rec.generate_slates_batch([{}], [[]], [pool], [[5, 4, 3, 2, 1]], k=3)
    prompt = rec.format_prompt({}, [], pool, 3)
    actual_ids = model.calls[0][0][0].tolist()
    assert actual_ids == tok.encode(prompt) + tok.encode(config.assistant_prefill)
    assert slates == [[12, 10, 14]]
    assert audits[0]["raw_valid_count"] == 3
    assert audits[0]["invalid_or_dup_count"] == audits[0]["fallback_slots"] == 0


def test_rerank_keeps_all_200_numbered_candidates_under_budget():
    tok = CharTokenizer()
    model = TinyCausalLM(tok, [""])
    cfg = LLMRerankConfig(max_prompt_tokens=1800)
    rec = LLMRerankRecommender({i: "Long title words for every item" for i in range(200)},
                                 cfg, model=model, tokenizer=tok)
    ids = rec._compact_prompt_ids({}, [], list(range(200)), 10)
    assert len(ids) <= cfg.max_prompt_tokens
    assert tok.decode(ids).endswith(cfg.assistant_prefill)
    assert re.findall(r"(?m)^(\d+)\. \S+", tok.decode(ids)) == [str(i) for i in range(1, 201)]


@pytest.mark.parametrize("config_cls", [LLMCatItemConfig, LLMSIDGenConfig])
def test_lora_sft_batch_defaults(config_cls):
    config = config_cls()
    assert (config.train_batch_size, config.gradient_accumulation_steps) == (4, 4)
    assert config.gradient_checkpointing


def _allowed(processor, tokenizer, prefix):
    # The artificial prompt includes both a pad and a tempting output token.
    inp = torch.tensor([[0, 42] + tokenizer.encode(prefix)])
    return set(torch.where(torch.isfinite(processor(inp, torch.zeros((1, 2048)))[0]))[0].tolist())


def test_category_trie_prefix_eos_and_distinctness():
    tok = CharTokenizer()
    processor = CategoryTrieLogitsProcessor(
        tok, [["fruit", "bakery", "bakery goods"]], k=3, prompt_width=2, enforce_min_k=False,
    )
    assert _allowed(processor, tok, "") == set(tok.encode("fb"))
    assert _allowed(processor, tok, "bakery") == {1, *tok.encode(", ")}
    assert _allowed(processor, tok, "bakery, ") == set(tok.encode("fb"))
    assert _allowed(processor, tok, "bakery, bakery") == set(tok.encode(" "))
    assert processor.decode(0, tok.encode("fruit, bakery goods") + [1]) == ["fruit", "bakery goods"]


def test_category_trie_requires_all_available_categories_before_eos():
    tok = CharTokenizer()
    trie = CategoryTrieLogitsProcessor(tok, [["fruit", "bakery goods"]], k=10, prompt_width=2)
    assert _allowed(trie, tok, "fruit") == set(tok.encode(","))
    with pytest.raises(RuntimeError, match="outside the available trie"):
        trie.decode(0, tok.encode("fruit") + [tok.eos_token_id])
    completed = "fruit, bakery goods"
    assert _allowed(trie, tok, completed) == {tok.eos_token_id}
    assert trie.decode(0, tok.encode(completed) + [tok.eos_token_id, tok.pad_token_id]) == ["fruit", "bakery goods"]


def test_category_early_eos_does_not_force_fallback_when_pool_has_k_categories():
    tok = CharTokenizer()
    categories = [f"category {i:02d}" for i in range(10)]
    items = pd.DataFrame({
        "item_idx": range(20), "product_name": [f"item {i}" for i in range(20)],
        "category_id": list(range(10)) + [0] * 10, "category_name": categories + [categories[0]] * 10,
    })
    model = TinyCausalLM(tok, [categories[0], categories[0]])
    rec = LLMCatItemRecommender(items, model=model, tokenizer=tok)
    assert rec.config.max_new_tokens == 160
    pools = [list(range(10)), [0, 1, *range(10, 20)]]
    args = ([{}, {}], [[], []], pools, [list(range(len(p))) for p in pools])
    slates, audits = rec.generate_slates_with_audit(*args, k=10)
    assert {rec.categories[i] for i in slates[0]} == set(categories)
    for slate, pool in zip(slates, pools, strict=True):
        _assert_slate(slate, pool, [], 10)
    assert audits == [
        dict(raw_valid_count=10, invalid_or_dup_count=0, fallback_slots=0),
        dict(raw_valid_count=2, invalid_or_dup_count=0, fallback_slots=8),
    ]


def test_category_token_cap_reports_remaining_fallback(catalog):
    tok = CharTokenizer()
    model = TinyCausalLM(tok, ["fruit"])
    rec = LLMCatItemRecommender(catalog, LLMCatItemConfig(max_new_tokens=6), model=model, tokenizer=tok)
    args = ([{}], [[]], [[11, 12, 13]], [[2, 1, 3]])
    assert rec.generate_slates_with_audit(*args, k=2) == (
        [[11, 13]], [dict(raw_valid_count=1, invalid_or_dup_count=0, fallback_slots=1)],
    )


def test_category_sft_and_bct_fill(catalog, basket_tables):
    tok = CharTokenizer()
    model = TinyCausalLM(tok, ["fruit, bakery", "fruit"])
    rec = LLMCatItemRecommender(catalog, LLMCatItemConfig(), model=model, tokenizer=tok)
    train, val = rec.build_sft_examples(*basket_tables)
    assert len(train) == 1 and len(val) == 1
    assert "<|history|> dairy: Observed yogurt" in train[0][0]
    assert "bakery: Bread" in val[0][0]
    assert val[0][1] == "bakery goods"
    assert rec.format_target([12, 11, 13], Counter(fruit=8, bakery=1)) == "fruit, bakery"
    for prompt, target in train + val:
        assert not any(word in prompt + target for word in ("future", "calibration", "selection"))
    dataset = _make_dataset(tok, train, 256, rec._encode_target)
    assert -100 in dataset[0]["labels"]
    assert tok.decode([i for i in dataset[0]["labels"] if i >= 0]) == train[0][1]
    pools, obs = [[10, 11, 12, 13, 14], [11, 12, 13]], [[10], [13]]
    slates = rec.generate_slates_batch([{}, {14: 2}], obs, pools, [[9, 1, 3, 2, 4], [3, 2, 4]], k=2)
    assert slates == [[12, 13], [11, 12]]
    for slate, pool, o in zip(slates, pools, obs):
        _assert_slate(slate, pool, o, 2)


def test_category_taxonomy_and_quoted_name(catalog):
    tok = CharTokenizer()
    with pytest.raises(ValueError, match="pass category_names"):
        LLMCatItemRecommender(catalog.drop(columns="category_name"))
    names = dict(zip(catalog.category_id, catalog.category_name))
    names[2] = "fruit, fresh"
    rec = LLMCatItemRecommender(catalog.drop(columns="category_name"), category_names=names)
    assert rec.format_target([11], {}) == '"fruit, fresh"'
    processor = CategoryTrieLogitsProcessor(tok, [["fruit, fresh", "dairy"]], k=2, prompt_width=2)
    assert processor.decode(0, tok.encode('"fruit, fresh", dairy') + [1]) == ["fruit, fresh", "dairy"]


def test_sid_alignment_and_sft_role_boundary(catalog, sids, basket_tables):
    rec = LLMSIDGenRecommender(catalog, sids, LLMSIDGenConfig(alignment_examples=4))
    alignment = rec.build_alignment_examples()
    assert len(alignment) == 4
    for (forward, sid), (reverse, text) in zip(alignment[::2], alignment[1::2]):
        assert sid in rec.sids.values()
        assert forward == f"Item: {text}\nSID:"
        assert reverse == f"SID: {sid}\nItem:"
        assert any(text == f"{rec.titles[i]} ({rec.categories[i]})" for i in rec.sids if rec.sids[i] == sid)
    train, val = rec.build_sft_examples(*basket_tables)
    assert len(train) == len(val) == 1
    assert "Observed yogurt" in train[0][0] and rec.sids[10] in train[0][0]
    assert val == [(rec.format_prompt({10: 1, 11: 1, 12: 1, 13: 1, 14: 1}, [13], 10), rec.sids[14])]
    assert all(rec.sids[i] not in p + t for p, t in train + val for i in (15, 16, 17))
    no_text = LLMSIDGenRecommender(catalog, sids, LLMSIDGenConfig(use_item_text=False))
    assert "Observed yogurt" not in no_text.format_prompt({10: 1}, [], 10)
    assert rec.sids[10] in no_text.format_prompt({10: 1}, [], 10)
    with pytest.raises(ValueError, match="No tuning"):
        rec.build_sft_examples(*basket_tables[:2], basket_tables[2].query("val_role != 'tuning'"))


def test_sid_zero_alignment_budget_uses_the_full_eligible_catalog(catalog, sids):
    catalog.loc[catalog.item_idx.eq(17), "product_name"] = ""
    rec = LLMSIDGenRecommender(catalog, sids)
    assert rec.config.alignment_examples == 0 and rec.config.alignment_epochs == 2
    expected = []
    for item in sorted(sids.keys() - {17}):
        label = f"{rec.titles[item]} ({rec.categories[item]})"
        expected.extend([(f"Item: {label}\nSID:", rec.sids[item]), (f"SID: {rec.sids[item]}\nItem:", label)])
    Random(rec.config.seed).shuffle(expected)
    assert len(expected) == 2 * (len(sids) - 1)
    assert rec.build_alignment_examples() == expected
    assert LLMSIDGenRecommender(catalog.iloc[::-1], sids).build_alignment_examples() == expected


@pytest.mark.parametrize("kind", ["category", "sid", "sid_no_text"])
def test_history_counts_match_train_and_inference(catalog, sids, basket_tables, kind):
    orders, masks, users = basket_tables
    extra = pd.DataFrame([("train", "a", -1, [12, 11]), ("train", "a", 0, [12])], columns=orders.columns)
    orders = pd.concat([orders, extra], ignore_index=True)
    kwargs = dict(include_history_counts=True, max_history_items=2)
    rec = (LLMCatItemRecommender(catalog, LLMCatItemConfig(**kwargs)) if kind == "category" else
           LLMSIDGenRecommender(catalog, sids, LLMSIDGenConfig(**kwargs, use_item_text=kind == "sid")))
    raw_train, raw_val = _basket_examples(orders, masks, users, rec.config, 0)
    assert list(raw_train[1][0].items()) == [(12, 2), (10, 1)]
    assert list(raw_val[0][0].items()) == [(12, 3), (11, 2)]
    assert len(_basket_examples(orders, masks, users, rec.config, 1)[0]) == 1
    train, val = rec.build_sft_examples(orders, masks, users)
    assert len(train) == 2 and len(val) == 1
    hist = {11: 1, 10: 1, 12: 2}
    assert train[1][0] == rec.format_prompt(hist, raw_train[1][1], 10)
    assert val[0][0] == rec.format_prompt({14: 1, 10: 1, 13: 1, 11: 2, 12: 3}, raw_val[0][1], 10)
    if kind == "category":
        assert "fruit: Bananas (x2); dairy: Observed yogurt (x1)" in train[1][0]
    else:
        label = "Bananas, " if kind == "sid" else ""
        assert f"{rec.sids[12]} ({label}x2)" in train[1][0]
    assert train[1][0].count("(x" if kind != "sid" else ", x") == 2
    legacy = rec.format_prompt([12, 10], raw_train[1][1], 10)
    rec.config.include_history_counts = False
    assert rec.format_prompt(hist, raw_train[1][1], 10) == legacy


def test_sid_dynamic_trie_and_batched_generation(catalog, sids):
    tok = CharTokenizer()
    rec = LLMSIDGenRecommender(catalog, sids)
    s = rec.sids
    trie = TokenTrieLogitsProcessor(tok, [s[11], s[12], s[14]], k=3, prompt_width=2)
    shared = "".join(re.findall(r"<[^>]*>", s[11])[:3])
    assert _allowed(trie, tok, shared) == {tok.encode(s[11])[-1], tok.encode(s[12])[-1]}
    assert _allowed(trie, tok, s[11]) == set(tok.encode(" "))
    assert _allowed(trie, tok, s[11] + " " + shared) == {tok.encode(s[12])[-1]}
    assert _allowed(trie, tok, s[11] + " " + s[12] + " ") == {tok.encode(s[14])[0]}
    assert _allowed(trie, tok, " ".join([s[11], s[12], s[14]])) == {tok.eos_token_id}
    with pytest.raises(RuntimeError, match="unused"):
        trie.decode(0, tok.encode(s[11] + " " + s[11]))

    model = TinyCausalLM(tok, [s[10] + " " + s[10], s[14] + " " + s[14]])
    rec = LLMSIDGenRecommender(catalog, sids, model=model, tokenizer=tok)
    pools, obs = [[10, 11, 12], [13, 14, 15]], [[10], [15]]
    slates, audits = rec.generate_slates_batch([{}, {13: 1}], obs, pools, [[9, 2, 1], [9, 1, 0]], k=2)
    assert slates == [[11, 12], [14, 13]]
    assert audits == [dict(constrained_generated_count=2, fallback_slots=0)] * 2
    for slate, pool, o in zip(slates, pools, obs):
        _assert_slate(slate, pool, o, 2)
    assert len(model.calls) == 1


def test_sid_fallback_only_at_budget(catalog, sids):
    tok = CharTokenizer()
    sid = "<s0_0><s1_0><s2_0><s3_11>"
    model = TinyCausalLM(tok, [sid])
    config = LLMSIDGenConfig(max_new_tokens=6)
    rec = LLMSIDGenRecommender(catalog, sids, config, model=model, tokenizer=tok)
    args = ([{}], [[10]], [[10, 11, 12, 13]], [[10, 1, 2, 3]])
    assert rec.generate_slates_batch(*args, k=2) == (
        [[11, 13]], [dict(constrained_generated_count=1, fallback_slots=1)],
    )

    def broken_generate(input_ids, **kwargs):
        return torch.cat((input_ids, torch.tensor([tok.encode(sid)])), dim=-1)

    model.generate = broken_generate
    with pytest.raises(RuntimeError, match="without exhausting"):
        rec.generate_slates_batch(*args, k=2)


class ResizableTokenizer(CharTokenizer):
    """Fixed base alphabet with a separate trainable SID vocabulary."""

    def __init__(self):
        super().__init__()
        self.vocab = {chr(i): i + 2 for i in range(128)}
        self.inverse = {i: ch for ch, i in self.vocab.items()}

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        ids = []
        for symbol in re.findall(r"<s[0-3]_\d+>|.", text, re.S):
            ids.extend([self.vocab[symbol]] if symbol in self.vocab else (self.vocab[c] for c in symbol))
        return ids

    def add_tokens(self, symbols, special_tokens=False):
        assert special_tokens
        for symbol in symbols:
            self.inverse[len(self.vocab) + 2] = symbol
            self.vocab[symbol] = len(self.vocab) + 2
        return len(symbols)

    def convert_tokens_to_ids(self, symbols):
        return [self.vocab[s] for s in symbols]


@pytest.mark.parametrize("method", ["category", "sid", "sid_tied", "sid_no_alignment"])
def test_peft_save_load_is_adapter_only(method, catalog, sids, basket_tables, monkeypatch, tmp_path):
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    if method != "category" and "trainable_token_indices" not in peft.LoraConfig.__dataclass_fields__:
        pytest.skip("SID round-trip requires PEFT trainable_token_indices support")
    from safetensors.torch import load_file

    from slate_basket.models.l5_llm import llm_cat_item, llm_sid_gen

    def tiny_base():
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            return transformers.Qwen2ForCausalLM(transformers.Qwen2Config(
                vocab_size=132, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
                num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=method == "sid_tied",
            ))

    stages = []

    def fake_train(model, tokenizer, config, train, val=None, *, epochs=None):
        assert isinstance(model, peft.PeftModel)
        assert len(train) > 0
        if val is not None:
            assert len(val) == 1
            assert tokenizer.decode([x for x in val[0]["labels"] if x >= 0]) == expected_target
        # Make a deterministic non-default update so the roundtrip tests adapter weights.
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if parameter.requires_grad and ("lora_B" in name or "trainable_tokens_delta" in name):
                    parameter.add_(0.25)
        stages.append((len(train), val is not None, epochs))
        return [{"eval_loss": 1.0}] if val is not None else [{"loss": 2.0}]

    monkeypatch.setattr(llm_cat_item, "_train_stage", fake_train)
    monkeypatch.setattr(llm_sid_gen, "_train_stage", fake_train)
    model, tokenizer = tiny_base(), ResizableTokenizer()
    if method == "category":
        config = LLMCatItemConfig(bf16=False, r=2)
        rec = LLMCatItemRecommender(catalog, config, model=model, tokenizer=tokenizer)
        expected_target = "bakery goods"
        assert rec.fit(*basket_tables) == [{"eval_loss": 1.0}]
        assert stages == [(1, True, None)]
        kwargs = {}
    else:
        config = LLMSIDGenConfig(
            bf16=False, r=2, alignment_examples=4, use_alignment_stage=method != "sid_no_alignment",
        )
        rec = LLMSIDGenRecommender(catalog, sids, config, model=model, tokenizer=tokenizer)
        expected_target = rec.sids[14]
        log = rec.fit(*basket_tables)
        assert log["basket"] == [{"eval_loss": 1.0}]
        assert stages == ([(4, False, 2)] if config.use_alignment_stage else []) + [(1, True, None)]
        kwargs = {"item_to_sid": sids}

    path = tmp_path / method
    rec.save(path)
    weights = load_file(path / "adapter_model.safetensors")
    assert weights and all("lora_" in key or "trainable_tokens_delta" in key for key in weights)
    assert any("trainable_tokens_delta" in key for key in weights) == (method != "category")
    assert not (path / "model.safetensors").exists()
    restored = type(rec).load(path, catalog, model=tiny_base(), tokenizer=ResizableTokenizer(), **kwargs)
    if method == "sid_tied":
        # The 1.5B backbone has a tied head: SID row updates must affect output logits too.
        head = restored.model.get_output_embeddings()
        with torch.no_grad():
            hidden = torch.ones(1, restored.model.config.hidden_size)
            adapted = head(hidden)
            with restored.model.disable_adapter():
                base = head(hidden)
            assert torch.any(adapted[:, restored._added_ids] != base[:, restored._added_ids])
    text = "Item:" if method == "category" else rec.sids[14]
    ids = torch.tensor([rec.tokenizer.encode(text)])
    assert ids.tolist() == [restored.tokenizer.encode(text)]
    rec.model.eval()
    with torch.inference_mode():
        torch.testing.assert_close(rec.model(ids).logits, restored.model(ids).logits)
    if method == "sid":
        # Exercise the real HF generate/LogitsProcessor call contract at the token cap.
        restored.config.max_new_tokens = 4
        slates, audit = restored.generate_slates_batch([{}], [[10]], [[10, 11, 12]], [[9, 2, 1]], k=1)
        _assert_slate(slates[0], [10, 11, 12], [10], 1)
        assert audit == [dict(constrained_generated_count=1, fallback_slots=0)]
