"""Fast synthetic checks for TIGER-Set and LLM-SID-Gen's shared SID contract."""

import math
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from slate_basket.models.base import BasketInstance
from slate_basket.models.l4_generative.tiger_set import (
    TIGERSetConfig,
    TIGERSetRecommender,
    _SampledHistoryCandidates,
)
from slate_basket.models.l5_llm.semantic_ids import (
    _item_texts,
    encode_item_texts,
    fit_residual_semantic_ids,
    format_sid,
    load_semantic_ids,
    parse_sid,
    save_semantic_ids,
)
from slate_basket.models.l5_llm.trie_decoder import (
    CandidatePoolTrie,
    PackedCandidatePoolTrie,
    PoolTrieLogitsProcessor,
    build_token_trie_from_ids,
)


def test_item_text_whitelist_ignores_amazon_spec_sentinels():
    original = pd.DataFrame({"product_name": ["Tripod", "Lens"], "description": ["Light", None]})
    enriched = original.assign(details=["LEAK_A", "LEAK_B"], spec_mount=["EF", "E"], parent_asin=["x", "y"])
    assert _item_texts(original) == _item_texts(enriched) == ["Tripod | Light", "Lens"]
    assert _item_texts(enriched, ["spec_mount"]) == ["EF", "E"]
    with pytest.raises(ValueError, match="Missing requested item text columns.*unknown"):
        _item_texts(enriched, ["unknown"])


def test_residual_ids_unique_reproducible_and_persisted(tmp_path):
    # Deliberately exceed the first three codebooks' width with collisions.
    x = np.repeat([[1.0, 0.0]], 73, axis=0)
    item_ids = np.arange(2, 148, 2)[::-1]
    mapping, meta = fit_residual_semantic_ids(x, item_ids, codebook_size=4)
    assert (mapping, meta) == fit_residual_semantic_ids(x[::-1], item_ids[::-1], codebook_size=4)
    assert len(set(mapping.values())) == len(item_ids)
    assert {sid[:3] for sid in mapping.values()} == {mapping[2][:3]}
    assert [mapping[item][3] for item in sorted(mapping)] == list(range(len(item_ids)))
    assert meta["max_c3"] == 72 and meta["vocab_sizes"][3] == 73
    for sid in mapping.values():
        assert parse_sid(format_sid(sid)) == sid
    assert format_sid((1, 2, 0, 72)) == "<s0_1><s1_2><s2_0><s3_72>"
    for bad in ("<s0_1><s1_2>", "<s0_1><s1_2><s2_-1><s3_0>", format_sid(mapping[2]) * 2):
        assert parse_sid(bad) is None
    path = tmp_path / "sids.parquet"
    save_semantic_ids(mapping, path, meta)
    assert load_semantic_ids(path) == (mapping, meta)
    with pytest.raises(ValueError, match="unique SIDs"):
        save_semantic_ids({0: mapping[2], 1: mapping[2]}, path)


def test_item_encoder_uses_only_local_weights_and_normalized_cls(monkeypatch, tmp_path):
    hf = pytest.importorskip("transformers")
    calls = []

    class DummyModel(torch.nn.Module):
        config = SimpleNamespace(hidden_size=2)

        def forward(self, input_ids):
            cls = torch.stack((input_ids[:, 0], torch.ones_like(input_ids[:, 0])), dim=1).float()
            return SimpleNamespace(last_hidden_state=torch.stack((cls, torch.zeros_like(cls)), dim=1))

    def tokens(texts, **kwargs):
        calls.append(texts)
        return {"input_ids": torch.tensor([[len(text) or 1] for text in texts])}

    def local(value):
        def load(path, *, local_files_only, **kwargs):
            assert local_files_only and path == str(tmp_path)
            return value
        return load

    monkeypatch.setattr(hf.AutoTokenizer, "from_pretrained", local(tokens))
    monkeypatch.setattr(hf.AutoModel, "from_pretrained", local(DummyModel()))
    df = pd.DataFrame({"item_idx": [9, 3, 4], "product_name": ["Apple", "Pear", None],
                       "category_name": ["Fruit", None, "Produce"], "item_id": ["a", "b", "c"]})
    out = encode_item_texts(df, tmp_path, batch_size=2, device="cpu")
    assert calls == [["Apple | Fruit", "Pear"], ["Produce"]]
    assert out.shape == (3, 2) and out.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(out[:, 0] / out[:, 1], [13, 4, 7], atol=1e-5)


@pytest.fixture
def mapping():
    return {
        0: (0, 0, 0, 0),
        1: (0, 0, 0, 1),
        2: (0, 0, 1, 0),
        3: (0, 1, 0, 0),
        4: (1, 0, 0, 0),
        5: (1, 0, 0, 700),  # triggers the sparse fourth-head projection
        6: (1, 0, 1, 0),
        7: (1, 1, 0, 0),
    }


def test_candidate_trie_excludes_exhausted_branches(mapping):
    trie = CandidatePoolTrie([0, 1, 2, 3, 4, 4], mapping)
    assert trie.remaining_count() == 5
    assert trie.allowed_next_codes(()) == [0, 1]
    assert trie.allowed_next_codes((0,)) == [0, 1]
    assert trie.allowed_next_codes((0, 0), {2}) == [0]
    assert trie.allowed_next_codes((0, 0, 0), {0}) == [1]
    assert trie.allowed_next_codes((0, 0, 0), {0, 1}) == []
    assert trie.allowed_next_codes((), {0, 1, 2, 3, 999}) == [1]
    assert trie.remaining_count({0, 1, 2, 3, 999}) == 1
    assert trie.resolve(mapping[2]) == 2
    with pytest.raises(KeyError):
        trie.resolve(mapping[5])


def _allowed_tokens(processor, prefixes):
    scores = torch.arange(16, dtype=torch.float32).repeat(len(prefixes), 1)
    out = processor(torch.tensor(prefixes), scores)
    assert torch.equal(out[out.isfinite()], scores[out.isfinite()])
    return [row.nonzero().flatten().tolist() for row in out.isfinite()]


def test_hf_logits_processor_disallows_duplicates_and_premature_eos():
    trie = build_token_trie_from_ids([[1, 2], [1, 3], [4, 2]])
    proc = PoolTrieLogitsProcessor(trie, 2, 0, min_items=2, max_items=2, pad_token_id=15)
    assert _allowed_tokens(proc, [[9, 9]]) == [[1, 4]]
    assert _allowed_tokens(proc, [[9, 9, 1]]) == [[2, 3]]
    assert _allowed_tokens(proc, [[9, 9, 1, 2]]) == [[1, 4]]
    assert _allowed_tokens(proc, [[9, 9, 1, 2, 1]]) == [[3]]
    assert _allowed_tokens(proc, [[9, 9, 1, 2, 1, 3]]) == [[0]]
    assert _allowed_tokens(proc, [[9, 9, 1, 2, 1, 3, 0, 15]]) == [[0, 15]]
    with pytest.raises(ValueError, match="no valid pool continuation"):
        _allowed_tokens(proc, [[9, 9, 1, 2, 1, 2]])


def test_hf_logits_processor_handles_beams_and_delimited_prefix_items():
    hf = pytest.importorskip("transformers")
    tries = [build_token_trie_from_ids([[1], [1, 2]]), build_token_trie_from_ids([[3], [4]])]
    proc = PoolTrieLogitsProcessor(tries, 1, 0, min_items=2, max_items=2, separator_token_ids=[5, 6])
    hf_list = hf.LogitsProcessorList([proc])
    assert _allowed_tokens(hf_list, [[9, 1], [9, 1], [9, 3], [9, 4]]) == [[2, 5], [2, 5], [5], [5]]
    assert _allowed_tokens(hf_list, [[9, 1, 5, 6, 1], [9, 3, 5, 6, 4]]) == [[2], [0]]


@pytest.mark.parametrize("pool_rows", [[[0]], [[0, 1, 3, 4, 5], [2, 6]]])
def test_packed_paths_match_python_trie_reference(mapping, pool_rows):
    width = max(map(len, pool_rows))
    bsz = len(pool_rows)
    rng = np.random.default_rng(47)
    code_rows = [[mapping[i] for i in pool] + [(-1,) * 4] * (width - len(pool)) for pool in pool_rows]
    packed = PackedCandidatePoolTrie.from_sorted_sids(torch.tensor(code_rows))
    python_tries = [CandidatePoolTrie(pool, mapping) for pool in pool_rows]
    edge_scores = torch.zeros((bsz, 4, width))
    all_logits = []
    for j, codes in enumerate(code_rows):
        edge_logits = defaultdict(lambda: defaultdict(lambda: float(rng.standard_normal())))
        all_logits.append(edge_logits)
        for i, sid in enumerate(codes[:len(pool_rows[j])]):
            for level, code in enumerate(sid):
                edge_scores[j, level, i] = edge_logits[sid[:level]][code]
    excluded = [set() for _ in pool_rows]
    for round_idx in range(width + 1):
        active = torch.zeros((bsz, width), dtype=torch.bool)
        expected = torch.full((bsz, width), -torch.inf)
        for j, (pool, trie) in enumerate(zip(pool_rows, python_tries)):
            for i, item in enumerate(pool):
                if item in excluded[j]:
                    continue
                active[j, i] = True
                sid = mapping[item]
                expected[j, i] = 0
                for level, code in enumerate(sid):
                    prefix = sid[:level]
                    legal = trie.allowed_next_codes(prefix, excluded[j])
                    logits = torch.tensor([all_logits[j][prefix][c] for c in legal])
                    expected[j, i] += logits.log_softmax(dim=0)[legal.index(code)]
            if round_idx < len(pool):
                excluded[j].add(pool[round_idx])
        actual = packed.leaf_log_probs(edge_scores, active)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual.exp().sum(dim=1), active.any(dim=1).float())


@pytest.fixture
def single_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture
def model(mapping, single_torch_thread):
    cfg = TIGERSetConfig(d_model=16, n_heads=2, n_layers=1, sid_dim=8, dropout=0,
                         max_hist=4, max_obs=4, batch_size=2, epochs=4, patience=1)
    return TIGERSetRecommender(len(mapping), mapping, cfg, device="cpu")


def test_tiger_fit_tuning_only_then_checkpoint_and_decode(model, monkeypatch, tmp_path):
    train = [({0: 3, 7: 1}, [0, 1, 2, 3]), ({2: 5}, [2, 4, 5, 6]), ({7: 5}, [2, 3, 7, 0])]
    tuning = ([{1: 2}], [[3, 4]], [{0, 5}])
    for role in ("calibration", "selection", "test"):
        with pytest.raises(ValueError, match="tuning"):
            model.fit(train, tuning, val_role=role)
    seen_states = []
    real_tuning = model._tuning_loss

    def tuning_loss(histories, observed, targets):
        assert observed == [[3, 4]] and targets == [[0, 5]]
        assert np.isfinite(real_tuning(histories, observed, targets))
        seen_states.append({k: v.clone() for k, v in model.model.state_dict().items()})
        return float(len(seen_states))  # Force epoch 1 to win; epoch 2 must stop and restore.

    monkeypatch.setattr(model, "_tuning_loss", tuning_loss)
    model.fit(train, tuning, seed=29, val_role="tuning")
    assert model.best_epoch_ == 1 and model.epochs_run_ == 2
    assert model.model.head_3.out_features == 701
    for key, value in model.model.state_dict().items():
        torch.testing.assert_close(value, seen_states[0][key], rtol=0, atol=0)
    assert model.model.hist_logfreq_weight.item() != 1.0

    histories = [{1: 4, 3: 7}, {5: 3, 6: 4}, {}]
    observed = [[0, 3], [4], []]
    pools = [[3, 5, 1, 1, 0, 2], [4, 5, 6, 7, 1], [1, 2, 3]]
    slates, scores = model.generate_slates_batch(histories, observed, pools, k=3, batch_size=2)
    assert np.isfinite(scores).all()
    for slate, obs, pool in zip(slates, observed, pools):
        assert len(slate) == len(set(slate)) == 3
        assert set(slate) <= set(pool) - set(obs)
    smaller, _ = model.generate_slates_batch(histories, observed, pools, k=2, batch_size=1)
    assert smaller == [slate[:2] for slate in slates]
    path = tmp_path / "model.pt"
    model.save(path)
    loaded = TIGERSetRecommender.load(path, device="cpu")
    assert loaded.seed == 29 and loaded.best_epoch_ == 1
    assert loaded.generate_slates_batch(histories, observed, pools, k=3, batch_size=2) == (slates, scores)
    with pytest.raises(ValueError, match="fewer than k"):
        loaded.generate_slates_batch(histories, observed, pools, k=4)
    record = loaded.recommend_slate(
        BasketInstance("tiny", "u", "o", "mask", [1] * 4 + [3] * 7, observed[0], [], pools[0], "pool"), k=3,
    )
    assert record.method == "TIGER-Set" and record.slate == slates[0] and record.forward_passes == 3


def test_tiger_causal_heads_and_history_residual_drive_choice(model):
    ctx = torch.ones(2, model.cfg.d_model)
    codes = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1]])
    for logits in model.model.sid_logits(ctx, codes):
        torch.testing.assert_close(logits[0], logits[1])  # c3 isn't an input to any head
    with torch.no_grad():
        for head in model.model.heads:
            head.weight.zero_()
            head.bias.zero_()
    # Equal SID likelihoods under one split: history must determine the first item.
    slate, _ = model.generate_slates_batch([{1: 10}], [[]], [[0, 1]], k=2)
    assert slate == [[1, 0]]
    tied, _ = model.generate_slates_batch([{}], [[]], [[1, 0]], k=2)
    assert tied == [[0, 1]]


@torch.no_grad()
def test_tiger_decode_matches_exhaustive_teacher_forced_scoring(model, mapping, monkeypatch):
    history, obs, pool = {0: 1, 5: 3, 7: 8}, [7], [5, 3, 1, 4, 0, 2, 7]
    trie = CandidatePoolTrie(pool, mapping)
    base = model._context([model._prepare_history(history, len(obs))], [obs])
    model.model.eval()
    prefix = []
    score = 0.0
    actual_encoder = model.model.encode_context
    generated_segments = []

    def encode(tokens, segments, freq):
        generated_segments.append(tokens[segments == 3].tolist())
        return actual_encoder(tokens, segments, freq)

    for _ in range(4):
        ctx = model.model.encode_prefix(base, torch.tensor([prefix], dtype=torch.long))
        excluded = set(obs + prefix)
        candidates = sorted(set(pool) - excluded, key=mapping.__getitem__)
        scores = []
        for item in candidates:
            sid = mapping[item]
            heads = model.model.sid_logits(ctx, torch.tensor([sid]))
            item_score = model.model.history_residual(torch.tensor([history.get(item, 0)])).item()
            for level, head in enumerate(heads):
                siblings = trie.allowed_next_codes(sid[:level], excluded)
                item_score += head[0, siblings].log_softmax(dim=0)[siblings.index(sid[level])].item()
            scores.append(item_score)
        logits = torch.tensor(scores)
        choice = logits.argmax().item()
        prefix.append(candidates[choice])
        score += logits.log_softmax(dim=0)[choice].item()
    monkeypatch.setattr(model.model, "encode_context", encode)
    slates, scores = model.generate_slates_batch([history], [obs], [pool], k=4)
    assert slates == [prefix]
    assert scores == pytest.approx([score], abs=2e-6)
    assert generated_segments == [prefix[:step] for step in range(4)]


@torch.no_grad()
def test_sampled_history_ce_matches_candidate_specific_sid_paths(model):
    model.model.eval()
    observed, prefixes, positives = [[1], [4]], [[3], []], [0, 2]
    histories = [model._prepare_history({}, len(o)) for o in observed]
    samples = _SampledHistoryCandidates(
        ids=np.array([[0, 1, 3, 5, 6], [2, 2, 4, 4, 2]]),
        counts=np.array([[2, 100, 100, 3, 0], [0, 0, 100, 100, 0]], dtype=np.float32),
        blocked=np.array([[False, True, True, False, False], [False, True, True, True, True]]),
    )
    base = model._context(histories, observed)
    ctx = model.model.encode_prefix(base, torch.tensor([[3], [model.pad_id]]))
    # Brute-force each candidate with its own prefix, including one wide c3.
    expected = model.model.history_residual(torch.from_numpy(samples.counts))
    for row, candidates in enumerate(samples.ids):
        for col, item in enumerate(candidates):
            sid = model.item_to_sid[item]
            heads = model.model.sid_logits(ctx[row:row + 1], torch.tensor([sid]))
            expected[row, col] += sum(logits[0, code] for logits, code in zip(heads, sid))
    expected.masked_fill_(torch.from_numpy(samples.blocked), -torch.inf)
    ce = torch.nn.functional.cross_entropy(expected, torch.zeros(2, dtype=torch.long))
    sid_only = model._prefix_loss(histories, observed, prefixes, positives)
    combined = model._prefix_loss(histories, observed, prefixes, positives, samples)
    torch.testing.assert_close(combined, sid_only + ce)


def test_uniform_history_negatives_preserve_repeat_ranking(single_torch_thread, monkeypatch):
    rng = np.random.default_rng(103)
    n_items, history_size, k = 128, 8, 5
    catalog = np.arange(n_items)
    sids = {item: (item // 32, item // 8 % 4, item // 2 % 4, item % 2) for item in range(n_items)}

    def example(repeat_count):
        seen = rng.choice(catalog, history_size, replace=False)
        history = dict(zip(seen.tolist(), rng.integers(1, 9, history_size).tolist()))
        repeat = rng.choice(seen, repeat_count, replace=False).tolist()
        explore = rng.choice(np.setdiff1d(catalog, seen), 2 - repeat_count, replace=False).tolist()
        return history, repeat + explore

    train = [example(rng.binomial(2, 0.45)) for _ in range(384)]
    tuning_free_cfg = TIGERSetConfig(d_model=16, n_heads=2, n_layers=1, dropout=0,
                                    max_hist=history_size, batch_size=32, epochs=5, lr=0.01)
    rec = TIGERSetRecommender(n_items, sids, tuning_free_cfg, device="cpu")
    assert rec.model.sid_context.out_features == 128
    original_loss = rec._prefix_loss
    seen_negative = total_negative = 0

    def check_sampled(histories, observed, prefixes, positive, sampled):
        nonlocal seen_negative, total_negative
        negatives = sampled.ids[:, 1:]
        assert negatives.shape == (len(positive), 63)
        np.testing.assert_array_equal(sampled.ids[:, 0], positive)
        np.testing.assert_array_equal(
            sampled.blocked[:, 1:],
            (negatives == np.asarray(positive)[:, None]) | (negatives == np.asarray(observed)),
        )
        assert not sampled.blocked[:, 0].any()
        seen_negative += np.count_nonzero(sampled.counts[:, 1:])
        total_negative += negatives.size
        return original_loss(histories, observed, prefixes, positive, sampled)

    monkeypatch.setattr(rec, "_prefix_loss", check_sampled)
    rec.fit(train, seed=13)
    assert seen_negative / total_negative == pytest.approx(history_size / n_items, abs=0.02)
    assert rec.model.hist_logfreq_weight.item() > 0
    assert rec.model.hist_present_weight.item() > 0

    # Independent baskets; exactly 45% of held-out items are genuine repeats.
    n_eval = 200
    examples = [example(int(i < 90)) for i in range(n_eval)]
    histories, obs, targets = zip(*[(h, [b[1]], b[0]) for h, b in examples])
    pools = [catalog[catalog != row[0]].tolist() for row in obs]
    slates, _ = rec.generate_slates_batch(histories, obs, pools, k=k, batch_size=32)
    recall_at_5 = sum(target in slate for target, slate in zip(targets, slates)) / n_eval
    random_recall = k / (n_items - 1)
    print(f"Synthetic Recall@5={recall_at_5:.4f}, random={random_recall:.4f}")
    # One-sided 1% Hoeffding bound for independent random slates with one target.
    assert recall_at_5 > random_recall + math.sqrt(math.log(100) / (2 * n_eval))
