"""CPU-only Stage D mechanism contracts. All catalogs, embeddings and LMs are synthetic."""

from copy import deepcopy
from dataclasses import replace
from math import isfinite
import socket

import numpy as np
import pandas as pd
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from slate_basket.methods.registry import (
    METHOD_REGISTRY,
    STAGE_C_METHOD_REGISTRY,
    STAGE_D_METHOD_REGISTRY,
    formal_methods,
)
from slate_basket.models.base import PredictionRequest
from slate_basket.models.l1_independent.hstu import HSTUConfig, HSTUNextItemRecommender
from slate_basket.models.l1_independent.sasrec import SASRecConfig
from slate_basket.models.l4_generative.diger import DIGERConfig, DIGERRecommender, frqud_noise_scale
from slate_basket.models.l4_generative.etegrec import ETEGRecRecommender, symmetric_kl_loss
from slate_basket.models.l4_generative.t5_sid_backbone import T5SIDConfig
from slate_basket.models.l4_generative.tiger import NextItemFitConfig, _next_item_batches
from slate_basket.models.l5_llm import lc_rec
from slate_basket.models.l5_llm.lc_rec import LCRecConfig, LCRecRecommender, LCRecRQVAETokenizer, build_lc_rec_multitask_examples
from slate_basket.models.l5_llm.semantic_ids import strict_amazon_item_texts
from slate_basket.models.tokenizers.rq_vae import RQVAEConfig, disambiguate_codes


@pytest.fixture(scope="module", autouse=True)
def cpu_single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Stage D synthetic tests must not use the network")

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


def request(history=(0, 1, 3), pool=(4, 2, 5, 6), **metadata):
    return PredictionRequest("synthetic", "u", "request", "next", list(history), [], list(pool), "frozen",
                             metadata=metadata)


def test_hstu_causality_silu_and_r6a_batch_parity():
    torch.manual_seed(1)
    c = HSTUConfig(max_len=5, d_model=16, n_heads=2, n_layers=2, dropout=0, epochs=1, use_full_softmax=True)
    model = HSTUNextItemRecommender(7, c)
    model.fit_next_item_sequences({"u": [0, 1, 2, 3]}, seed=1, train_timestamps={"u": [1, 2, 3, 4]})
    model.model.eval()
    x = torch.tensor([[7, 7, 0, 1, 2]])
    future = torch.tensor([[7, 7, 0, 1, 5]])
    time = torch.tensor([[0., 0., 1., 2., 3.]])
    future_time = torch.tensor([[0., 0., 1., 2., 1000.]])
    with torch.no_grad():
        for block in model.model.blocks:
            # Turn on learned time bias so changing a future timestamp is a real perturbation.
            block.time_bias.weight.normal_()
        before, after = model.model(x, time), model.model(future, future_time)
        assert torch.equal(before[:, :-1], after[:, :-1])
        assert not torch.equal(before[:, -1], after[:, -1])
        states = model.model.item_emb(x) + model.model.pos_emb(torch.arange(c.max_len))
        _, weights = model.model.blocks[0](states, x.ne(7), return_attention=True)
        assert weights.triu(1).count_nonzero().item() == 0
        assert weights[..., :2].count_nonzero().item() == 0
        assert not torch.allclose(weights.sum(-1)[..., 2:], torch.ones_like(weights.sum(-1)[..., 2:]))
        assert weights.count_nonzero().item() > 0

    a, b = request(target_timestamp=999), request(history=(1,), history_timestamps=[3.])
    scores_a = model.score_next_item_request(a)
    assert model.time_bias_mode == "pos_only"
    assert scores_a == model.score_next_item_request(request(target_timestamp=1))
    scores_b = model.score_next_item_request(b)
    longer = request(history_timestamps=[1., 3., 10.])
    assert model.score_next_item_request(longer) != scores_a
    assert model.time_bias_mode == "pos_time"
    batch_a, batch_b = model.score_next_item_requests([a, b], excluded_by_request=[{5}, None])
    assert model.time_bias_mode == "mixed"
    assert batch_a[5] == -float("inf")
    assert model.score_next_item_request(a, {5}) == {i: -float("inf") if i == 5 else v for i, v in scores_a.items()}
    assert {i: v for i, v in batch_a.items() if i != 5} == pytest.approx(
        {i: v for i, v in scores_a.items() if i != 5}, rel=0, abs=1e-6)
    assert batch_b == pytest.approx(scores_b, rel=0, abs=1e-6)
    assert all(isfinite(score) for score in scores_b.values())


def test_hstu_refuses_unfitted_scores_and_recommendations_then_loads_trained_checkpoint(tmp_path):
    config = HSTUConfig(max_len=4, d_model=8, n_heads=2, n_layers=1, epochs=1)
    model = HSTUNextItemRecommender(7, config)
    req, path = request(), tmp_path / "hstu.pt"
    model.model.eval()
    with pytest.raises(ValueError, match="transition"):
        model.fit_next_item_sequences({"u": [0]})
    for call in (lambda: model.score_next_item_request(req), lambda: model.score_next_item_requests([req]),
                 lambda: model.recommend_next_item(req), lambda: model.save_checkpoint(path)):
        with pytest.raises(RuntimeError, match="Fit HSTU"):
            call()
    assert not path.exists()
    assert isfinite(model.fit_next_item_sequences({"u": [0, 1, 3, 4]})[0])
    model.save_checkpoint(path)
    loaded = HSTUNextItemRecommender.load_checkpoint(path)
    assert loaded.score_next_item_request(req) == model.score_next_item_request(req)
    assert loaded.recommend_next_item(req, excluded_items={2}) == model.recommend_next_item(req, excluded_items={2})
    assert all(item != 2 for item, _ in loaded.recommend_next_item(req, excluded_items={2}))


@pytest.mark.parametrize("sampling,full", [("uniform", False), ("in_batch", False), ("uniform", True)])
def test_hstu_training_uses_strictly_earlier_tied_prefixes(sampling, full, monkeypatch):
    c = HSTUConfig(max_len=5, d_model=8, n_heads=2, n_layers=1, dropout=0, batch_size=8, epochs=1,
                   negative_sampling=sampling, use_full_softmax=full)
    model = HSTUNextItemRecommender(7, c)
    captured = {}
    encode, objective = model._encode_histories, model._loss

    def record_histories(histories, times):
        captured["histories"] = list(zip(histories, times, strict=True))
        return encode(histories, times)

    def record_targets(states, targets):
        captured["targets"] = targets.tolist()
        return objective(states, targets)

    monkeypatch.setattr(model, "_encode_histories", record_histories)
    monkeypatch.setattr(model, "_loss", record_targets)
    seq = {"u": [0, 1, 2, 3, 4]}
    ts = {"u": [1, 1, 5, 5, 6]}
    losses = model.fit_next_item_sequences(seq, train_timestamps=ts, train_group_sizes={"u": (2, 2, 1)})
    assert len(losses) == 1 and isfinite(losses[0])
    assert dict(zip(captured["targets"], captured["histories"], strict=True)) == {
        2: ((0, 1), [1, 1]), 3: ((0, 1), [1, 1]), 4: ((0, 1, 2, 3), [1, 1, 5, 5])}
    with pytest.raises(ValueError, match="disagree"):
        model.fit_next_item_sequences(seq, train_timestamps=ts, train_group_sizes={"u": (1, 1, 1, 1, 1)})


def lc_catalog():
    titles = ["red lamp", "blue lamp", "desk mat", "green book", "black mat", "white book", "hidden title"]
    catalog = pd.DataFrame({"item_idx": range(7), "title": titles, "description": ["small item"] * 7,
                            "private_oracle": ["spec__poison"] * 7})
    sids = {0: (0, 0, 0, 0), 1: (0, 0, 0, 1), 2: (0, 0, 1, 0), 3: (0, 0, 1, 1),
            4: (0, 1, 0, 0), 5: (1, 0, 0, 0), 6: (1, 0, 0, 1)}
    train = {"u": [0, 1, 2, 3, 4], "v": [1, 2, 5]}
    return catalog, sids, train


def test_lc_rec_strict_core_three_tasks_and_ties():
    catalog, sids, train = lc_catalog()
    for name in ("spec__connector", "spec_size", "details", "tech1", "tech2", "also_view", "also_buy", "bought_together"):
        forbidden = catalog.assign(**{name: None})
        with pytest.raises(ValueError, match="Forbidden Amazon"):
            strict_amazon_item_texts(forbidden)
        with pytest.raises(ValueError, match="Forbidden Amazon"):
            build_lc_rec_multitask_examples(forbidden, sids, train)
    examples = build_lc_rec_multitask_examples(catalog, sids, train, train_group_sizes={"u": (2, 2, 1)})
    assert {e.task for e in examples} == {"sequential", "index_text", "asymmetric"}
    assert all("spec__" not in (e.prompt + e.response) and "hidden title" not in (e.prompt + e.response) for e in examples)
    assert any(e.task == "index_text" and e.response.startswith("red lamp") for e in examples)
    assert any(e.task == "index_text" and e.response.startswith("<s0_") for e in examples)
    assert any(e.task == "asymmetric" and e.response.startswith("<s0_") for e in examples)
    assert any(e.task == "asymmetric" and e.response.startswith("desk mat") for e in examples)
    tied_prefix = "<s0_0><s1_0><s2_0><s3_0> <s0_0><s1_0><s2_0><s3_1>"
    assert {e.response for e in examples if e.task == "sequential" and tied_prefix in e.prompt
            and e.prompt.endswith(f"{tied_prefix}\nNext item index:")} == {
                "<s0_0><s1_0><s2_1><s3_0>", "<s0_0><s1_0><s2_1><s3_1>"}


def test_lc_rec_caps_compact_examples_and_renders_only_when_batched(monkeypatch):
    catalog, sids, train = lc_catalog()
    # A very long history increases eligible transitions, but the cap stores
    # only offset triples and prompts render at the requested batch boundary.
    train["v"] *= 80
    rendered = []
    original = lc_rec.LCRecExample

    def trace(*args):
        example = original(*args)
        rendered.append(example)
        return example

    monkeypatch.setattr(lc_rec, "LCRecExample", trace)
    opts = {"max_examples": 5, "max_history": 3, "seed": 27, "train_group_sizes": {"u": (2, 2, 1)}}
    bounded = build_lc_rec_multitask_examples(catalog, sids, train, **opts)
    again = build_lc_rec_multitask_examples(catalog, sids, train, **opts)
    assert not rendered and len(bounded) == 5 and bounded.refs == again.refs
    assert len(bounded.refs) == 15 and len(bounded.seqs) == len(train)
    assert bounded[0] == again[0] and len(rendered) == 2
    base, tokenizer = tiny_qwen(False)
    recommender = LCRecRecommender(sids, model=base, tokenizer=tokenizer,
                                  config=LCRecConfig(epochs=2, batch_size=2, max_examples=5, max_history=3, lr=3e-4))
    rendered.clear()
    batch_sizes = []
    original_loss = recommender.training_loss

    def training_loss(batch):
        batch_sizes.append(len(batch))
        assert len(rendered) == sum(batch_sizes) and rendered[-len(batch):] == batch
        return original_loss(batch)

    monkeypatch.setattr(recommender, "training_loss", training_loss)
    losses = recommender.fit_next_item_sequences(train, items_df=catalog, seed=opts["seed"],
                                                 train_group_sizes=opts["train_group_sizes"])
    assert batch_sizes == [2, 2, 1] * 2 and len(losses) == 2 and all(map(isfinite, losses))


def test_lc_rec_four_level_sinkhorn_balances_and_breaks_collisions():
    torch.manual_seed(9)
    rq = LCRecRQVAETokenizer(RQVAEConfig(input_dim=4, n_levels=4, codebook_size=3, latent_dim=4, hidden_dims=()))
    f = torch.ones(11, 4)  # All items have the same nearest four-code path before Sinkhorn.
    greedy = np.asarray(rq.encode(f))
    balanced = rq.balanced_codes(f)
    assert balanced.shape == (11, 4)
    assert np.array_equal(greedy[:, :3], balanced[:, :3].numpy())
    old = np.bincount(greedy[:, -1], minlength=3)
    new = torch.bincount(balanced[:, -1], minlength=3)
    assert int(new.max() - new.min()) <= 1 < old.max() - old.min()
    assert torch.equal(balanced, rq.balanced_codes(f))
    sids = rq.item_sids(f, list(range(len(f))))
    assert len(set(sids.values())) == len(f)
    assert all(len(sid) == 4 for sid in sids.values())
    assert any(sid[-1] >= 3 for sid in sids.values())
    assert rq.item_sids(f.flip(0), reversed(range(len(f)))) == sids


def test_lc_rec_sinkhorn_preserves_noncolliders_and_balances_only_the_colliding_prefix():
    rq = LCRecRQVAETokenizer(RQVAEConfig(input_dim=2, n_levels=4, codebook_size=4, latent_dim=2, hidden_dims=()))
    with torch.no_grad():
        rq.encoder[0].weight.copy_(torch.eye(2))
        rq.encoder[0].bias.zero_()
        rq.codebooks[0].weight.copy_(torch.tensor([[0., 0.], [10., 0.], [20., 0.], [30., 0.]]))
        rq.codebooks[1].weight.zero_()
        rq.codebooks[2].weight.zero_()
        rq.codebooks[3].weight.copy_(torch.tensor([[0., 0.], [0., 1.], [0., 2.], [0., 3.]]))
    # Two unique prefixes, one three-way collision, and a unique full SID
    # inside that same three-token prefix that must reserve its final code.
    features = torch.tensor([[10., 3.], [20., 3.], [0., 0.], [0., 0.], [0., 0.], [0., 3.]])
    greedy = torch.from_numpy(rq.encode(features))
    balanced = rq.balanced_codes(features, batch_size=2)
    assert torch.equal(balanced[:, :3], greedy[:, :3])
    assert torch.equal(balanced[[0, 1, 5]], greedy[[0, 1, 5]])
    assert greedy[2:5, -1].tolist() == [0, 0, 0]
    assert sorted(balanced[2:5, -1].tolist()) == [0, 1, 2]
    assert len(set(rq.item_sids(features, range(6)).values())) == 6


def tiny_qwen(tied):
    words = ["[UNK]", "[PAD]", "[EOS]", "[USER]", "[BOT]", "Predict", "the", "item", "index", "history", "red",
             "lamp", "blue", "desk", "mat", "green", "book", "black", "white", "small", "|", ".", ":"]
    raw = Tokenizer(WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="[PAD]", eos_token="[EOS]", unk_token="[UNK]",
                                        additional_special_tokens=["[USER]", "[BOT]"],
                                        chat_template="[USER]{{ messages[0]['content'] }}[BOT]")
    config = Qwen2Config(vocab_size=len(tokenizer), hidden_size=16, intermediate_size=24, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=256,
                         attention_dropout=0., tie_word_embeddings=tied)
    return Qwen2ForCausalLM(config), tokenizer


@pytest.mark.parametrize("tied", [False, True])
def test_lc_rec_qwen_trainable_sid_rows_checkpoint_and_cached_r6a(tied, tmp_path):
    torch.manual_seed(4)
    catalog, sids, train = lc_catalog()
    base, tok = tiny_qwen(tied)
    base_state = deepcopy(base.state_dict())
    model = LCRecRecommender(sids, model=base, tokenizer=tok, config=LCRecConfig(lora_rank=2, lora_alpha=4))
    assert (model.sid_input_rows is model.sid_output_rows) is tied
    assert all(p.device.type == "cpu" for p in model.model.parameters())
    examples = build_lc_rec_multitask_examples(catalog, sids, train)
    for example in examples:
        ids, labels = model.encode_example(example)
        prompt = model._prompt_ids(example.prompt)
        assert len(ids) == len(labels) and ids[:len(prompt)] == prompt
        assert labels[:len(prompt)] == [-100] * len(prompt)
        assert labels[len(prompt):] == ids[len(prompt):] and labels[-1] == model.eos
    original_rows = base.get_output_embeddings().weight.detach().clone()
    sid_before = [p.detach().clone() for p in (model.sid_input_rows, model.sid_output_rows)]
    optimizer = torch.optim.AdamW(p for p in model.model.parameters() if p.requires_grad)
    model.training_loss(examples).backward()
    for p in (model.sid_input_rows, model.sid_output_rows):
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in model.model.named_parameters() if "lora_" in n)
    optimizer.step()
    for before, after in zip(sid_before, (model.sid_input_rows, model.sid_output_rows), strict=True):
        assert not torch.equal(before, after)
    assert torch.equal(original_rows, base.get_output_embeddings().weight)

    req = request(pool=(0, 1, 2, 3, 4, 5, 6))
    prefill_lengths = []
    hook = base.register_forward_pre_hook(lambda _module, _args, kw: prefill_lengths.append(kw["input_ids"].shape[1]),
                                          with_kwargs=True)
    try:
        exact = model.score_next_item_request(req)
    finally:
        hook.remove()
    assert len(prefill_lengths) == 5 and prefill_lengths[0] > 1 and prefill_lengths[1:] == [1] * 4
    prompt, _ = model._request(req, None)
    with torch.no_grad():
        for item, score in exact.items():
            tokens = model.target_tokens(item)
            ids = torch.tensor([[*prompt, *tokens[:-1]]])
            lp = model.model(input_ids=ids, use_cache=False).logits.float().log_softmax(-1)[0, -5:]
            teacher_forced = lp[torch.arange(5), torch.tensor(tokens)].double().sum().item()
            assert score == pytest.approx(teacher_forced, rel=0, abs=1e-6)
    excluded = {0, 3, 5}
    expected = {i: s for i, s in exact.items() if i not in excluded}
    assert model.score_next_item_request(req, excluded) == pytest.approx(expected, rel=0, abs=1e-6)
    assert dict(model.constrained_beam_search(req, 7, beam_width=7, excluded_items=excluded)) == pytest.approx(
        expected, rel=0, abs=1e-6)
    assert set(dict(model.constrained_beam_search(req, 7, beam_width=2, excluded_items=excluded))) <= expected.keys()
    path = tmp_path / "lc.pt"
    model.save_checkpoint(path)
    fresh, fresh_tok = tiny_qwen(tied)
    fresh.load_state_dict(base_state)
    restored = LCRecRecommender.load_checkpoint(path, model=fresh, tokenizer=fresh_tok)
    assert restored.score_next_item_request(req) == exact  # bitwise-identical on this CPU fixture


def test_lc_rec_fit_from_item_embeddings():
    torch.manual_seed(77)
    catalog, _, train = lc_catalog()
    base, tok = tiny_qwen(False)
    model = LCRecRecommender(model=base, tokenizer=tok, config=LCRecConfig(epochs=1, batch_size=8, lora_rank=2))
    features = torch.randn(len(catalog), 5)
    losses = model.fit_next_item_sequences(
        train, features, items_df=catalog, rqvae_config=RQVAEConfig(input_dim=5, n_levels=4, codebook_size=3,
                                                                   latent_dim=4, hidden_dims=()),
        tokenizer_fit=NextItemFitConfig(epochs=1, batch_size=4), train_group_sizes={"u": (2, 2, 1)})
    assert len(losses) == 1 and isfinite(losses[0])
    assert len(set(model.item_sids.values())) == len(catalog)
    assert set(model.score_next_item_request(request())) == {2, 4, 5, 6}


@pytest.fixture
def tiny_t5_catalog():
    torch.manual_seed(3)
    features = torch.randn(7, 16)
    features[6] = features[5]
    train = {"u": [0, 1, 2, 3, 4], "v": [4, 2, 1, 5, 6]}
    kwargs = {"tokenizer_config": RQVAEConfig(input_dim=16, latent_dim=6, codebook_size=3, hidden_dims=(12,)),
              "backbone_config": T5SIDConfig(d_model=16, d_ff=24, n_heads=2, d_kv=4, user_buckets=5, dropout=0.,
                                            n_encoder_layers=1, n_decoder_layers=1, max_history=4),
              "tokenizer_fit": NextItemFitConfig(epochs=1, batch_size=4),
              "fit_config": NextItemFitConfig(epochs=2, batch_size=8)}
    return train, features, kwargs


def _snapshot(module):
    return [p.detach().clone() for p in module.parameters()]


def _changed(module, before):
    return any(not torch.equal(a, b) for a, b in zip(before, module.parameters(), strict=True))


def _assert_wide_beam(model, req, excluded=None):
    exact = model.score_next_item_request(req, excluded)
    beam = model.constrained_beam_search(req, k=len(req.candidate_pool), beam_width=len(req.candidate_pool),
                                         excluded_items=excluded)
    assert dict(beam) == pytest.approx(exact, abs=1e-6, rel=0)
    assert [i for i, _ in beam] == sorted(exact, key=lambda i: (-exact[i], i))
    return exact


def test_etegrec_alternating_freeze_kl_reindex_and_checkpoint(tiny_t5_catalog, tmp_path):
    train, features, kwargs = tiny_t5_catalog
    model = ETEGRecRecommender(**kwargs)
    seqs = model.initialize(train, features)
    users, histories, targets = next(_next_item_batches(seqs, 8, 4, np.random.default_rng(1)))
    opt = torch.optim.AdamW([*model.tokenizer.parameters(), *model.backbone.parameters()])
    before_tok, before_gen = _snapshot(model.tokenizer), _snapshot(model.backbone)
    stats = model.optimization_step(users, histories, targets, opt, phase="tokenizer")
    assert stats["sia"] >= 0 and stats["psa"] > 0
    assert _changed(model.tokenizer, before_tok) and not _changed(model.backbone, before_gen)
    assert all(p.grad is None and not p.requires_grad for p in model.backbone.parameters())
    model.reindex_catalog()
    assert model.item_sids == disambiguate_codes(model.tokenizer.encode(features), list(range(7)))
    assert len(set(model.item_sids.values())) == 7 and model.item_sids[5][:-1] == model.item_sids[6][:-1]
    before_tok, before_gen = _snapshot(model.tokenizer), _snapshot(model.backbone)
    projection_before = _snapshot(model.backbone.sequence_projection)
    model.optimization_epoch([(users, histories, targets)], opt, phase="recommender")
    assert not _changed(model.tokenizer, before_tok) and _changed(model.backbone, before_gen)
    assert _changed(model.backbone.sequence_projection, projection_before)
    assert all(p.grad is None and not p.requires_grad for p in model.tokenizer.parameters())

    a = torch.randn(4, 3, 5, requires_grad=True)
    b = torch.randn_like(a)
    assert symmetric_kl_loss(a, a).item() == 0
    divergence = symmetric_kl_loss(a, b)
    assert divergence > 0 and torch.equal(divergence, symmetric_kl_loss(b, a))
    divergence.backward()
    assert symmetric_kl_loss(a - a.grad * 0.1, b) < divergence
    req = request()
    exact = _assert_wide_beam(model, req)
    assert _assert_wide_beam(model, req, {2, 5}) == pytest.approx({i: exact[i] for i in (4, 6)}, abs=1e-6, rel=0)
    path = tmp_path / "eteg.pt"
    model.save_checkpoint(path)
    restored = ETEGRecRecommender.load_checkpoint(path)
    assert restored.item_sids == model.item_sids
    assert restored.recommender_sid_version == restored.sid_version == model.sid_version
    assert restored.fit_config == model.fit_config and restored.tokenizer_fit == model.tokenizer_fit
    assert restored.score_next_item_request(req) == exact


def test_etegrec_fit_reindexes_between_phases(tiny_t5_catalog, monkeypatch):
    train, features, kwargs = tiny_t5_catalog
    model = ETEGRecRecommender(**kwargs)
    steps = []
    update, reindex = model.optimization_step, model.reindex_catalog

    def traced_step(*args, phase):
        steps.append(phase)
        return update(*args, phase=phase)

    def traced_reindex():
        steps.append("reindex")
        return reindex()

    monkeypatch.setattr(model, "optimization_step", traced_step)
    monkeypatch.setattr(model, "reindex_catalog", traced_reindex)
    assert all(map(isfinite, model.fit_next_item_sequences(train, features)))
    assert steps == ["reindex", "tokenizer", "reindex", "recommender"]


def test_etegrec_sia_scores_projected_history_against_the_shared_residual_codebooks(tiny_t5_catalog, monkeypatch):
    train, features, kwargs = tiny_t5_catalog
    model = ETEGRecRecommender(**kwargs)
    seqs = model.initialize(train, features)
    users, histories, targets = next(_next_item_batches(seqs, 8, 4, np.random.default_rng(1)))
    model.backbone.eval().requires_grad_(False)
    with torch.no_grad():
        latent, _, _ = model._sequence_states(users, histories, targets)
    projected, _, _ = model._sequence_alignment(users, histories, targets, freeze_backbone=True)
    assert latent.shape[-1] == model.tokenizer_config.latent_dim != model.backbone_config.d_model
    residual, expected = latent, []
    for book in model.tokenizer.codebooks:
        negative_distance = -(residual[:, None, :] - book.weight[None, :, :]).square().sum(-1)
        expected.append(negative_distance.log_softmax(-1))
        residual = residual - book(negative_distance.argmax(-1)).detach()
    torch.testing.assert_close(projected.log_softmax(-1), torch.stack(expected, dim=1))
    gradients = torch.autograd.grad(projected.square().mean(), tuple(book.weight for book in model.tokenizer.codebooks))
    assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in gradients)
    monkeypatch.setattr(model.tokenizer.encoder, "forward", lambda _: latent)
    item_logits, _, _ = model._item_alignment(model._item_features(targets))
    assert symmetric_kl_loss(projected, item_logits).item() == 0.
    assert symmetric_kl_loss(projected, item_logits.flip(-1)).item() > 0.


@pytest.mark.parametrize("epochs,expected_phases", [(4, ["tokenizer", "recommender", "recommender", "recommender"]),
                                                   (5, ["tokenizer", "recommender", "recommender", "tokenizer",
                                                        "recommender"])])
def test_etegrec_budget_ends_on_the_exact_published_sid_version(tiny_t5_catalog, monkeypatch, epochs, expected_phases):
    train, features, kwargs = tiny_t5_catalog
    kwargs["fit_config"] = replace(kwargs["fit_config"], epochs=1)
    model = ETEGRecRecommender(**kwargs)
    with pytest.raises(RuntimeError, match="at least two"):
        model.fit_next_item_sequences(train, features)
    assert model.backbone is None
    model.fit_config = replace(model.fit_config, epochs=epochs)
    observed = []
    run_epoch = model.optimization_epoch

    def traced_epoch(batches, optimizer, *, phase):
        observed.append((phase, model.sid_version, dict(model.item_sids)))
        return run_epoch(batches, optimizer, phase=phase)

    monkeypatch.setattr(model, "optimization_epoch", traced_epoch)
    assert len(model.fit_next_item_sequences(train, features)) == epochs
    assert [phase for phase, _, _ in observed] == expected_phases
    assert observed[-1] == ("recommender", model.recommender_sid_version, model.item_sids)
    assert model.sid_version == model.recommender_sid_version == 1 + expected_phases.count("tokenizer")
    assert model.item_sids == disambiguate_codes(model.tokenizer.encode(features), range(len(features)))
    assert model.score_next_item_request(request())


def test_etegrec_refuses_scoring_and_saving_until_frozen_sid_epoch_completes(tiny_t5_catalog, tmp_path):
    train, features, kwargs = tiny_t5_catalog
    model = ETEGRecRecommender(**kwargs)
    seqs = model.initialize(train, features)
    batch = next(_next_item_batches(seqs, 8, 4, np.random.default_rng(1)))
    opt = torch.optim.AdamW([*model.tokenizer.parameters(), *model.backbone.parameters()])
    req, path = request(), tmp_path / "eteg.pt"

    def assert_not_publishable():
        for call in (lambda: model.score_next_item_request(req), lambda: model.recommend_next_item(req),
                     lambda: model.save_checkpoint(path)):
            with pytest.raises(RuntimeError, match="final frozen SID version"):
                call()
        assert not path.exists()

    assert_not_publishable()
    model.optimization_epoch([batch], opt, phase="tokenizer")
    assert_not_publishable()
    with pytest.raises(RuntimeError, match="Re-index"):
        model.optimization_step(*batch, opt, phase="recommender")
    model.reindex_catalog()
    opt = torch.optim.AdamW(model.backbone.parameters())
    model.optimization_step(*batch, opt, phase="recommender")
    assert_not_publishable()  # A batch step is not a completed epoch.
    model.optimization_epoch([batch], opt, phase="recommender")
    assert model.score_next_item_request(req)
    model.save_checkpoint(path)
    assert ETEGRecRecommender.load_checkpoint(path).sid_version == model.recommender_sid_version


def test_etegrec_initializes_from_train_only_sasrec(tiny_t5_catalog):
    train, _, kwargs = tiny_t5_catalog
    sasrec = SASRecConfig(d_model=16, n_heads=2, n_layers=1, max_len=4, dropout=0, epochs=1)
    model = ETEGRecRecommender(**kwargs)
    model.initialize(train, sasrec_config=sasrec, train_group_sizes={"u": (2, 2, 1)})
    assert set(model.item_sids) == {i for seq in train.values() for i in seq}
    assert len(set(model.item_sids.values())) == len(model.item_sids)


def test_diger_rec_only_encoder_and_each_codebook_gradient_and_eval(tiny_t5_catalog, monkeypatch):
    train, features, kwargs = tiny_t5_catalog
    cfg = DIGERConfig(lambda_vq=0., lambda_recon=0., noise_scale=0.8, decay_steps=10.)
    model = DIGERRecommender(config=cfg, **kwargs)
    seqs = model.initialize(train, features)
    users, histories, targets = next(_next_item_batches(seqs, 8, 4, np.random.default_rng(1)))
    freq = torch.tensor([0., 1., 9., 20.])
    scale = frqud_noise_scale(freq, 0, cfg)
    assert scale[0] == scale[1] == 0. and 0. < scale[2] < scale[3]
    assert torch.equal(frqud_noise_scale(freq, 10, cfg), scale / 2.)
    model.tokenizer.train()
    model.backbone.train()
    assert all(p.grad is None for p in model.tokenizer.parameters())
    found = model.recommendation_loss(users, histories, targets)
    assert found["loss"] is found["recommendation_loss"]
    assert torch.isfinite(found["loss"])
    found["loss"].backward()
    for param in [*model.tokenizer.encoder.parameters(), *(book.weight for book in model.tokenizer.codebooks)]:
        assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.tokenizer.decoder.parameters())
    torch.optim.AdamW(model.tokenizer.parameters()).step()
    model.tokenizer.eval()
    model.backbone.eval()

    def no_gumbel(*args, **kwargs):
        pytest.fail("DIGER evaluation must not sample Gumbel noise")

    monkeypatch.setattr(torch, "rand_like", no_gumbel)
    # Noise-free straight-through forward is teacher forcing on exact hard SIDs.
    model.reindex_catalog()
    with torch.no_grad():
        st_ce = model.recommendation_loss(users, histories, targets)["loss"]
        hard_ce = model.backbone.training_loss(users, histories, targets)
        torch.testing.assert_close(st_ce, hard_ce, rtol=0, atol=1e-6)
        cached = torch.tensor([model.item_sids[i][:3] for i in range(len(features))])
        hard_a, _, _ = model._assign(features, cached)
        torch.manual_seed(4321)
        hard_b, _, _ = model._assign(features, cached)
        assert all(torch.equal(a, b) for a, b in zip(hard_a, hard_b, strict=True))
    req, excluded = request(), {2, 5}
    exact = _assert_wide_beam(model, req)
    torch.manual_seed(9876)
    assert model.score_next_item_request(req) == exact
    masked = _assert_wide_beam(model, req, excluded)
    assert masked == pytest.approx({i: v for i, v in exact.items() if i not in excluded}, rel=0, abs=1e-6)


def test_diger_hotspot_noise_changes_only_soft_gradients_and_cached_sids_stay_in_forward(tiny_t5_catalog, monkeypatch):
    train, features, kwargs = tiny_t5_catalog
    model = DIGERRecommender(config=DIGERConfig(lambda_vq=0., lambda_recon=0., noise_scale=4.), **kwargs)
    model.initialize(train, features)
    hot = 0
    cold = next(i for i, sid in model.item_sids.items() if sid[0] != model.item_sids[hot][0])
    hard = torch.tensor([model.item_sids[i][:3] for i in (hot, cold)])
    model.code_frequencies.zero_()
    model.code_frequencies[0, hard[0, 0]] = 40
    model.code_frequencies[0, hard[1, 0]] = 1
    draws = []

    def force_noise_on_alternative(logits):
        draws.append(logits.shape)
        u = torch.full_like(logits, 0.1)
        u[:, hard[1, 0]] = 0.9
        return u

    monkeypatch.setattr(torch, "rand_like", force_noise_on_alternative)
    book = model.tokenizer.codebooks[0].weight

    def assignments_and_gradients(training):
        model.tokenizer.train(training)
        w, _, _ = model._assign(features[[hot, cold]], hard)
        g = [torch.autograd.grad(w[0][row, hard[1, 0]], book, retain_graph=True)[0] for row in range(2)]
        return w, g

    plain, plain_grad = assignments_and_gradients(False)
    noisy, noisy_grad = assignments_and_gradients(True)
    assert draws == [torch.Size([1, model.tokenizer_config.codebook_size])]
    assert torch.equal(noisy_grad[1], plain_grad[1]) and not torch.allclose(noisy_grad[0], plain_grad[0])
    assert all(torch.equal(a, b) for a, b in zip(plain, noisy, strict=True))
    assert torch.equal(torch.stack([w.argmax(-1) for w in noisy], dim=1), hard)

    b = model.backbone.eval()
    users, histories, targets = ["u", "v"], [[hot, cold], [cold]], [cold, hot]
    source = b._padded([b.vocab.encoder_tokens(u, h, b.config.max_history) for u, h in zip(users, histories)], b.vocab.pad)
    labels = b._padded([b.vocab.target_tokens(i) for i in targets], -100)
    with torch.no_grad():
        reference = b.training_loss(users, histories, targets)
        captured = []
        hook = b.model.register_forward_pre_hook(lambda _m, _args, kw: captured.append(kw), with_kwargs=True)
        try:
            noisy_ce = model.recommendation_loss(users, histories, targets)["loss"]
        finally:
            hook.remove()
    assert len(draws) == 2 and len(captured) == 1
    assert torch.equal(captured[0]["inputs_embeds"], b.model.get_input_embeddings()(source))
    assert torch.equal(captured[0]["decoder_input_ids"], b._shift(labels))
    torch.testing.assert_close(noisy_ce, reference, rtol=0, atol=1e-6)


def test_diger_joint_train_then_eval(tiny_t5_catalog):
    train, features, kwargs = tiny_t5_catalog
    model = DIGERRecommender(**kwargs)
    assert all(map(isfinite, model.fit_next_item_sequences(train, features)))
    assert model.training_step == 2
    assert not model.tokenizer.training and not model.backbone.training
    assert model.item_sids == disambiguate_codes(model.tokenizer.encode(features), list(range(7)))


def test_stage_d_registry_is_separate():
    assert tuple(METHOD_REGISTRY) == (
        "Pop", "GP-TopFreq", "TIFU-KNN", "BCT", "SASRec", "MMR", "DPP", "Type-then-Item", "Pairwise-Greedy",
        "Coverage-Greedy", "AR-Gen", "TIGER-Set", "DMSG-H", "DDBC-H", "LLM-Rerank", "LLM-Cat->Item",
        "LLM-SID-Gen", "LLM-SID-Gen+CovRL", "AR-Static", "Pool-prefix@10")
    assert len(formal_methods()) == 18
    assert tuple(STAGE_C_METHOD_REGISTRY) == ("tiger_next", "letter_tiger_next", "sasrec_next")
    assert tuple(STAGE_D_METHOD_REGISTRY) == ("hstu_atomic_next", "lc_rec_qwen15_lora_next", "etegrec_next",
                                              "diger_frqud_fixed_next")
