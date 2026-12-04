"""Fast CPU checks for history-regularized BCT and the shared AR predictor."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from slate_basket.models.l1_independent.bct import BCTConfig, BCTRecommender
from slate_basket.models.l4_generative.ar_diagnostics import (
    ar_joint_coverage_select,
    ar_marginal_coverage_select,
    ar_marginal_topk_select,
)
from slate_basket.models.l4_generative.ar_gen import ARGenConfig, ARGenRecommender


@pytest.fixture(scope="module", autouse=True)
def _single_torch_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def _check_slate(slate, pool, k, obs=()):
    assert len(slate) == len(set(slate)) == k
    assert set(slate).issubset(pool)
    assert set(slate).isdisjoint(obs)
    assert all(type(item) is int for item in slate)


@pytest.mark.parametrize("full_softmax", [True, False])
def test_bct_history_dropout_regularizes_and_keeps_legacy_checkpoints(tmp_path, full_softmax):
    cfg = BCTConfig(d_model=8, n_heads=2, n_layers=1, dropout=0.0,
                    hist_res_dropout=1.0, hist_weight_decay=1e-2, epochs=1, batch_size=2,
                    use_full_softmax=full_softmax, n_negatives=4)
    rec = BCTRecommender(8, cfg, device="cpu")
    model = rec.model
    ctx = torch.randn(2, cfg.d_model)
    hist_ids = torch.tensor([[1, 3], [2, 4]])
    counts = torch.tensor([[4.0, 1.0], [8.0, 2.0]])
    model.train()
    torch.testing.assert_close(model.score_items(ctx, hist_ids, counts), model.score_items(ctx, hist_ids))
    torch.testing.assert_close(model.score_all_catalog_tensors(ctx, hist_ids, counts), model.score_all_catalog_tensors(ctx))
    model.eval()
    expected = torch.log1p(counts) + 0.5
    torch.testing.assert_close(model.score_items(ctx, hist_ids, counts) - model.score_items(ctx, hist_ids), expected)
    torch.testing.assert_close(
        (model.score_all_catalog_tensors(ctx, hist_ids, counts) - model.score_all_catalog_tensors(ctx))
        .gather(1, hist_ids), expected,
    )

    train = [({1: 4, 3: 1}, [1, 2, 5]), ({2: 8, 4: 2}, [2, 3, 6])]
    rec.fit(train, seed=13)
    # p=1 removes residual task gradients entirely; disabling L2 leaves the
    # task-independent AdamW shrinkage only, a much smaller update.
    assert model.hist_logfreq_weight.item() < 0.999
    assert model.hist_present_weight.item() < 0.499
    h, o, pool = [{1: 4, 3: 1}], [[2]], [[1, 3, 4, 5]]
    scores = rec.score_batch_candidates(h, o, pool)
    path = tmp_path / "bct.pt"
    rec.save(path)
    saved = BCTRecommender.load(path, device="cpu")
    assert saved.cfg.hist_res_dropout == 1.0
    np.testing.assert_array_equal(saved.score_batch_candidates(h, o, pool), scores)

    legacy = torch.load(path, weights_only=True)
    del legacy["cfg"]["hist_res_dropout"], legacy["cfg"]["hist_weight_decay"]
    torch.save(legacy, path)
    restored = BCTRecommender.load(path, device="cpu")
    assert restored.cfg.hist_res_dropout == 0.35
    assert restored.cfg.hist_weight_decay == 1e-2
    np.testing.assert_array_equal(restored.score_batch_candidates(h, o, pool), scores)


def _ar(**kwargs):
    return ARGenRecommender(9, ARGenConfig(d_model=8, n_heads=2, n_layers=1, dropout=0.0, **kwargs), device="cpu")


def test_argen_prefix_loss_masks_all_observed_and_generated_but_not_eos():
    ar = _ar(max_obs=1)
    assert (ar.eos_id, ar.pad_id) == (9, 10)
    assert ar.model.type_emb.num_embeddings == 4
    with torch.no_grad():
        ar.model.item_emb.weight.zero_()
        ar.model.output_bias.copy_(torch.arange(10, dtype=torch.float32) / 5)
    # Intermediate step has two positives; terminal step has only EOS. A
    # truncated observed token (1) is still excluded from the denominator.
    loss = ar._prefix_loss([{}, {}], [[0, 1], []], [[2], [3, 4]], [[3, 4], [ar.eos_id]])
    bias = ar.model.output_bias.detach()
    intermediate = bias[3:].logsumexp(0) - bias[[3, 4]].mean()
    terminal = bias[[0, 1, 2, 5, 6, 7, 8, 9]].logsumexp(0) - bias[9]
    torch.testing.assert_close(loss, (intermediate + terminal) / 2)
    loss.backward()
    assert ar.model.output_bias.grad is not None
    assert torch.isfinite(ar.model.output_bias.grad).all()


def test_argen_history_residual_matches_bct_leaves_eos_unchanged_and_roundtrips(tmp_path):
    ar = _ar(hist_res_dropout=1.0)
    bct = BCTRecommender(9, BCTConfig(d_model=8, n_heads=2, n_layers=1), device="cpu")
    assert ARGenConfig().hist_res_dropout == bct.cfg.hist_res_dropout == 0.35
    assert ar.cfg.hist_weight_decay == bct.cfg.hist_weight_decay == 1e-2
    ctx = torch.zeros((1, ar.cfg.d_model))
    ids = torch.tensor([[2, ar.eos_id, ar.pad_id]])
    counts = torch.tensor([[4.0, 999.0, 999.0]])
    expected = bct.model.eval().score_all_catalog_tensors(ctx, ids, counts)
    ar.model.train()
    torch.testing.assert_close(ar.model.score_catalog(ctx, ids, counts), ar.model.score_catalog(ctx))
    ar.model.eval()
    logits = ar.model.score_catalog(ctx, ids, counts)
    torch.testing.assert_close(logits[:, :ar.eos_id], expected)
    torch.testing.assert_close(logits[:, ar.eos_id], ar.model.score_catalog(ctx)[:, ar.eos_id])

    h, o, pool = [{2: 4, ar.eos_id: 999, ar.pad_id: 999}], [[]], [[2, 3]]
    with torch.no_grad():
        ar.model.item_emb.weight.zero_()  # Isolate the linear residual from the encoder.
        torch.testing.assert_close(
            ar._prefix_loss(h, o, [[]], [[ar.eos_id]]), logits.logsumexp(1).mean(),
        )
        ar.model.hist_logfreq_weight.fill_(80.0)
        ar.model.hist_present_weight.fill_(0.7)
        ar.model.output_bias[3] = 10.0
        ar.model.output_bias[ar.eos_id] = 40.0

    scores = ar.score_static_batch(h, o, pool)
    np.testing.assert_allclose(scores, [[80 * math.log1p(4) + 0.7, 10.0]], rtol=1e-6)
    path = tmp_path / "ar_history.pt"
    ar.save(path)
    restored = ARGenRecommender.load(path, device="cpu")
    assert restored.cfg == ar.cfg
    np.testing.assert_array_equal(restored.score_static_batch(h, o, pool), scores)
    assert restored.generate_slates_batch(h, o, pool, k=1)[0] == [[2]]
    # Sample item 2 first. With no unseen history item remaining, EOS beats item 3.
    assert restored.sample_missing_sets_batch(h, o, pool, n_samples=4, max_steps=2) == [[[2]] * 4]


def test_argen_fit_prepares_each_history_once_and_regularizes_residual():
    class CountingHistory(dict):
        item_reads = 0

        def items(self):
            self.item_reads += 1
            return super().items()

    train_h = CountingHistory({1: 2, 2: 4})
    tune_h = CountingHistory({2: 3})
    ar = _ar(epochs=2, batch_size=1, hist_res_dropout=1.0)
    ar.fit([(train_h, [1, 2, 3])], ([tune_h], [[3]], [{2}]))
    assert train_h.item_reads == tune_h.item_reads == 1
    # With the residual always dropped, L2 is the only gradient on these weights.
    assert ar.model.hist_logfreq_weight.item() < 0.999
    assert ar.model.hist_present_weight.item() < 0.499


def test_argen_fit_roundtrip_static_decode_and_sampling(tmp_path, monkeypatch):
    ar = _ar(epochs=2, batch_size=3)
    train = [({1: 3, 2: 1}, [1, 3, 4, 7]), ({2: 2}, [2, 3, 5]), ({}, [3, 6, 8])] * 3
    h = [{1: 2, 5: 1}, {}]
    o = [[1, 3], []]
    val = (h, o, [{4, 7}, {2, 6}])
    with pytest.raises(ValueError, match="val_role"):
        ar.fit(train, val, val_role="selection")
    with pytest.raises(ValueError, match="disjoint"):
        ar.fit(train, (h, o, [{1, 4}, {2}]))

    prefixes_seen = {"terminal": False, "intermediate": False, "tuning": False}
    original = ar._prefix_loss

    def check_prefixes(hist, observed, prefixes, positives):
        if not ar.model.training:
            prefixes_seen["tuning"] = True
        for obs, prefix, target in zip(observed, prefixes, positives):
            assert set(obs).isdisjoint(prefix)
            assert (set(obs) | set(prefix)).isdisjoint(target)
            if ar.eos_id in target:
                assert target == [ar.eos_id]
                prefixes_seen["terminal"] |= ar.model.training
            else:
                prefixes_seen["intermediate"] |= ar.model.training
        return original(hist, observed, prefixes, positives)

    monkeypatch.setattr(ar, "_prefix_loss", check_prefixes)
    ar.fit(train, val, seed=13, val_role="tuning")
    assert all(prefixes_seen.values())

    pools = [[2, 1, 4, 5, 6, 5], [2, 5, 6]]  # O, duplicate and ragged columns are masked.
    static = ar.score_static_batch(h, o, pools)
    assert static.shape == (2, 6)
    assert np.isfinite(static[0, [0, 2, 3, 4]]).all()
    assert np.isneginf(static[0, [1, 5]]).all()
    assert np.isneginf(static[1, 3:]).all()
    path = tmp_path / "ar_gen.pt"
    ar.save(path)
    restored = ARGenRecommender.load(path, device="cpu")
    assert restored.seed == 13 and restored.cfg == ar.cfg
    np.testing.assert_array_equal(restored.score_static_batch(h, o, pools), static)
    np.testing.assert_allclose(restored.score_static_batch(h, [o[0][::-1], []], pools), static, atol=1e-6)

    for width in (1, 2, 4):
        slates, log_probs = restored.generate_slates_batch(h, o, pools, k=3, beam_width=width)
        for slate, pool, obs in zip(slates, pools, o):
            _check_slate(slate, pool, 3, obs)
        assert len(log_probs) == len(slates) and all(math.isfinite(lp) and lp <= 0 for lp in log_probs)
        if width == 1:
            assert [slate[0] for slate in slates] == [pool[i] for pool, i in zip(pools, static.argmax(axis=1))]
            shorter, _ = restored.generate_slates_batch(h, o, pools, k=2)
            assert shorter == [slate[:2] for slate in slates]
    with pytest.raises(ValueError, match="fewer than k"):
        restored.generate_slates_batch(h, o, pools, k=4)

    def sample():
        return restored.sample_missing_sets_batch(h, o, pools, n_samples=7, max_steps=2, seed=19, batch_size=4)

    draws = sample()
    assert draws == sample()
    assert len(draws) == len(pools)
    for samples, pool, obs in zip(draws, pools, o):
        assert len(samples) == 7
        for draw in samples:
            assert len(draw) <= 2
            _check_slate(draw, pool, len(draw), obs)


def test_argen_eos_is_active_only_for_sampling():
    ar = _ar()
    with torch.no_grad():
        ar.model.output_bias[ar.eos_id] = 1000.0
    assert ar.sample_missing_sets_batch([{}], [[0]], [[0, 1, 2]], n_samples=4) == [[[]] * 4]
    slate, _ = ar.generate_slates_batch([{}], [[0]], [[0, 1, 2]], k=2)
    _check_slate(slate[0], [1, 2], 2)
    with torch.no_grad():
        ar.model.output_bias[ar.eos_id] = -1000.0
    draws = ar.sample_missing_sets_batch([{}, {}], [[0], []], [[0, 1, 2], []], n_samples=4, max_steps=4)
    assert len(draws[0]) == 4 and all(set(draw) == {1, 2} and len(draw) == 2 for draw in draws[0])
    assert draws[1] == [[]] * 4


def test_argen_beam_can_recover_a_better_conditional_path(monkeypatch):
    ar = _ar()

    def fake_logits(base, prefix, embeddings, bias):
        if prefix.shape[2] == 0:
            return torch.tensor([[[2.0, 1.9, -8.0]]])
        out = torch.zeros((*prefix.shape[:2], 3))
        out[..., 2] = 10.0 * (prefix[..., 0] == 1)
        return out

    monkeypatch.setattr(ar, "_pool_logits", fake_logits)
    greedy, greedy_score = ar.generate_slates_batch([{}], [[]], [[0, 1, 2]], k=2)
    beam, beam_score = ar.generate_slates_batch([{}], [[]], [[0, 1, 2]], k=2, beam_width=2)
    assert greedy[0][0] == 0 and beam == [[1, 2]]
    assert beam_score[0] > greedy_score[0]


def _covered_count(slate, categories, samples):
    return sum(len({categories[item] for item in set(slate).intersection(sample)}) for sample in samples)


def test_ar_selectors_improve_coverage_with_correlated_anchors():
    pool = np.array([10, 11, 12, 20, 30])
    cats = np.array([0, 0, 0, 1, 2])
    by_item = dict(zip(pool, cats))
    samples = [[10, 11, 12, 999]] * 60 + [[20, 20]] * 18 + [[30]] * 17 + [[]] * 5
    top = ar_marginal_topk_select(pool, samples, k=3)
    marginal = ar_marginal_coverage_select(pool, cats, samples, k=3)
    joint = ar_joint_coverage_select(pool, by_item, samples, k=3)
    for slate in (top, marginal, joint):
        _check_slate(slate, pool, 3)
    assert top == [10, 11, 12]
    assert [_covered_count(s, by_item, samples) for s in (top, marginal, joint)] == [60, 78, 95]


def test_ar_joint_pairwise_swap_strictly_improves_greedy():
    pool = [0, 1, 2]
    cats = {i: 0 for i in pool}
    samples = [[0, 1]] * 3 + [[1]] * 2 + [[0, 2]] * 3 + [[2]] * 2
    greedy = ar_joint_coverage_select(pool, cats, samples, k=2, max_swap_passes=0)
    swapped = ar_joint_coverage_select(pool, cats, samples, k=2)
    assert greedy == [0, 1]
    assert set(swapped) == {1, 2}
    assert _covered_count(greedy, cats, samples) == 8
    assert _covered_count(swapped, cats, samples) == 10
