"""Fast CPU contracts for the two conditional diffusion slate generators."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from slate_basket.models.base import BasketInstance
from slate_basket.models.l4_generative.ddbc_h import DDBCHConfig, DDBCHRecommender, _corrupt
from slate_basket.models.l4_generative.dmsg_h import DMSGConfig, DMSGRecommender


@pytest.fixture(scope="module", autouse=True)
def _single_torch_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def _configs():
    common = dict(d_model=16, n_heads=2, n_layers=1, dropout=0.0, batch_size=24, lr=0.005, epochs=12, patience=5)
    return DMSGConfig(**common, t_steps=12, n_infer_steps=4), DDBCHConfig(**common)


@pytest.fixture(params=[DMSGRecommender, DDBCHRecommender], ids=["dmsg", "ddbc"])
def rec(request):
    cfg = _configs()[request.param is DDBCHRecommender]
    return request.param(48, cfg, device="cpu")


def _synthetic():
    # Six disjoint basket motifs with equally frequent items. No target item
    # occurs in H, so the initialized repeat bonus cannot solve this dataset.
    motifs = [list(range(4 * group, 4 * group + 4)) for group in range(6)]
    train = [({24 + i: 3}, basket) for i, basket in enumerate(motifs)] * 24
    h = [{24 + i: 2} for i in range(len(motifs)) for _ in range(4)]
    o = [[item] for basket in motifs for item in basket]
    t = [set(basket) - {item} for basket in motifs for item in basket]
    return train, (h, o, t)


def test_fit_tuning_and_conditional_quality(rec, tmp_path):
    train, tuning = _synthetic()
    rec.fit(train, tuning, val_role="tuning", seed=29)
    h, o, t = tuning
    pools = [list(range(rec.n_items)) for _ in o]
    predictions = rec.generate_slates_batch(h, o, pools, k=10, batch_size=8)
    recall = np.mean([len(set(items) & target) / len(target) for items, target in zip(predictions, t)])
    # Analytic expected random Recall@10 from the same legal pool is 10/47.
    assert recall > 10 / 47 + 0.20, recall

    path = tmp_path / "diffusion.pt"
    rec.save(path)
    saved = type(rec).load(path, device="cpu")
    assert saved.cfg == rec.cfg and saved.seed == 29
    assert saved.generate_slates_batch(h, o, pools, k=10, batch_size=8) == predictions
    assert saved.generate_slates_batch(h, o, pools, k=10, batch_size=13) == predictions


def test_early_stop_restores_first_best_and_never_trains_on_tuning(rec, monkeypatch):
    train, tuning = _synthetic()
    rec.cfg = replace(rec.cfg, epochs=7, patience=2)
    for role in (None, "calibration", "selection", "test"):
        with pytest.raises(ValueError, match="val_role"):
            rec.fit(train[:2], tuning, val_role=role)
    with pytest.raises(ValueError, match="disjoint"):
        rec.fit(train[:2], ([{}], [[0]], [{0}]), val_role="tuning")

    states = []
    real_eval = rec._tuning_recall
    real_loss = rec._training_loss

    def tuning_metric(h, o, t):
        assert (o, t) == tuning[1:]
        recall = real_eval(h, o, t)
        assert 0 <= recall <= 1 and not rec.model.training
        states.append(rec.model.output_bias.detach().clone())
        return 0.5  # Tie in subsequent epochs; simulate a stalled Recall@10.

    def train_loss(h, o, t, rng):
        assert rec.model.training and torch.is_grad_enabled()
        assert all(set(obs) | set(target) == set(train[0][1]) for obs, target in zip(o, t))
        return real_loss(h, o, t, rng)

    monkeypatch.setattr(rec, "_tuning_recall", tuning_metric)
    monkeypatch.setattr(rec, "_training_loss", train_loss)
    rec.fit(train[:1], tuning, val_role="tuning", seed=11)
    assert len(states) == 3 and not torch.equal(states[0], states[-1])
    assert torch.equal(rec.model.output_bias, states[0])


@pytest.mark.parametrize("ties", [False, True])
def test_exact_prefixes_on_ragged_and_duplicate_pools(rec, ties):
    if ties:
        with torch.no_grad():
            for p in rec.model.parameters():
                p.zero_()
    histories = [{0: 4, 4: 2}, {}, {15: 2}]
    observed = [[0, 42, 0], [], [4, 7]]
    pools = [[0, *range(1, 21), 13, 42], list(range(47, -1, -1)), list(range(4, 37))]
    largest = rec.generate_slates_batch(histories, observed, pools, k=20, batch_size=2, seed=5)
    assert largest == rec.generate_slates_batch(histories, observed, pools, k=20, batch_size=2, seed=5)
    for k in (0, 1, 5, 10, 20):
        slates = rec.generate_slates_batch(histories, observed, pools, k=k, batch_size=2, seed=5)
        assert slates == [slate[:k] for slate in largest]
        for slate, pool, obs in zip(slates, pools, observed):
            assert len(slate) == len(set(slate)) == k
            assert set(slate) <= set(pool) - set(obs)
    with pytest.raises(ValueError, match="fewer than k"):
        rec.generate_slates_batch(histories[:1], observed[:1], [[0, 1, 1, 42]], k=2)
    with pytest.raises(ValueError, match="catalog"):
        rec.generate_slates_batch(histories[:1], observed[:1], [[1, rec.n_items]], k=1)
    assert rec.generate_slates_batch([], [], []) == []


def test_single_instance_reports_passes_and_ignores_targets(rec):
    instance = BasketInstance("toy", "u", "o", "mask", [4, 4, 15], [0], [1], list(range(48)), "pool")
    row = rec.recommend_slate(instance, k=10)
    assert row.slate == rec.generate_slates_batch([{4: 2, 15: 1}], [[0]], [instance.candidate_pool], 10)[0]
    assert row.slate == rec.recommend_slate(replace(instance, target_items=[31]), k=10).slate
    assert row.forward_passes == (1 + rec.cfg.n_infer_steps if isinstance(rec, DMSGRecommender) else 5)


def test_dmsg_fixed_slots_cosine_ddim_and_seeded_gaussian():
    cfg = _configs()[0]
    rec = DMSGRecommender(48, cfg, device="cpu")
    assert rec.model.sqrt_alpha[0] == 1 and rec.model.sqrt_noise[0] == 0
    assert torch.all(rec.model.sqrt_alpha[1:] < rec.model.sqrt_alpha[:-1])
    calls = []

    def hook(_module, inputs):
        x, step, _ctx = inputs
        calls.append((x.clone(), step.tolist()))

    handle = rec.model.register_forward_pre_hook(hook)
    h, o, pools = [{}, {}], [[0], [1]], [list(range(48))] * 2
    try:
        rec.generate_slates_batch(h, o, pools, k=1, seed=7)
        rec.generate_slates_batch(h, o, pools, k=20, seed=7)
        rec.generate_slates_batch(h, o, pools, k=20, seed=8)
    finally:
        handle.remove()
    n = cfg.n_infer_steps
    assert len(calls) == 3 * n and calls[0][0].shape == (2, cfg.n_slots, cfg.d_model)
    assert calls[0][1] == [cfg.t_steps] * 2
    assert all(torch.equal(calls[i][0], calls[n + i][0]) for i in range(n))
    assert not torch.equal(calls[0][0][0], calls[0][0][1])
    assert not torch.equal(calls[0][0], calls[2 * n][0])


@pytest.mark.parametrize("bank", [None, [0, 2, 4], [0, 3, 4]], ids=["exact", "sampled-hit", "sampled-miss"])
def test_dmsg_projection_masks_observations_and_inactive_slots(bank, monkeypatch):
    cfg = replace(_configs()[0], n_catalog_negatives=len(bank) if bank else 0)
    rec = DMSGRecommender(6, cfg, device="cpu")
    if bank:
        ids = bank + sorted(set(range(6)) - set(bank))
        monkeypatch.setattr(torch, "randperm", lambda _n, device: torch.tensor(ids, device=device))
    with torch.no_grad():
        rec.model.item_emb.weight.zero_()
        rec.model.output_bias.copy_(torch.tensor([40.0, 30.0, 1.0, 2.0, 3.0, 4.0]))
    clean = torch.ones(1, 2, cfg.d_model)
    target = torch.tensor([[2, 3]])
    observed = torch.tensor([[0, 1]])
    h = (torch.tensor([[2, 5]]), torch.tensor([[3.0, 0.0]]))
    loss = rec.model.projection_loss(clean, target, observed, h, torch.tensor([[True, False]]))
    eligible = [2] + [i for i in (bank or range(6)) if i not in {0, 1, 2}]
    bias = rec.model.output_bias[eligible].detach().clone()
    bias[0] += np.log1p(3) + 0.5
    torch.testing.assert_close(loss, bias.logsumexp(0) - bias[0])
    loss.backward()
    grad = rec.model.output_bias.grad
    assert torch.isfinite(grad).all() and not grad[:2].any()
    assert rec.model.hist_logfreq_weight.grad.abs() > 0


def test_ddbc_absorbing_corruption_and_typed_full_catalog_loss(monkeypatch):
    rng = np.random.default_rng(29)
    draws = [_corrupt([0, 1, 2, 3], rng) for _ in range(40)]
    assert {len(r) for r, _ in draws} == {0, 1, 2}
    assert all(not (set(r) & set(m)) and sorted(r + m) == [0, 1, 2, 3] for r, m in draws)
    assert _corrupt([3], rng) == ([], [3])

    rec = DDBCHRecommender(7, replace(_configs()[1], max_obs=1), device="cpu")
    assert rec.model.type_emb.num_embeddings == 4
    with torch.no_grad():
        rec.model.item_emb.weight.zero_()
        rec.model.output_bias.copy_(torch.tensor([40.0, 30.0, 20.0, 1.0, 2.0, 3.0, 4.0]))
    seen = []
    encode = rec.model.encode_context

    def spy(toks, types, freqs):
        seen.append((toks.tolist(), types.tolist()))
        return encode(toks, types, freqs)

    monkeypatch.setattr(rec.model, "encode_context", spy)
    # O's truncated item 1 is absent from the context but still blocked in the loss.
    h = [rec._prepare_history({3: 3, 5: 1}, 2), rec._prepare_history({}, 2)]
    loss = rec._masked_loss(h, [[0, 1], [0, 1]], [[2], [2]], [[3, 4], [6]], torch.tensor([2/3, 1/2]))
    assert seen[0][0][0] == [3, 5, 0, 2] and seen[0][1][0] == [1, 1, 2, 3]
    first = torch.tensor([1 + np.log1p(3) + 0.5, 2, 3 + np.log1p(1) + 0.5, 4], dtype=torch.float32)
    second = torch.tensor([1.0, 2.0, 3.0, 4.0])
    torch.testing.assert_close(loss, (first.logsumexp(0) - first[:2].mean() + second.logsumexp(0) - second[-1]) / 2)
    loss.backward()
    assert torch.isfinite(rec.model.output_bias.grad).all() and not rec.model.output_bias.grad[:3].any()


def test_ddbc_commits_two_items_per_forward():
    rec = DDBCHRecommender(48, _configs()[1], device="cpu")
    calls = []

    def hook(_module, inputs):
        _, prefix, ratio = inputs
        calls.append((prefix.tolist(), ratio.tolist()))

    handle = rec.model.register_forward_pre_hook(hook)
    try:
        slates = rec.generate_slates_batch([{}, {}], [[0], [1]], [list(range(48))] * 2, k=20)
    finally:
        handle.remove()
    assert len(calls) == 10
    for i, (prefix, ratio) in enumerate(calls):
        assert prefix == [slate[:2*i] for slate in slates]
        assert ratio == pytest.approx([1 - i/10] * 2)
