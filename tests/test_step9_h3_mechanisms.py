"""Executable Step 9 contracts; all data and checkpoints here are synthetic."""

from itertools import combinations
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from slate_basket.analysis.study3_h3_mechanisms import (
    TrainingLift, assign_lift_deciles, coverage_count, draw_bitsets, exact_joint_coverage,
    tost_equivalence, user_cluster_bootstrap, weighted_coverage_select,
)
from slate_basket.evaluation.slate_store import save_slates
from slate_basket.models.l1_independent.bct import BCTConfig, BCTRecommender
from slate_basket.models.l3_rerank.coverage_greedy import coverage_greedy_select
from slate_basket.models.l4_generative.ar_gen import ARGenConfig, ARGenRecommender
from slate_basket.models.l4_generative.ar_variants import ARVariant, VARIANTS, constrained_decode


@pytest.fixture(autouse=True)
def cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def config():
    return ARGenConfig(d_model=8, n_heads=2, n_layers=1, dropout=0., batch_size=2,
                       epochs=1, patience=1, max_hist=4, max_obs=4, max_hist_res=8)


@pytest.mark.parametrize("variant", VARIANTS)
def test_ar_variant_fit_forward_decode_and_checkpoint(variant, tmp_path):
    torch.manual_seed(13)
    cats = {i: i % 3 for i in range(9)}
    rec = ARVariant(9, variant, config(), "cpu", cats)
    train = [({0: 2, 8: 1}, [0, 1, 2, 3]), ({1: 2}, [1, 3, 5])]
    tuning = ([{0: 1, 7: 2}], [[0, 1]], [{2, 5, 8}])
    with pytest.raises(ValueError, match="tuning"):
        rec.fit(train, tuning, val_role="calibration")
    rec.fit(train, tuning, val_role="tuning")
    h, obs, pool = {2: 1, 3: 4}, [0, 2], [0, 1, 2, 3, 3, 4, 5, 6]
    assert all(torch.isfinite(x).all() for x in rec.model.parameters())

    def decode(model):
        if variant == "ar_cat":
            return model.decode_categories(h, obs, pool, list(range(len(pool))), k=5)[0]
        return constrained_decode(model, h, obs, pool, cats, k=5)

    slate = decode(rec)
    assert len(slate) == len(set(slate)) == 5
    assert set(slate) <= set(pool) - set(obs)
    if variant != "ar_cat":
        plain = ARGenRecommender(9, config(), "cpu")
        assert {k: v.shape for k, v in rec.model.state_dict().items()} == {
            k: v.shape for k, v in plain.model.state_dict().items()
        }
    with pytest.raises(ValueError, match="own step9 path"):
        rec.save(tmp_path / "ar_gen_seed13.pt")
    path = tmp_path / "step9" / f"{variant}_seed13.pt"
    rec.save(path)
    assert decode(ARVariant.load(path, "cpu")) == slate


def test_item_ablation_excludes_context_and_history_residual():
    pool, cats = [2, 3, 4, 5], dict.fromkeys(range(7), 0)
    no_o = ARVariant(7, "ar_no_o", config(), "cpu")
    no_h = ARVariant(7, "ar_no_h", config(), "cpu")
    h1, h2 = {1: 2, 2: 4}, {3: 90, 4: 5}
    assert no_o._context([h1], [[0]])[0].equal(no_o._context([h1], [[1]])[0])
    assert np.array_equal(no_o.score_static_batch([h1], [[0]], [pool]),
                          no_o.score_static_batch([h1], [[1]], [pool]))
    assert constrained_decode(no_o, h1, [0], pool, cats, k=3) == constrained_decode(no_o, h1, [1], pool, cats, k=3)
    assert np.array_equal(no_h.score_static_batch([h1], [[1]], [pool]),
                          no_h.score_static_batch([h2], [[1]], [pool]))
    assert constrained_decode(no_h, h1, [1], pool, cats, k=3) == constrained_decode(no_h, h2, [1], pool, cats, k=3)
    for rec, first, second in (
        (no_o, ([h1], [[0]]), ([h1], [[1]])),
        (no_h, ([h1], [[0]]), ([h2], [[0]])),
    ):
        rec.model.eval()
        assert torch.equal(rec._prefix_loss(*first, [[2]], [[3, 4]]),
                           rec._prefix_loss(*second, [[2]], [[3, 4]]))
    assert ARVariant.fixed_prefix([5, 3], [1, 2], 7) == ARVariant.fixed_prefix([2, 1], [3, 5], 7)
    assert ARVariant.fixed_prefix([5, 3, 1], [7], 7) == ([1, 3, 5], [7])


def test_category_fallback_names_exhaustion_and_uses_bct_order(monkeypatch):
    rec = ARVariant(6, "ar_cat", config(), "cpu", {0: 0, 1: 0, 2: 1, 3: 1, 4: 2, 5: 2})
    prefixes = []

    def logits(base, prefix, embeddings, bias):
        prefixes.append(prefix.flatten().tolist())
        return torch.tensor([[[9., 1., 0.]]])

    monkeypatch.setattr(rec, "_pool_logits", logits)
    slate, fallback = rec.decode_categories({}, [0], [0, 1, 2, 3, 4], [100., 0., 3., 5., 4.], k=3)
    assert slate == [1, 3, 4]
    assert prefixes == [[], [6], [6, 6]]
    assert [(a.slot, a.predicted_category, a.chosen_item) for a in fallback] == [(2, 0, 3), (3, 0, 4)]
    assert all(a.reason == "predicted_category_exhausted" for a in fallback)
    slate, fallback = rec.decode_categories({}, [0], [2, 3, 4], [1., 3., 5.], k=1)
    assert slate == [4] and fallback[0].reason == "predicted_category_absent_from_legal_pool"


def test_frozen_decoding_and_coverage_bonus(monkeypatch):
    ar = ARGenRecommender(7, config(), "cpu")
    pool = [0, 1, 2, 3, 4]
    cats = {0: 0, 1: 0, 2: 0, 3: 1, 4: 2}

    def logits(base, prefix, embeddings, bias):
        return torch.arange(embeddings.shape[1], 0, -1, dtype=torch.float32).view(1, 1, -1).expand(
            1, prefix.shape[1], -1).clone()

    monkeypatch.setattr(ar, "_pool_logits", logits)
    base = ar.generate_slates_batch([{}], [[0]], [pool], k=3)[0][0]
    assert constrained_decode(ar, {}, [0], pool, cats, k=3, alpha=0) == base == [1, 2, 3]
    assert constrained_decode(ar, {}, [0], pool, cats, k=3, alpha=4) == [1, 3, 4]
    for beam in (1, 2, 4):
        s = constrained_decode(ar, {}, [0], pool, cats, k=3, beam=beam, omit_observed=True)
        assert len(set(s)) == 3 and set(s) <= set(pool[1:])
    with pytest.raises(ValueError):
        constrained_decode(ar, {}, [], pool, cats, k=3, alpha=-1)


def test_exact_optimizer_matches_brute_force_and_beats_greedy_trap():
    cats = dict.fromkeys(range(3), 0)
    samples = [[0, 1], [0, 1], [0, 2], [0, 2], [1], [2]]
    result = exact_joint_coverage(range(3), cats, samples, k=2)
    assert set(result.slate) == {1, 2}
    assert result.objective_count == result.upper_bound_count == 6 and result.optimality_gap == 0.0
    rng = np.random.default_rng(13)
    for nc in (1, 3, 8):
        for _ in range(7):
            pool = list(range(8))
            cats = dict(zip(pool, rng.integers(nc, size=len(pool))))
            samples = [np.flatnonzero(rng.random(len(pool)) < .25).tolist() for _ in range(11)]
            bits = draw_bitsets(pool, samples)
            for k in (0, 1, 3, 5, 8):
                result = exact_joint_coverage(pool, cats, samples, k=k)
                optimum = max(coverage_count(s, cats, bits) for s in combinations(pool, k))
                assert len(set(result.slate)) == k
                assert coverage_count(result.slate, cats, bits) == optimum
                assert result.objective_count == result.upper_bound_count == optimum
                assert result.optimality_gap == 0.0


def test_tost_requires_both_p_value_and_strict_bootstrap_bounds():
    x = np.linspace(-.004, .004, 80)
    result = tost_equivalence(x, -.001, .001)
    assert result["tost_equivalent_at_1pp"] and result["tost_p_max"] < .05
    for lo, hi in ((-.011, .001), (-.001, .01), (-.01, .001)):
        assert not tost_equivalence(x, lo, hi)["tost_equivalent_at_1pp"]
    assert not tost_equivalence(x + .011, -.001, .001)["tost_equivalent_at_1pp"]
    assert not tost_equivalence([0.], 0., 0.)["tost_equivalent_at_1pp"]
    assert tost_equivalence([0., 0.], 0., 0.)["tost_equivalent_at_1pp"]
    stats, means = user_cluster_bootstrap(["a", "a", "b"], [.1, .3, 0])
    assert means.tolist() == pytest.approx([.2, 0.])
    assert stats["mean"] == pytest.approx(.1)


def test_lift_uses_train_only_with_explicit_support_and_tie_break():
    cats = {0: 0, 1: 0, 2: 1, 3: 2, 4: 3}
    train = pd.DataFrame({"split": ["train"] * 4, "items": [[0, 1, 2], [0, 1, 2], [0], [2]]})
    heldout = pd.DataFrame({"split": ["val", "test"] * 10, "items": [[0, 1, 3], [4, 2]] * 10})
    same = pd.concat([train, heldout], ignore_index=True)
    first, second = [TrainingLift(orders, cats, [0, 1, 4], min_support=2) for orders in (train, same)]
    a = second.score([0, 1], [2, 3])
    assert a == first.score([0, 1], [2, 3])
    assert a.order == "triple" and a.supported_queries == 1
    assert a.log_lift == pytest.approx(np.log((2 + 1) * (4 + 4) / ((2 + 2) * (3 + 2))))
    assert second.score([0, 4], [2]).order == "pair"
    unsupported = second.score([4], [2])
    assert unsupported.log_lift is None and unsupported.order == "insufficient_support"
    tied = [a] * 10 + [unsupported]
    assert assign_lift_deciles(tied, list(range(11))) == [*(f"D{i}" for i in range(1, 11)), "insufficient_support"]
    assert assign_lift_deciles(tied, list(reversed(range(11))))[0] == "D10"


def test_coverage_weight_endpoints_match_expected_hits_and_coverage():
    p, cats, pool = np.array([.9, .8, .7]), np.array([0, 0, 1]), np.array([3, 4, 5])
    assert weighted_coverage_select(pool, p, cats, weight=0, k=2) == [3, 4]
    assert weighted_coverage_select(pool, p, cats, weight=1, k=2) == coverage_greedy_select(pool, p, cats, k=2)


def test_cli_artifacts_appendix_and_receipts_on_tiny_panel(tmp_path, monkeypatch):
    """Exercise serialized results, actual dual AR sampling, frontiers and receipt checks."""
    script = Path(__file__).resolve().parents[1] / "scripts" / "17_run_ar_mechanisms.py"
    runner = runpy.run_path(str(script))
    monkeypatch.setitem(runner["Paths"].__init__.__globals__, "ROOT", tmp_path)
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.delenv("EXPCTL_SLURM_JOB_ID", raising=False)
    paths = runner["Paths"]("online_retail_ii")
    paths.proc.mkdir(parents=True)
    paths.pool.parent.mkdir(parents=True)
    paths.ckpt.mkdir(parents=True)
    mapping = {i: i % 4 for i in range(44)}
    pd.DataFrame({"item_idx": list(mapping), "category_id": list(mapping.values())}).to_parquet(paths.proc / "items.parquet")
    rows = []
    for u, split in (("a", "test"), ("b", "test"), ("c", "val")):
        rows.append(dict(split=split, user_id=u, order_id=u, mask_id=runner["MASK"],
                         observed_items=[0, 4 if u == "b" else 8], target_items=[1, 2], n_observed=2, n_target=2))
    masks = pd.DataFrame(rows)
    masks.to_parquet(paths.proc / "masks.parquet")
    pools = masks[runner["KEYS"]].copy()
    pools["candidate_pool"] = [np.asarray([i for i in mapping if i not in r["observed_items"]]) for r in rows]
    pools.to_parquet(paths.pool)
    orders = pd.DataFrame([{"user_id": u, "order_seq": i, "split": "train", "items": [0, 4, 8, 1]}
                           for u in "abc" for i in range(5)])
    orders.to_parquet(paths.proc / "orders.parquet")
    pd.DataFrame({"user_id": list("abc"), "val_role": ["selection", "tuning", "calibration"]}).to_parquet(
        paths.proc / "users.parquet",
    )
    ar = ARGenRecommender(44, config(), "cpu")
    with torch.no_grad():
        ar.model.output_bias[ar.eos_id] = 20
    ar.save(paths.ar)
    bct = BCTRecommender(44, BCTConfig(d_model=8, n_heads=2, n_layers=1), "cpu")
    bct.save(paths.bct)
    for variant in VARIANTS:
        ARVariant(44, variant, config(), "cpu", mapping).save(paths.checkpoint(variant))

    base = []
    for row, pool in zip(rows[:2], pools["candidate_pool"][:2], strict=True):
        for method in ("BCT", "AR-Gen", "AR-Static", "Pairwise-Greedy", "Coverage-Greedy"):
            checkpoint = {"BCT": "bct_seed13", "Coverage-Greedy": "bct_seed13+iso",
                          "Pairwise-Greedy": "bct_seed13+lift"}.get(method, "ar_gen_seed13")
            base.append(dict(dataset=paths.dataset, **{k: row[k] for k in runner["KEYS"]},
                             method=method, level="L4", seed=13, pool_id=runner["POOL"], k=10,
                             slate=pool[:10], latency_ms=0.1, forward_passes=1, checkpoint=checkpoint))
    save_slates(pd.DataFrame(base), paths.frozen)
    pd.DataFrame([{**{k: row[k] for k in runner["KEYS"]}, "method": "AR-Joint-Coverage"} for row in rows[:2]]).to_parquet(
        paths.panel,
    )
    for mode, fn in (("table9a_eval", "table9a"), ("table9b_tost", "table9b"),
                     ("fig8_frontiers", "fig8"), ("fig9_dependence", "fig9")):
        runner[fn](paths, SimpleNamespace(mode=mode, device="cpu"))
    monkeypatch.setenv("EXPCTL_SLURM_JOB_ID", "123")
    runner["verify_receipts"](paths, "eval", "all")
    table = pd.read_csv(paths.table("table9b_stability_tost"))
    assert list(zip(table["method_a"], table["method_b"])) == list(runner["CONTRASTS"])
    assert len(pd.read_csv(paths.table("table9b_nested_sampling"))) == 9
    assert len(pd.read_csv(paths.table("table9b_crossfit_utility"))) == 9
    assert pd.read_parquet(paths.stored("table9b_exact"))["solver_gap"].eq(0).all()
    fig8 = pd.read_csv(paths.figure("fig8_frontiers", "csv"))
    assert fig8["batch_size"].eq(1).all() and len(fig8) == 24
    assert fig8.loc[fig8["parameter"].eq("beam"), "mean_forward_passes"].eq(10).all()
    assert fig8.loc[fig8["method"].eq("AR-Gen (beam=4)"), "mean_forward_rows"].item() == 37
    fig9 = pd.read_csv(paths.figure("fig9_dependence", "csv"))
    assert len(fig9) == 33 and set(fig9["lift_group"]) == set(runner["GROUPS"])
    monkeypatch.setenv("EXPCTL_SLURM_JOB_ID", "999")
    with pytest.raises(ValueError, match="another Slurm allocation"):
        runner["verify_receipts"](paths, "eval", "all")
