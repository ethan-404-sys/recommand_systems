"""CPU-only Phase 10B protocol tests; no checkpoints, Slurm, or GPU needed."""

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from slate_basket.models.l5_llm.semantic_ids import format_sid
from slate_basket.models.l5_llm.sid_modalities import (
    MAPPING_FILE, MODALITIES, build_modality_sids, load_modality_sids, modality_vectors,
    save_modality_sids, train_only_titles, verify_adapter_sid_mapping,
)


@pytest.fixture(scope="module")
def runner():
    return runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/18_run_sid_modality_and_fig10.py"))


@pytest.fixture
def inputs():
    return (
        np.array([7, 0, 6, 3, 1, 2]),
        np.array([0, 4, 0, 2, 3, 0]),
        np.array([[1, 2], [2, 1], [1, 1], [2, 1], [2, 1], [1, 2]], dtype=float),
        np.array([[0, 50, 0], [3, 0, 0], [40, 2, 0], [0, 8, 0], [0, 5, 3], [0, 40, 1]], dtype=float),
    )


@pytest.mark.parametrize("modality", MODALITIES)
def test_four_tokens_and_collision_ranks(modality, inputs, tmp_path):
    ids, counts, text, behavior = inputs
    mapping, stats = build_modality_sids(modality, ids, counts, text=text, behavior=behavior, codebook_size=1)
    reverse, _ = build_modality_sids(modality, ids[::-1], counts[::-1], text=text[::-1], behavior=behavior[::-1],
                                     codebook_size=1)
    assert mapping == reverse
    assert [mapping[i][3] for i in sorted(ids)] == list(range(len(ids)))
    assert all(len(sid) == 4 for sid in mapping.values())
    assert len(set(mapping.values())) == len(ids)
    assert stats["pre_disambiguation_collisions"] == 5
    assert stats["pre_disambiguation_collision_rate"] == 5 / 6
    assert stats["pre_disambiguation_bucket_item_share"] == 1
    assert stats["post_disambiguation_collision_rate"] == 0
    assert stats["n_cold_items"] == 3 and stats["cold_item_share"] == .5
    directory = tmp_path / ("modality_" + modality)
    save_modality_sids(directory, mapping, stats)
    assert {p.name for p in directory.iterdir()} == {"semantic_ids.parquet", MAPPING_FILE, "sid_modality_summary.json"}
    assert load_modality_sids(directory, modality=modality, expected_items=ids) == (mapping, stats)


def test_unit_fusion_and_deterministic_cold_rows(inputs):
    ids, counts, text, behavior = inputs
    cold = counts == 0
    t, _ = modality_vectors("text_only", counts, text=text)
    b, _ = modality_vectors("behavior_only", counts, behavior=behavior)
    joint, dims = modality_vectors("text_behavior", counts, text=text, behavior=behavior, text_weight=.25)
    assert dims["embedding_dims"] == {"text": 2, "behavior": 3, "quantized": 5}
    np.testing.assert_array_equal(b[cold], 0)
    np.testing.assert_allclose(joint[cold, :2], t[cold])
    np.testing.assert_array_equal(joint[cold, 2:], 0)
    np.testing.assert_allclose(joint[~cold, :2], .5 * t[~cold], atol=1e-7)
    np.testing.assert_allclose(joint[~cold, 2:], np.sqrt(.75) * b[~cold], atol=1e-7)
    np.testing.assert_allclose(np.linalg.norm(joint, axis=1), 1)
    changed = behavior.copy()
    changed[cold] = np.nan  # The arbitrary checkpoint rows must not be read as features.
    for modality in ("behavior_only", "text_behavior"):
        original, _ = build_modality_sids(modality, ids, counts, text=text, behavior=behavior, codebook_size=3)
        rerun, _ = build_modality_sids(modality, ids, counts, text=text, behavior=changed, codebook_size=3)
        assert rerun == original
    pure_behavior, _ = modality_vectors("text_behavior", counts, text=text, behavior=behavior, text_weight=0)
    np.testing.assert_allclose(pure_behavior[cold], joint[cold])


def test_or2_training_titles_never_fall_back_to_held_out_descriptions():
    items = pd.DataFrame({
        "item_idx": [0, 1], "orig_product_id": ["00001", "00002"], "product_name": ["leak", "leak2"],
    })
    orders = pd.DataFrame([
        ("7", "A", [0], "train"), ("7", "B", [0], "val"),
        ("8", "A", [0, 1], "test"), ("7", "C", [1], "test"),
    ], columns=["user_id", "order_id", "items", "split"])
    tx = pd.DataFrame([
        ("7.0", "A", "00001", "Train B", 1, 3), ("7", "A", "00001", "Train A", 1, 3),
        ("7", "A", "00001", "Bad", -1, 3), ("7", "A", "00001", "Bad", 1, 0),
        ("7", "A", "00002", "Not in train basket", 1, 3),
        ("8", "A", "00001", "Same invoice but held-out user", 1, 3),
        ("7", "B", "00001", "Val", 1, 3), ("7", "C", "00002", "Test", 1, 3),
    ], columns=["Customer ID", "Invoice", "StockCode", "Description", "Quantity", "Price"])
    original, n_fallback = train_only_titles(items, tx, orders)
    assert list(original["product_name"]) == ["Train A", "00002"] and n_fallback == 1
    heldout = ~((tx["Customer ID"].isin(["7", "7.0"])) & tx["Invoice"].eq("A"))
    tx.loc[heldout, "Description"] = "An entirely different held-out mode"
    changed, count = train_only_titles(items.assign(product_name="future titles"), tx, orders)
    pd.testing.assert_frame_equal(original, changed)
    assert count == n_fallback


def test_adapter_rejects_swapped_items_even_with_same_vocabulary(tmp_path):
    train_mapping = {0: (0, 0, 0, 0), 1: (0, 0, 0, 1)}
    path = tmp_path / MAPPING_FILE
    with pytest.raises(ValueError, match="mapping missing"):
        verify_adapter_sid_mapping(tmp_path, train_mapping)
    as_strings = {str(i): format_sid(s) for i, s in train_mapping.items()}
    path.write_text(json.dumps(as_strings))
    verify_adapter_sid_mapping(tmp_path, train_mapping)
    wrong_modality = {0: train_mapping[1], 1: train_mapping[0]}
    with pytest.raises(ValueError, match="mapping mismatch"):
        verify_adapter_sid_mapping(tmp_path, wrong_modality)
    with pytest.raises(ValueError, match="mapping mismatch"):
        verify_adapter_sid_mapping(tmp_path, {0: train_mapping[0]})
    path.write_text('{"0":"' + as_strings["0"] + '","0":"' + as_strings["0"] + '"}')
    with pytest.raises(ValueError, match="Duplicate item key"):
        verify_adapter_sid_mapping(tmp_path, train_mapping)


def test_pareto_projections_ties_and_plot(runner, tmp_path):
    cost = runner["COST"]
    table = pd.DataFrame({
        "method": ["a", "b", "b-tie", "d", "e", "f"],
        "level": ["L0", "L2", "L3", "L5", "L1", "L4"],
        cost: [.1, 1., 1., 3., 10., 1.],
        "catcov": [.2, .4, .4, .39, .38, .3],
        "recall": [.1, .2, .2, .35, .3, .21],
    })
    marked = runner["mark_frontiers"](table)
    assert marked.pareto_catcov.tolist() == [True, True, True, False, False, False]
    assert marked.pareto_recall.tolist() == [True, False, False, True, False, True]
    assert marked.pareto_joint.tolist() == [True, True, True, True, False, True]
    path = tmp_path / "fig10.png"
    runner["plot_frontier"]({"online_retail_ii": (marked, "Synthetic GPU"),
                             "complete_journey": (marked, "Synthetic GPU")}, path)
    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    with pytest.raises(ValueError, match="positive measured cost"):
        runner["pareto_frontier"](table.assign(**{cost: 0}))


def test_paired_draws_keep_constant_differences_and_undefined_subgroups(runner):
    a = np.array([[.1, .2, np.nan, .1], [.3, .5, np.nan, .8], [.22, .3, np.nan, .7]])
    b = a + .05
    point, draws, counts = runner["paired_metrics"](np.stack([a, b], axis=1), n_bootstrap=20)
    assert counts.tolist() == [3, 3, 0, 3]
    np.testing.assert_allclose(point[1, [0, 1, 3]] - point[0, [0, 1, 3]], .05)
    np.testing.assert_allclose(draws[:, 1, [0, 1, 3]] - draws[:, 0, [0, 1, 3]], .05)
    assert np.isnan(draws[:, :, 2]).all()


def test_sid_table_uses_paired_stored_slates_and_matching_text_readout(runner, monkeypatch):
    g = runner["sid_table"].__globals__
    actual = g["common"]()
    focal = pd.DataFrame(dict(split="test", user_id=["a", "b"], order_id=["a1", "b1"],
                              mask_id=runner["MASK"], observed_items=[[20], [20]], target_items=[[0], [0]],
                              candidate_pool=[list(range(20)) for _ in range(2)], n_target=[1, 1]))

    def rows(method, level, hits):
        return focal[actual.KEYS].assign(
            method=method, level=level, latency_ms=1.,
            slate=[list(range(0 if hit else 5, 10 if hit else 15)) for hit in hits],
            raw_valid_count=10, invalid_or_dup_count=0, out_of_pool_or_observed_count=0, fallback_slots=0,
        )

    baseline = pd.concat([rows("BCT", "L1", [True, True]), rows("Coverage-Greedy", "L3", [False, False])])
    monkeypatch.setitem(g, "common", lambda: SimpleNamespace(
        read_base=lambda *_, **__: baseline, check_coverage=actual.check_coverage, audit_summary=actual.audit_summary,
        metric_input=lambda *_: ({i: i for i in range(21)}, {}, SimpleNamespace(high_pop_mask=np.zeros(21, bool))),
    ))
    stored = pd.concat([rows("text_only", "L5", [True, False]), rows("text_only_exact4tok", "L5", [True, True]),
                        rows("text_behavior", "L5", [True, True]), rows("text_behavior_exact4tok", "L5", [True, True])])
    args = runner["parse_args"](["--dataset", "online_retail_ii", "--mode", "train_eval_sid",
                                "--aggregate-modalities", "--eval-exact4tok"])
    table, checks = runner["sid_table"](args, stored, focal, {"a": {0: 1}, "b": {1: 1}}, None)
    tab = table.set_index("method")
    assert all(check["passed"] for check in checks.values())
    assert tab.loc["text_behavior", "delta_recall_vs_text_only"] == .5
    assert tab.loc["text_behavior_exact4tok", "delta_recall_vs_text_only"] == 0
    assert tab.loc["text_behavior", "delta_catcov_vs_coverage_greedy_ci_low"] == 1
    assert tab.loc["text_behavior", "delta_catcov_vs_bct_ci_high"] == 0


def test_batch_one_benchmark_discards_warmup_and_never_passes_targets(runner, monkeypatch):
    import torch

    time_checkout = runner["time_checkout"]
    g = time_checkout.__globals__
    synchronizations, calls = [], []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: synchronizations.append(1))
    monkeypatch.setitem(g, "common", lambda: SimpleNamespace(KEYS=["split", "user_id", "order_id", "mask_id"]))

    def one_order(request):
        assert request.target_items == []
        calls.append(request.order_id)
        return request.candidate_pool[:10]

    monkeypatch.setitem(g, "bench_runners", lambda *_: iter([("BCT", "stub.pt", one_order, ["BCT"])]))
    sample = pd.DataFrame(dict(split="test", user_id=["a", "b", "c"], order_id=[4, 5, 6],
                               mask_id="half_basket_main", observed_items=[[20]] * 3,
                               target_items=[[99]] * 3, candidate_pool=[list(range(20))] * 3))
    args = runner["parse_args"](["--dataset", "online_retail_ii", "--mode", "fig10_benchmark",
                                "--warmup-orders", "1", "--n-bench-orders", "2"])
    rows, routes = time_checkout(args, None, sample, None)
    assert calls == [4, 5, 6] and len(synchronizations) == 6
    assert rows.order_id.tolist() == [5, 6]
    assert routes["BCT"]["gpu_stages"] == ["BCT"]
    stats = runner["bench_stats"](rows)
    assert stats["n_bench_orders"].item() == 2
    assert stats[runner["COST"]].item() == rows.latency_ms.mean()
