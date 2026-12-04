"""Stage D CPU contracts. No real catalog, network, or Slurm is needed."""

import json
import re
import socket
import subprocess
import sys
from contextlib import redirect_stderr
from importlib import import_module
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from slate_basket.data.amazon_relational import CompatibilityOracle
from slate_basket.evaluation import ladder_diagnostics
from slate_basket.evaluation.compatibility import FrozenDualTowerScorer, fill_at_k
from slate_basket.evaluation.ladder_diagnostics import (
    DEPLOYMENT_PAIRS,
    compute_pie_at_k,
    compute_return_proxy_correlation,
    decode_compatibility_arms,
    evaluate_comparison_a,
    evaluate_comparison_b,
    evaluate_ladder_deployment_contrasts,
    expand_r0_collision_buckets,
    extract_incompatibility_review_signal,
    fit_price_tiers,
    freeze_ladder_slot_pools,
    paired_pie_contrasts,
    rank_candidate_buckets,
    run_capacity_sweep,
    score_stage_d_slates,
    score_stored_comparison_a,
    score_stored_comparison_b,
    split_reference_parents_70_10_20,
    summarize_stage_d_metrics,
    tost_equivalence_test,
)
from slate_basket.models.base import PredictionRequest
from slate_basket.models.l4_generative.t5_sid_backbone import T5SIDBackbone, T5SIDConfig
from slate_basket.models.l5_llm.semantic_ids import strict_amazon_item_texts
from slate_basket.models.tokenizers.attr_sid import (
    AttributePrependedSIDTokenizer,
    apply_attribute_salience_dose,
    attribute_variance_and_probe_diagnostics,
    extract_train_item_attributes,
    matched_attribute_salience_doses,
    project_train_attribute_vocabulary,
)


@pytest.fixture(scope="module", autouse=True)
def cpu_single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture(autouse=True)
def no_network_or_raw(monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("Stage D synthetic tests must remain offline")

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    original = Path.open

    def safe_open(path, *args, **kwargs):
        if "data/raw" in path.as_posix():
            pytest.fail("Stage D synthetic tests must never read raw data")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", safe_open)


def test_parent_splits_stratification_quotas_reorder_and_roles():
    ref = pd.DataFrame({"parent_asin": [f"{leaf}:{i}" for leaf in "abc" for i in range(100) for _ in range(2)],
                        "leaf_category": [leaf for leaf in "abc" for _ in range(200)]})
    result = split_reference_parents_70_10_20(ref)
    assert result.groupby("parent_asin")["split"].nunique().max() == 1
    unique = result.drop_duplicates("parent_asin")
    for _, subset in unique.groupby("leaf_category"):
        assert subset.split.value_counts().to_dict() == {"train": 70, "val": 10, "test": 20}
        assert subset.val_role.value_counts().to_dict() == {"tuning": 4, "calibration": 3, "selection": 3}
    assert result.loc[result.split.ne("val"), "val_role"].isna().all()
    assert result.groupby("parent_asin").val_role.nunique().max() == 1
    reordered = split_reference_parents_70_10_20(ref.sample(frac=1, random_state=29))
    pd.testing.assert_frame_equal(result, reordered.sort_index())
    mixed = pd.concat([ref, pd.DataFrame({"parent_asin": ["a:1"], "leaf_category": ["c"]})], ignore_index=True)
    assert split_reference_parents_70_10_20(mixed).groupby("parent_asin").split.nunique().max() == 1


def test_canonical_parents_keep_legacy_ids_together_without_joining_oracle_columns(cli):
    globals_ = cli.cli_main.__globals__
    data = globals_["synthetic_data"](SimpleNamespace(interaction_source="2018"))
    items = data.model.items_model
    legacy = split_reference_parents_70_10_20(items)
    left = legacy.loc[legacy.split.eq("train"), "item_idx"].iloc[0]
    right = legacy.loc[legacy.split.eq("test"), "item_idx"].iloc[0]
    assert items.loc[left, "parent_asin"] != items.loc[right, "parent_asin"]
    oracle = data.compatibility_oracle.items
    oracle.loc[[left, right], "oracle_parent_asin"] = "canonical-parent-with-two-old-asins"
    key = dict(zip(oracle.item_idx, oracle.oracle_parent_asin, strict=True))
    reference, train_ids, *_ = globals_["_ladder_train"](data, items, key, 13)
    assert reference.loc[[left, right], "split"].nunique() == 1
    assert (left in train_ids) == (right in train_ids)
    assert reference.split.groupby(reference.item_idx.map(key)).nunique().max() == 1
    assert set(reference) == {*items.columns, "split", "val_role"}
    assert not any(c.startswith("spec__") or c == "oracle_parent_asin" for c in items)
    with pytest.raises(ValueError, match="canonical parent"):
        split_reference_parents_70_10_20(items, canonical_parents={})


def test_frozen_slot_pools_use_each_leaf_and_grade_the_stored_slate():
    leaves = {0: "body", 1: "body", 2: "body", 3: "adapter", 4: "adapter", 5: "battery", 6: "battery"}
    accessory = {"body": ("battery", "adapter")}
    pools = freeze_ladder_slot_pools(leaves, accessory)
    assert list(pools.for_anchor(0, "body")) == [
        ("substitute", "body", (1, 2)), ("complement", "adapter", (3, 4)), ("complement", "battery", (5, 6))]
    with pytest.raises(TypeError):
        pools.by_leaf["adapter"] = (6,)
    oracle_items = pd.DataFrame({"item_idx": list(leaves), "mixed_parent": False,
                                 "spec__connector": [["usb"]] * 5 + [["bad"], []]})
    oracle = CompatibilityOracle(oracle_items, frozenset({(0, 1), (0, 2)}), frozenset({(0, 4)}))
    event = SimpleNamespace(user_id="e", target_item=4, history=(0,))
    rows = [
        {"arm": "R0", "event_id": "e", "anchor": 0, "seed": 13, "model": "t5", "relation": relation,
         "slot_leaf": leaf, "slate": [item]}
        for relation, leaf, item in (("substitute", "body", 1), ("complement", "adapter", 3),
                                     ("complement", "battery", 5))
    ]
    prices = {i: 10 for i in leaves}
    tiers = {0: 2, 1: 0, 2: 2, 3: 0, 4: 2, 5: 2}
    positional = [rows, [event], oracle, leaves, prices, {0: "p"}, accessory, "preregistered"]
    scores, _ = score_stage_d_slates(*positional, k=1, pools=pools, tiers=tiers, canonical_parents={0: "canonical"})
    assert [r["ndcg_at_k"] for r in scores] == [.5, .5, None]
    assert [r["n_positive_gain_candidates"] for r in scores] == [2, 2, 0]
    rows[1]["slate"] = [5]
    with pytest.raises(ValueError, match="frozen slot pool"):
        score_stage_d_slates(*positional, k=1, pools=pools, tiers=tiers, canonical_parents={0: "canonical"})
    # Holdout price can be transformed, but cannot move any train cutpoint.
    assert fit_price_tiers([0, 1, 2], {i: "leaf" for i in range(4)}, {0: 1, 1: 2, 2: 3, 3: 999}) == {
        0: 0, 1: 1, 2: 2, 3: 2}


def test_next_item_section_74_excludes_cross_leaf_substitutes_and_unspecified_complements():
    leaves = {0: "body", 1: "body", 2: "other_body", 3: "adapter", 4: "adapter", 5: "other",
              6: "adapter", 7: "adapter"}
    accessory = {"body": ("adapter",)}
    oracle_items = pd.DataFrame({"item_idx": list(leaves), "mixed_parent": False,
                                 "spec__connector": [["usb"], [], ["usb"], [], ["usb"], ["usb"], ["bad"], ["usb"]]})
    oracle = CompatibilityOracle(oracle_items, frozenset({(0, 1), (0, 2), (0, 7)}),
                                 frozenset({(0, 3), (0, 4), (0, 5), (0, 6), (0, 7)}))
    events = [SimpleNamespace(user_id=str(i), target_item=i, history=(0,)) for i in range(1, 8)]
    slates = [{"arm": "base", "event_id": str(i), "anchor": 0, "seed": 13, "model": "hstu",
               "latency_ms": 1, "slate": [i]} for i in range(1, 8)]
    rows, _ = score_stage_d_slates(slates, events, oracle, leaves, {}, {0: "p"}, accessory, "preregistered", k=1)
    assert [(r["relation"], r["strict_complement"]) for r in rows] == [
        ("substitute", False), ("other", False), ("other", False), ("complement", True),
        ("other", False), ("complement", False), ("other", False)]
    summary = {r["relation"]: r["n_events"] for r in summarize_stage_d_metrics(rows)}
    assert summary == {"overall": 7, "substitute": 1, "complement": 2, "strict_complement": 1, "other": 4}


def test_salience_doses_and_train_only_four_token_sid():
    items = pd.DataFrame({"item_idx": [0, 1, 2, 3], "title": [" USB-C body ", "Plain", "USB-C cover", "Micro USB cover"],
                          "bullet_points": [["Fits shelves", "no screws"], [], [], []]})
    attrs = extract_train_item_attributes(items, [0, 1])
    baseline = strict_amazon_item_texts(items)
    assert attrs[0] and not attrs[1] and 2 not in attrs
    assert apply_attribute_salience_dose(items, attrs, 0) == baseline
    prefix = apply_attribute_salience_dose(items, attrs, 1)[0].removesuffix(" " + baseline[0])
    assert prefix.startswith("<attr:")
    for r in (1, 2, 4):
        texts = apply_attribute_salience_dose(items, attrs, r)
        assert texts[0] == " ".join([prefix] * r + [baseline[0]])
        assert texts[1:] == baseline[1:]
    forbidden = items.assign(spec__connector="oracle")
    with pytest.raises(ValueError, match="Forbidden"):
        extract_train_item_attributes(forbidden, [0])
    with pytest.raises(ValueError, match="Forbidden"):
        apply_attribute_salience_dose(forbidden, attrs, 0)
    with pytest.raises(ValueError, match="Oracle"):
        AttributePrependedSIDTokenizer().fit({0: {"spec__connector": ["x"]}})
    with pytest.raises(ValueError, match="approved model text"):
        apply_attribute_salience_dose(items, {0: {"connector": ["fabricated"]}}, 1)
    projected = project_train_attribute_vocabulary(items, attrs)
    tokenizer = AttributePrependedSIDTokenizer().fit(attrs)
    residual = {i: (2, 1, 0) for i in (3, 2, 1, 0)}
    codes = tokenizer.transform(residual, projected)
    assert all(len(sid) == 4 and sid[1:] == (2, 1, 0) for sid in codes.values())
    assert codes[0][0] == codes[2][0] > 0
    assert codes[1][0] == codes[3][0] == 0 and tokenizer.unknown_token == "<UNK_ATTR>"
    assert tokenizer.collision_buckets(codes)[codes[0]] == (0, 2)


def test_held_out_probe_tracks_dose_and_refuses_overlap():
    rng = np.random.default_rng(8)
    sign = np.tile([-1.0, 1.0], 100)
    labels = ["large" if x == 1.0 else "small" for x in sign]
    noise = rng.normal(size=(len(sign), 4))
    datasets = [noise + np.outer(sign * r, [1, 0, 0, 0]) for r in (0, .7, 1.5, 4)]
    stats = [attribute_variance_and_probe_diagnostics(x, labels, range(100), range(100, 200)) for x in datasets]
    for key in ("between_group_variance_share", "probe_r2"):
        values = [row[key] for row in stats]
        assert values == sorted(set(values))
    assert stats[-1]["probe_accuracy"] > .95
    with pytest.raises(ValueError, match="strictly disjoint"):
        attribute_variance_and_probe_diagnostics(datasets[0], labels, range(101), range(100, 200))


def test_salience_maximum_prefix_reserves_identical_long_body_under_real_token_budget():
    original = "USB-C " + " ".join(f"body-{i}" for i in range(800))
    items = pd.DataFrame({"item_idx": [0], "title": [original]})
    attrs = extract_train_item_attributes(items, [0])

    def tokenizer(texts, *, add_special_tokens, **_kwargs):
        assert add_special_tokens
        # Separates punctuation like the local tokenizer and reserves BOS/EOS.
        return {"length": [2 + len(re.findall(r"\w+|[^\w\s]", t)) for t in texts]}

    doses = matched_attribute_salience_doses(items, attrs, tokenizer=tokenizer)
    assert list(doses) == [0, 1, 2, 4]
    body = doses[0][0]
    prefix = apply_attribute_salience_dose(items, attrs, 1)[0].removesuffix(" " + original)
    assert body != original and original.startswith(body) and original.endswith("body-799")
    assert apply_attribute_salience_dose(items, attrs, 0) == [original]
    assert [doses[r][0] for r in doses] == [" ".join([prefix] * r + [body]) for r in doses]
    lengths = tokenizer([x[0] for x in doses.values()], add_special_tokens=True)["length"]
    assert lengths[-1] <= 512 and lengths[-1] + 3 > 512
    with pytest.raises(ValueError, match="prefix alone"):
        matched_attribute_salience_doses(items, attrs, tokenizer=tokenizer, max_tokens=4)


def test_comparison_a_identity_low_headroom_and_real_nested_mse():
    vectors = torch.tensor([[1., 0.], [3., 1.], [1., 2.], [2., 1.]])
    scorer = FrozenDualTowerScorer(nn.Identity(), nn.Identity())
    slots = [{"anchor": 0, "candidates": [1, 2, 3], "relevant": {1}},
             {"anchor": 0, "candidates": [1, 2, 3], "relevant": {1, 2, 3}}]
    result = evaluate_comparison_a(scorer, vectors, vectors, slots, refitted_scorer=scorer, k=2)
    assert result["max_abs_delta"] == 0.0 and result["C"] == result["Q_frz"]
    assert result["n_low_headroom_slots"] == 1
    assert result["slots"][0]["relative_loss"] == 0.0
    assert result["slots"][1]["relative_loss"] is None
    q = vectors.clone()
    q[1], q[2] = vectors[2], vectors[1]
    changed = evaluate_comparison_a(scorer, vectors, q, slots[:1], refitted_scorer=scorer, k=2)
    assert changed["absolute_loss"] == pytest.approx(1.)
    features = np.random.default_rng(62).normal(size=(30, 5))
    sweep = run_capacity_sweep(features, lengths=(2, 3, 4), codebook_sizes=(3, 6))
    for k in (3, 6):
        rows = [r for r in sweep if r["K"] == k]
        assert [r["L"] for r in rows] == [2, 3, 4]
        mse = [r["training_mse"] for r in rows]
        assert mse[0] > mse[1] > mse[2] >= 0


@pytest.fixture
def tiny_generator():
    torch.manual_seed(5)
    codes = {i: (i // 16, i // 4 % 4, i % 4) for i in range(19)}
    codes.update({19: codes[0], 20: codes[0]})
    buckets = expand_r0_collision_buckets(codes)
    config = T5SIDConfig(d_model=16, d_ff=32, n_heads=2, d_kv=8, n_encoder_layers=1, n_decoder_layers=1,
                         dropout=0, user_buckets=4, score_batch_size=16)
    model = T5SIDBackbone(buckets.representative_sids, config)
    req = PredictionRequest("synthetic", "u", "test-event", "next", [0, 19], [], list(range(1, 21)), "fixed")
    return model, req, buckets


def test_comparison_b_collision_exact_wide_beam_and_fill(tiny_generator):
    model, req, buckets = tiny_generator
    assert buckets.collision_rate == pytest.approx(3 / 21)
    assert buckets.excess_item_rate == pytest.approx(2 / 21)
    assert buckets.mean_bucket_size == pytest.approx(21 / 19)
    assert all(len(sid) == 3 for sid in buckets.representative_sids.values())
    assert buckets.expand([(0, -1)], req.candidate_pool, 10) == [(19, -1), (20, -1)]
    with pytest.raises(ValueError, match="three|3 codes"):
        expand_r0_collision_buckets({0: (2, 3, 4, 0)})
    result = evaluate_comparison_b(model, [req], buckets, beam_width=20, k=20, relevance=[{19, 2}])
    exact, wide, wider = result["rows"]
    assert result["includes_eos"] and result["repetition_penalty"] == 1.0
    assert wide["search_loss"] == 0.0 == wider["missed_exact_top_k_rate"]
    for beam in (wide, wider):
        assert [i for i, _ in beam["scores"]] == [i for i, _ in exact["scores"]]
        assert [s for _, s in beam["scores"]] == pytest.approx([s for _, s in exact["scores"]], abs=1e-5)
        assert beam["forward_passes"] > 1
    assert result["summary"]["G_B"]["latency_p95_ms"] >= result["summary"]["G_B"]["latency_p50_ms"] > 0
    initial = rank_candidate_buckets(model, req, buckets, k=10, beam_width=20)
    veto = {i for i, _ in initial[:3]}
    arms = decode_compatibility_arms(model, req, buckets, veto, beam_width=20)
    filled = {key: fill_at_k([i for i, _ in pairs]) for key, pairs in arms.items()}
    assert filled == {"R2": 1, "R5": .7, "R6a": 1}
    assert not veto.intersection(i for i, _ in arms["R6a"])


def test_diagnostic_scores_roundtrip_and_change_only_when_stored_slates_change(tmp_path, tiny_generator):
    def load(path):
        return [json.loads(line) for line in path.read_text().splitlines()]

    def save(path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    a = tmp_path / "a.jsonl"
    e = torch.tensor([[1., 0.], [3., 0.], [1., 0.]])
    q = e[[0, 2, 1]]
    scorer = FrozenDualTowerScorer(nn.Identity(), nn.Identity())
    result = evaluate_comparison_a(scorer, e, q, [{"anchor": 0, "candidates": [1, 2], "relevant": {1}}],
                                   refitted_scorer=scorer, k=1, slate_path=a)
    a_rows = load(a)
    assert [row["arm"] for row in a_rows] == ["C", "Q_frz", "Q_fit", "R"]
    assert score_stored_comparison_a(a, k=1) == result and result["absolute_loss"] == 1
    a_rows[1]["slate"] = a_rows[0]["slate"]
    a_rows[3]["slate"] = [2]
    save(a, a_rows)
    replay = score_stored_comparison_a(a, k=1)
    assert replay["absolute_loss"] == 0 and replay["R"] == 0

    b = tmp_path / "b.jsonl"
    model, request, buckets = tiny_generator
    winner = rank_candidate_buckets(model, request, buckets, k=1)[0][0]
    search = evaluate_comparison_b(model, [request], buckets, beam_width=20, k=1, relevance=[{winner}], slate_path=b)
    assert score_stored_comparison_b(b, k=1) == search and search["rows"][1]["search_loss"] == 0
    b_rows = load(b)
    assert [r["decoder"] for r in b_rows] == ["G_exact", "G_B", "G_5B"]
    other = next(i for i in request.candidate_pool if i != winner)
    b_rows[1].update(slate=[other], scores=[[other, -1.]])
    save(b, b_rows)
    row = score_stored_comparison_b(b, k=1)["rows"][1]
    assert row["search_loss"] == row["missed_exact_top_k_rate"] == 1


def _deployment_fixture(substitute=.002, complement=.002):
    arms = sorted({a for pair in DEPLOYMENT_PAIRS for a in pair} | {"R2", "R5"})
    rows, metadata = [], {}
    for seed in (13, 14):
        for arm in arms:
            budget = {"epochs": 2, "pool": "fixed", "k": 10}
            source = ("R0" if arm in {"R0", "R2", "R2_5B", "R5", "R5_5B", "R6a"}
                      else "R6b" if arm == "R6c" else arm)
            metadata[seed, arm] = {"checkpoint_id": f"s{seed}/{source}",
                                       "beam_width": 50 if arm.endswith("_5B") or arm == "R2" else 10,
                                       "sid_length": 4 if arm in {"R1_L4", "R6b", "R6c"} else 3, "budget": budget}
            for endpoint, effect in (("substitute", substitute), ("complement", complement)):
                for x in range(15):
                    rows.append({"seed": seed, "parent_asin": f"p{x // 3}", "event_id": f"e{x}",
                                 "oracle_parent_asin": f"canonical{x // 3}",
                                 "slot_leaf": endpoint + str(x % 2), "relation": endpoint,
                                 "arm": arm, "ndcg_at_k": .4 + (effect if arm == "R6a" else 0)})
    return rows, metadata


def test_comparison_c_matched_checkpoint_paired_parents_holm_and_tost():
    assert tost_equivalence_test([.002] * 20)["decision"] == "equivalent"
    assert tost_equivalence_test([.03] * 20)["decision"] == "superior"
    assert tost_equivalence_test([-.03] * 20)["decision"] == "inferior"
    assert tost_equivalence_test([-.05, .04] * 4)["decision"] == "inconclusive"
    rows, metadata = _deployment_fixture()
    report = evaluate_ladder_deployment_contrasts(rows, metadata)
    assert [(r["arm"], r["reference"]) for r in report] == list(DEPLOYMENT_PAIRS) * 2
    assert {("R6a", "R4"), ("R6a", "R5")} <= set(DEPLOYMENT_PAIRS)
    assert report[0]["mean"] == pytest.approx(.002)
    assert report[0]["decision_holm"] == "equivalent" and report[0]["n_parents"] == 5
    assert report[0]["p_equivalence_holm"] >= report[0]["p_equivalence"]
    assert report[0]["n_bootstrap"] == 2000 and report[0]["n_pairs"] == 30
    assert not next(r for r in report if (r["arm"], r["reference"]) == ("R6c", "R6a"))["token_budget_matched"]
    with pytest.raises(ValueError, match="same nonempty"):
        evaluate_ladder_deployment_contrasts(rows[:-1], metadata)


def test_comparison_c_opposing_endpoints_cannot_cancel_and_holm_keeps_empty_family_members():
    rows, metadata = _deployment_fixture(.08, -.08)
    rows.extend([{**row, "slot_leaf": "extra-leaf-for-the-same-event"} for row in rows if row["relation"] == "complement"])
    results = evaluate_ladder_deployment_contrasts(rows, metadata)
    effects = {r["relation"]: r for r in results if (r["arm"], r["reference"]) == ("R6a", "R0")}
    assert effects["substitute"]["mean"] == pytest.approx(.08)
    assert effects["substitute"]["decision_holm"] == "superior"
    assert effects["complement"]["mean"] == pytest.approx(-.08)
    assert effects["complement"]["decision_holm"] == "inferior"
    assert effects["complement"]["n_pairs"] == 2 * effects["substitute"]["n_pairs"]
    surviving = evaluate_ladder_deployment_contrasts([r for r in rows if r["relation"] == "substitute"], metadata)
    assert len(surviving) == len(results) == 18
    assert all(r["mean"] is None and r["p_zero_holm"] is None for r in surviving if r["relation"] == "complement")
    first = surviving[0]
    assert first["p_zero_holm"] == pytest.approx(first["p_zero"] * 18)


def test_comparison_c_clusters_two_legacy_parents_under_one_canonical_parent():
    all_rows, metadata = _deployment_fixture()
    rows = []
    for row in all_rows:
        if row["seed"] != 13 or row["relation"] != "substitute" or row["event_id"] not in {"e0", "e1", "e2"}:
            continue
        i = int(row["event_id"][-1])
        effect = (.06 if i < 2 else -.06) if row["arm"] == "R6a" else 0
        rows.append({**row, "parent_asin": f"legacy{i}", "oracle_parent_asin": "shared" if i < 2 else "other",
                     "ndcg_at_k": .4 + effect, "section": "slot", "model": "t5", "fill_at_k": 1.,
                     "incompat_at_k": 0., "pie_at_k": None, "pie_mean_at_k": None, "n_observed": 0,
                     "n_ranked": 1, "n_unknown_spec": 0, "n_missing_price": 1, "latency_ms": 1.})
    metadata = {key: value for key, value in metadata.items() if key[0] == 13}
    result = evaluate_ladder_deployment_contrasts(rows, metadata)[0]
    assert result["n_pairs"] == 3 and result["n_parents"] == 2
    assert result["mean"] == pytest.approx(0.) and result["seed_effects"]["13"] == pytest.approx(0.)
    aliases = [r for r in rows if r["oracle_parent_asin"] == "shared"]
    assert len({r["parent_asin"] for r in aliases}) == 2
    assert evaluate_ladder_deployment_contrasts(aliases, metadata)[0]["n_parents"] == 1
    summary = next(r for r in summarize_stage_d_metrics(rows) if r["arm"] == "R6a")
    assert summary["ndcg_at_k"] == pytest.approx(.4) and summary["n_parent_clusters"] == 2


@pytest.mark.parametrize("arm", ["R2", "R5", "R6a", "R2_5B", "R5_5B", "R6c"])
def test_comparison_c_rejects_wrong_pure_decoder_checkpoint_in_one_seed(arm):
    rows, metadata = _deployment_fixture()
    metadata[14, arm]["checkpoint_id"] = "different"
    with pytest.raises(ValueError, match="checkpoint"):
        evaluate_ladder_deployment_contrasts(rows, metadata)


def test_pie_unknown_missing_denominators_and_return_proxy():
    grades = {(0, 5): "incompatible", (0, 6): "unknown", (0, 7): "incompatible", (0, 8): "compatible"}
    result = compute_pie_at_k(0, [5, 6, 7, 8], grades, {5: 19., 6: 20., 8: 300.})
    assert result["pie_at_k"] == 19 and result["pie_mean_at_k"] == 9.5
    assert result["unknown_spec_rate"] == result["missing_price_rate"] == .25
    assert result["n_observed"] == 2
    assert compute_pie_at_k(0, [5, 6, 7, 8], grades, {5: 19.}, k=1)["n_missing_price"] == 0
    assert compute_pie_at_k(0, [6, 7], grades, {6: 20.})["pie_at_k"] is None
    assert all(extract_incompatibility_review_signal(x) for x in
               ("Doesn’t fit my body", "NOT COMPATIBLE", "wrong mount", "returned because it wobbled"))
    assert not extract_incompatibility_review_signal("Fits and works")
    exposure = {i: i / 5 for i in range(6)}
    reviews = {i: ["Doesn't fit"] * i + ["Good"] * (5 - i) for i in range(6)}
    proxy = compute_return_proxy_correlation(exposure, reviews, n_bootstrap=150)
    for key in ("pearson", "spearman"):
        assert proxy[key]["correlation"] == pytest.approx(1.0)
        assert (proxy[key]["ci_low"], proxy[key]["ci_high"]) == pytest.approx((1.0, 1.0))


def test_pie_contrast_uses_common_observable_events_and_reports_denominators():
    vals = {"R0": [1., None, 300., None], "R6a": [3., 100., None, 0.]}
    rows = [{"section": "slot", "relation": "complement", "slot_leaf": "adapter", "seed": 13, "model": "t5",
             "oracle_parent_asin": f"p{i}",
             "arm": arm, "event_id": f"e{i}", "pie_at_k": pie, "pie_mean_at_k": pie,
             "n_observed": 0 if pie is None else i + 1, "n_ranked": 5, "n_unknown_spec": 1, "n_missing_price": 1,
             "ndcg_at_k": 0., "fill_at_k": 1., "incompat_at_k": .2, "latency_ms": 1.}
            for arm, values in vals.items() for i, pie in enumerate(values)]
    summary = {r["arm"]: r for r in summarize_stage_d_metrics(rows) if r["slot_leaf"] is None}
    assert summary["R0"]["n_events"] == 4 and summary["R0"]["n_evaluable_pie_events"] == 2
    assert summary["R6a"]["n_evaluable_pie_events"] == 3 and summary["R6a"]["n_known_spec_and_priced_slots"] == 7
    contrast, = paired_pie_contrasts(rows, [("R6a", "R0")])
    assert contrast["n_paired_events"] == 4 and contrast["n_common_observable_events"] == 1
    assert (contrast["arm_pie_at_k"], contrast["reference_pie_at_k"], contrast["paired_pie_delta"]) == (3., 1., 2.)
    isolated = [row for row in rows if row["event_id"] != "e0"]
    none, = paired_pie_contrasts(isolated, [("R6a", "R0")])
    assert none["n_common_observable_events"] == 0 and none["paired_pie_delta"] is None


@pytest.fixture(scope="module")
def cli():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(scripts))
        main = import_module("29_stage_d_genrec_and_ladder").main

    def invoke(args):
        stderr = StringIO()
        with redirect_stderr(stderr):
            try:
                code = main(args)
            except SystemExit as exc:
                code = exc.code
        return SimpleNamespace(returncode=code, stderr=stderr.getvalue())
    invoke.cli_main = main
    return invoke


def test_cli_fails_closed_and_refuses_foreign_directory(cli, tmp_path):
    prepared = tmp_path / "run_fixture" / "prepared"
    prepared.mkdir(parents=True)
    dest = tmp_path / "output"
    args = ["--mode", "ladder", "--output-dir", str(dest), "--synthetic", "--prepared", str(prepared)]
    missing = cli(args)
    assert missing.returncode == 2 and "Missing or invalid audit_join receipt" in missing.stderr and not dest.exists()
    audit = prepared.parent / "receipt.json"
    audit.write_text(json.dumps({"dataset": "amazon_relational", "protocol": "stage_c_amazon_relational/v4",
                                    "mode": "audit_join", "status": "ok", "scientific_gate_passed": False}))
    failed = cli(args)
    assert failed.returncode == 2 and "did not pass the scientific gate" in failed.stderr and not dest.exists()
    dest.mkdir()
    foreign = dest / "important.json"
    foreign.write_text("keep me")
    overwrite = cli(["--mode", "ladder", "--output-dir", str(dest), "--synthetic",
                     "--allow-synthetic-unverified", "--overwrite"])
    assert overwrite.returncode == 2 and "foreign directory" in overwrite.stderr
    assert list(dest.iterdir()) == [foreign] and foreign.read_text() == "keep me"


def test_full_overwrite_config_and_unassessed_real_receipt_stay_fail_closed(cli, tmp_path, monkeypatch):
    out, local_weights = tmp_path / "out", tmp_path / "weights"
    local_weights.mkdir()
    weights = local_weights / "config.json"
    weights.write_text("{}")
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    globals_ = cli.cli_main.__globals__
    monkeypatch.setattr(globals_["C"], "_verify_audit", lambda _: ({"scientific_gate_verified": True}, None, None))
    calls = []

    def staged_run(args, stage, _preflight):
        calls.append(args.k)
        for path in ("slates.jsonl", "metrics.csv", "diagnostics.json"):
            (stage / path).write_text("fixture")
        return 1

    monkeypatch.setitem(globals_, "_run", staged_run)
    # Isolate overwrite/admission policy. The verifier must still reject these
    # deliberately invalid fixtures (it uses the real content validator).
    monkeypatch.setitem(globals_, "inspect_stage_d_artifacts", lambda *_: {})
    flags = ["--mode", "ladder", "--output-dir", str(out), "--text-model", str(local_weights), "--device", "cuda"]
    assert cli(flags).returncode == 0
    receipt_path = out / "receipt.json"
    old = json.loads(receipt_path.read_text())
    assert old["seeds"] == [13, 14, 15] and old["scientific_gate_verified"] is True
    assert old["exploratory_only"] is True and old["scientific_acceptance"]["passed"] is None
    assert old["exploratory_reasons"] == ["stage_d_gate_not_assessed"]
    assert old["run_config"]["decoding"]["k"] == 10
    for change in (["--k", "9"], ["--seeds", "11", "12", "13"], ["--beam-width", "12"], ["--epochs", "12"],
                   ["--batch-size", "17"], ["--pool-size", "17"], ["--interaction-source", "2023"],
                   ["--mode", "cross_model"]):
        rejected = cli([*flags, "--overwrite", *change])
        assert rejected.returncode == 2 and "new output directory" in rejected.stderr
    assert calls == [10] and json.loads(receipt_path.read_text()) == old
    assert cli([*flags, "--overwrite"]).returncode == 0
    assert calls == [10, 10]
    weights.write_text('{"changed":true}')
    assert "new output directory" in cli([*flags, "--overwrite"]).stderr
    assert calls == [10, 10]

    verifier = ["--verify-receipt", *flags]
    rejected = cli(verifier)
    assert rejected.returncode == 2 and "mode-specific artifacts" in rejected.stderr
    monkeypatch.setenv("SLURM_JOB_ID", "124")
    assert "not from this job" in cli(verifier).stderr
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    last = json.loads(receipt_path.read_text())
    receipt_path.write_text(json.dumps({**last, "exploratory_only": False}))
    assert "lacks verified scientific acceptance" in cli(verifier).stderr
    receipt_path.write_text(json.dumps({**last, "status": "failed"}))
    assert cli(verifier).returncode == 2


def test_both_batch_templates_check_receipt_and_verifier_works_without_model_imports(tmp_path):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    for filename in ("29_stage_d_models_gpu.sbatch", "29_stage_d_ladder_gpu.sbatch"):
        script = (scripts / "slurm" / filename).read_text()
        normal, verify = [line for line in script.splitlines() if "29_stage_d_genrec_and_ladder.py" in line]
        assert "--verify-receipt" not in normal and "--verify-receipt" in verify
        assert not normal.startswith("exec ")
    # Invoking the script entrypoint (not the in-process dispatcher) can
    # validate a receipt even with site packages, including Torch, disabled.
    result = subprocess.run([sys.executable, "-S", "-B", str(scripts / "29_stage_d_genrec_and_ladder.py"),
                             "--verify-receipt", "--output-dir", str(tmp_path), "--mode", "ladder"],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 2 and "receipt.json" in result.stderr and "ModuleNotFoundError" not in result.stderr


@pytest.mark.parametrize("mode", ["ladder", "cross_model"])
def test_cli_synthetic_receipts_and_stored_results_reject_placeholders(cli, tmp_path, mode, monkeypatch):
    out = tmp_path / mode
    reviews = tmp_path / "reviews.json"
    reviews.write_text(json.dumps({"accessory": ["doesn't fit", "works"], "body": ["works", "great"]}))
    flags = ["--mode", mode, "--out-dir", str(out), "--synthetic", "--allow-synthetic-unverified",
             "--reviews-by-leaf", str(reviews), "--beam-width", "5", "--k", "3"]
    cutoff = []
    real_pie = ladder_diagnostics.compute_pie_at_k

    def trace_pie(*args, k):
        cutoff.append(k)
        return real_pie(*args, k=k)

    monkeypatch.setattr(ladder_diagnostics, "compute_pie_at_k", trace_pie)
    result = cli(flags)
    assert result.returncode == 0, result.stderr
    receipt = json.loads((out / "receipt.json").read_text())
    assert receipt["status"] == "ok" and receipt["exploratory_only"] is True
    assert receipt["scientific_acceptance"]["passed"] is None and not receipt["scientific_gate_verified"]
    assert {p.name for p in out.iterdir()} == {receipt["generation"], "receipt.json"}
    assert not list(out.rglob("*.html"))
    artifacts = {label: out / path for label, path in receipt["artifacts"].items()}
    assert all(p.is_file() for p in artifacts.values())
    verify = ["--verify-receipt", *flags]
    checked = cli(verify)
    assert checked.returncode == 0, checked.stderr
    mismatch = cli([*verify, "--k", "4"])
    assert mismatch.returncode == 2 and "configuration does not match" in mismatch.stderr
    for key in ("diagnostics", "metrics", "slates"):
        path = artifacts[key]
        original = path.read_text()
        path.write_text("fixture\n")
        rejected = cli(verify)
        assert rejected.returncode == 2 and f"Invalid Stage D artifact {path.name}" in rejected.stderr
        path.write_text(original)
    path = artifacts["slates"]
    original = path.read_text()
    path.write_text(original[:original.rstrip("\n").rfind("\n") + 1])
    rejected = cli(verify)
    assert rejected.returncode == 2 and "slate/metrics row count mismatch" in rejected.stderr
    path.write_text(original)
    diag = json.loads(artifacts["diagnostics"].read_text())
    metric = pd.read_csv(artifacts["metrics"])
    assert len(metric) == receipt["n_slates"]
    assert cutoff and set(cutoff) == {3}
    assert "pie_contrasts" in artifacts
    if mode == "ladder":
        assert diag["comparison_a"]["13"]["identity"]["max_abs_delta"] == 0.0
        assert diag["comparison_b"]["13"]["summary"]["G_5B"]["forward_passes"] > 0
        assert len(diag["comparison_c"]) == 18
        assert set(diag["salience"]) == {"0", "1", "2", "4"}
        assert diag["index"]["13"]["R0"]["sid_tokens"] == 3
        assert diag["index"]["13"]["R6b"]["sid_tokens"] == 4
        assert diag["return_proxy"]["status"] == "descriptive_proxy"
        assert {"R0", "R5_5B", "R6c"} <= set(metric.arm)
        assert set(metric.section) == {"slot", "native_next_item"}
        slots = metric[metric.section.eq("slot")]
        assert set(slots.relation) == {"substitute", "complement"}
        assert slots.groupby(["event_id", "arm"]).relation.nunique().eq(2).all()
        assert set(pd.read_csv(artifacts["summary"]).section) == {"slot"}
        assert set(pd.read_csv(artifacts["native_next_item_summary"]).section) == {"native_next_item"}
        assert pd.read_csv(artifacts["parent_split"]).groupby("oracle_parent_asin").split.nunique().eq(1).all()
        assert {"slot_pools", "summary", "native_next_item_summary"} <= artifacts.keys()

        def fail_staging(_args, stage, _preflight):
            (stage / "partial.csv").write_text("not publishable")
            raise ValueError("injected staging failure")

        monkeypatch.setitem(cli.cli_main.__globals__, "_run", fail_staging)
        failed = cli([*flags, "--overwrite"])
        assert failed.returncode == 2 and "injected staging failure" in failed.stderr
        assert json.loads((out / "receipt.json").read_text()) == receipt
        assert not list(out.rglob("partial.csv"))
    else:
        assert "native_next_item_summary" in artifacts and "deployment_contrasts" not in artifacts
        assert set(metric.section) == {"native_next_item"}
        assert set(metric.model) == {"hstu_atomic_next", "etegrec_next", "diger_frqud_fixed_next"}
        assert set(metric.arm) == {"base", "R6a"}
