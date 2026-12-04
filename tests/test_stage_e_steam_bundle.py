import csv
import gzip
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from slate_basket.data.steam_bundle import (
    DOMAIN_ROLE,
    INPUT_FILES,
    SteamBundleInstance,
    build_steam_bundle_instances,
    fit_steam_bundle_stats,
    load_steam_bundle_data,
    load_steam_bundles,
    split_steam_bundles,
    verify_steam_split_no_leakage,
)
from slate_basket.evaluation.bundle_metrics import (
    METHODS,
    METRICS,
    BundleSlate,
    coverage_greedy_multilabel_select,
    evaluate_bundle_slates,
    multilabel_genre_coverage_at_k,
    paired_bundle_contrasts,
    rank_bundle_request,
)
from slate_basket.evaluation.inference import paired_user_bootstrap_ci
from slate_basket.evaluation.metrics import catcov_at_k, ndcg_at_k, recall_at_k
from slate_basket.evaluation.receipts import read_receipt
from slate_basket.models.base import PredictionRequest

ROOT = Path(__file__).resolve().parents[1]


def _write_raw(directory, bundles, games=()):
    directory.mkdir(exist_ok=True)
    for filename, rows in zip(INPUT_FILES, (bundles, games), strict=True):
        with gzip.open(directory / filename, "wt", encoding="utf-8-sig") as stream:
            for row in rows:
                stream.write((row if isinstance(row, str) else json.dumps(row)) + "\n")
    return directory


def _bundle(bundle_id, items):
    return {"bundle_id": bundle_id, "items": [{"item_id": item} for item in items]}


@pytest.fixture
def catalog(tmp_path):
    rows = [_bundle(b, (10, 20, 30, 100 + b, 200 + b)) for b in range(1, 31)]
    rows += [_bundle(70, (201, 101, 30, 20, 10)), _bundle(71, (10, 20, 30))]
    return _write_raw(tmp_path / "raw", rows)


def test_loader_matches_stage_a_identity_and_metadata_rules(tmp_path):
    directory = _write_raw(tmp_path, [
        {"bundle_id": {"id": 0, "bundle_id": "000"}, "bundle_name": "Pack", "publisher": "never", "items": [
            {"item_id": 0.0, "genre": [" Action, RPG ", "Unknown", True]},
            {"item_id": "000", "genres": "Action"},
            {"item_id": {"app_id": 1}, "genres": [" Puzzle &amp; Logic , n/a ", 42]},
            {"item_id": {"app_id": 21, "id": 22}},
            {"item_id": {"id": {"id": 23}}, "name": "Unidentified", "url": "/app/23"},
            {"app_id": 24, "name": "Not top-level item_id"},
            {"item_id": True}, {"item_id": 2.5}, "bad member",
        ]},
        "{'bundle_id': ' &#48; ', 'items': [{'item_id': {'id': '02', 'app_id': 2.0}, 'genre': ('RPG', 'na')}]}",
        _bundle(2, (2, 0, 1)), _bundle(3, ()),
        "{'bundle_id': 4, 'items': ({'item_id': 90},)}", _bundle(5, ("",)),
        _bundle({"id": 6, "app_id": 0}, (90,)),
        {"bundle_id": 6, "items": [{"item_id": 3, "publisher": "bundle member only"}]},
    ], [
        {"id": 0, "item_id": 1, "genres": "Indie", "publisher": " First "},
        "{'id': {'app_id': '000'}, 'genres': ('RPG', 'not applicable'), 'publisher': 'Last &amp; Co'}",
        {"id": "0", "genre": "-", "publisher": "unknown"},
        {"id": "n/a", "item_id": 1, "genres": "Strategy", "publisher": ["bad type"], "developer": "Dev"},
        {"id": 2, "genres": [" NA ", ""], "publisher": 0},
        {"id": True, "item_id": 3, "genres": "NaN", "developer": "Not a publisher"},
        {"app_id": 3, "genres": "Not a recognized top-level game ID", "publisher": "No"},
        {"id": 999, "publisher": "Not bundle-linked", "genre": "Ignored"},
    ])
    frame, genres, audit = load_steam_bundles(directory)
    assert frame.bundle_id.tolist() == [0, 2, 6]
    assert frame["items"].tolist() == [(0, 1, 2), (0, 1, 2), (3,)]
    assert frame.item_publishers.tolist() == [{0: "last & co", 2: "0"}, {0: "last & co", 2: "0"}, {}]
    assert genres == {0: {"action", "rpg", "indie"}, 1: {"puzzle & logic", "42", "strategy"},
                      2: {"rpg"}, 3: set()}
    expected = {"n_bundle_rows": 8, "n_empty_bundles": 3, "n_missing_item_id": 7, "n_unique_bundles": 3,
                "n_unique_member_sets": 2, "n_duplicate_member_set_bundles": 1,
                "n_bundle_rows_missing_id": 1, "n_bundle_rows_invalid_items": 1,
                "n_game_rows_missing_id": 1, "n_unique_bundle_items": 4,
                "genre_coverage": .75, "multi_label_genre_coverage": .5, "publisher_coverage": .5}
    assert {key: audit[key] for key in expected} == expected
    separate = load_steam_bundle_data(directory)
    pd.testing.assert_frame_equal(separate.bundles, frame)
    assert separate.evaluation_item_genres == genres and separate.audit == audit
    assert separate.catalog_item_genres == {0: {"indie", "rpg"}, 1: {"strategy"},
                                           2: set(), 3: set(), 999: {"ignored"}}


def test_loader_fails_closed_on_malformed_records(tmp_path):
    raw = _write_raw(tmp_path, [_bundle(0, (0, 1, 2, 3)), "", "[1, 2, 3]"])
    with pytest.raises(ValueError, match=r"bundle_data\.json\.gz:3: malformed"):
        load_steam_bundles(raw)


@pytest.mark.parametrize("n,expected", [(0, set()), (1, {"train"}), (2, {"train", "test"}),
                                        (3, {"train", "test", "val"})])
def test_small_group_rounding_keeps_train_and_test_when_possible(tmp_path, n, expected):
    raw = _write_raw(tmp_path, [_bundle(i, (i, 10, 20, 30)) for i in range(n)])
    frame, _, _ = load_steam_bundles(raw)
    split = split_steam_bundles(frame)
    assert set(split.split) == expected
    assert set(split.loc[split.split == "val", "val_role"]) == ({"tuning"} if n == 3 else set())
    assert verify_steam_split_no_leakage(split, split_mode="member_set")["status"] == "pass"


def test_two_publisher_components_allocate_one_train_and_one_test(tmp_path):
    raw = _write_raw(tmp_path, [_bundle(1, (11, 12)), _bundle(2, (11, 13)),
                                 _bundle(3, (21, 22)), _bundle(4, (21, 23))],
                     [{"id": 11, "publisher": "Alpha"}, {"id": 21, "publisher": "Beta"}])
    frame, _, _ = load_steam_bundles(raw)
    split = split_steam_bundles(frame, split_mode="publisher_isolated")
    checks = verify_steam_split_no_leakage(split, split_mode="publisher_isolated")
    assert checks["n_member_set_groups"] == 4 and checks["n_split_groups"] == 2
    assert checks["groups_by_holdout"] == {"train": 1, "test": 1, "tuning": 0, "calibration": 0, "selection": 0}
    assert split.split.value_counts().to_dict() == {"train": 2, "test": 2}
    pairs = build_steam_bundle_instances(split, fit_steam_bundle_stats(split), min_bundle_size=2)
    test = split.loc[split.split == "test"]
    assert {instance.split_group_id for instance, _ in pairs} == set(test.split_group_id)
    assert len({instance.member_set_group_id for instance, _ in pairs}) == 2
    assert all(not hasattr(request, "split_group_id") for _, request in pairs)


def test_deterministic_split_catches_stale_ids_and_actual_role_overlap(catalog):
    frame, _, _ = load_steam_bundles(catalog)
    split = split_steam_bundles(frame, seed=7)
    shuffled = split_steam_bundles(frame.sample(frac=1, random_state=9), seed=7).sort_index()
    pd.testing.assert_frame_equal(split, shuffled)
    checks = verify_steam_split_no_leakage(split, split_mode="member_set")
    assert checks["groups_by_holdout"] == {"train": 22, "test": 5, "tuning": 2, "calibration": 1, "selection": 1}
    assert checks["n_member_set_groups"] == 31
    assert split.split_group_id.equals(split.member_set_group_id)
    assert checks["n_unlabeled_bundles"] == len(split)
    duplicate = split.bundle_id.isin([1, 70])
    assert split.loc[duplicate, "member_set_group_id"].nunique() == 1

    tampered = split.copy()
    tampered.loc[tampered.bundle_id == 70, "member_set_group_id"] = "member-70"
    with pytest.raises(ValueError, match="Stale"):
        verify_steam_split_no_leakage(tampered, split_mode="member_set")
    tampered = split.copy()
    tampered.loc[duplicate, "split"] = ["train", "test"]
    tampered.loc[duplicate, "val_role"] = None
    with pytest.raises(ValueError, match="Canonical member set crosses"):
        verify_steam_split_no_leakage(tampered, split_mode="member_set")
    tampered.loc[duplicate, "split"] = "val"
    tampered.loc[duplicate, "val_role"] = ["calibration", "selection"]
    with pytest.raises(ValueError, match="val roles"):
        verify_steam_split_no_leakage(tampered, split_mode="member_set")


def test_publisher_isolation_connects_minority_ties_and_transitive_chains(tmp_path):
    raw = _write_raw(tmp_path, [_bundle(0, (1, 2, 3, 4)), _bundle(1, (5, 6, 7, 8)),
                                _bundle(2, (9, 10, 11, 12)), _bundle(3, (13, 14, 15, 16)),
                                _bundle(4, (12, 11, 10, 9)), _bundle(5, (17, 18, 19, 20)),
                                _bundle(6, (20, 19, 18, 17))],
                     [{"id": i, "publisher": p, "developer": "Same dev"}
                      for i, p in [(1, " A "), (2, "a"), (3, "B"), (5, "B"), (6, "C"), (9, "C"),
                                   (13, "unknown"), (17, None)]])
    frame, _, _ = load_steam_bundles(raw)
    split = split_steam_bundles(frame, split_mode="publisher_isolated").set_index("bundle_id", drop=False)
    assert split.split_group_id.tolist() == ["split-0", "split-0", "split-0", "split-3", "split-0", "split-5", "split-5"]
    assert split.loc[[0, 1, 2], "member_set_group_id"].nunique() == 3
    checks = verify_steam_split_no_leakage(split, split_mode="publisher_isolated")
    assert checks["publisher_overlap"] == 0 and checks["n_split_groups"] == 3
    assert checks["n_unlabeled_bundles"] == 3 and checks["n_member_set_groups"] == 5

    member_split = split_steam_bundles(frame, split_mode="member_set").set_index("bundle_id", drop=False)
    assert member_split.split_group_id.equals(member_split.member_set_group_id)
    member_split.loc[[0, 1, 2, 4], "split"] = ["train", "test", "test", "test"]
    member_split.loc[[0, 1, 2, 4], "val_role"] = None
    assert verify_steam_split_no_leakage(member_split, split_mode="member_set")["publisher_overlap"] == 1

    tampered = split.copy()
    tampered.loc[[0, 1, 2, 4], "split"] = "val"
    tampered.loc[[0, 1, 2, 4], "val_role"] = ["tuning", "selection", "selection", "selection"]
    # A forged group ID cannot hide the shared minority/tied publisher B.
    tampered.loc[0, "split_group_id"] = "fake-separate-component"
    with pytest.raises(ValueError, match="Explicit publisher crosses splits or val roles"):
        verify_steam_split_no_leakage(tampered, split_mode="publisher_isolated")
    tampered.loc[[0, 1, 2, 4], "split"] = ["train", "test", "test", "test"]
    tampered.loc[[0, 1, 2, 4], "val_role"] = None
    with pytest.raises(ValueError, match="Explicit publisher crosses splits or val roles"):
        verify_steam_split_no_leakage(tampered, split_mode="publisher_isolated")
    tampered = split.copy()
    tampered.loc[0, "split_group_id"] = "fake-separate-component"
    with pytest.raises(ValueError, match="Stale or inconsistent Steam group IDs"):
        verify_steam_split_no_leakage(tampered, split_mode="publisher_isolated")


def test_conflicting_game_publishers_keep_all_isolation_evidence_but_last_display_label(tmp_path):
    unlabelled = {"bundle_id": 30, "items": [{"item_id": 20, "publisher": "A"}, {"item_id": 21}]}
    raw = _write_raw(tmp_path, [_bundle(10, (0, 1)), _bundle(20, (10, 11)), unlabelled], [
        {"id": "000", "publisher": " &#65; "}, {"item_id": 0, "publisher": "B"},
        {"id": 0, "publisher": "Unknown", "developer": "C"}, {"id": 10, "publisher": "a"},
        {"id": 20, "publisher": "n/a", "developer": "a"}, {"id": 21, "developer": "B"},
    ])
    frame, _, audit = load_steam_bundles(raw)
    assert frame.item_publishers.tolist() == [{0: "b"}, {10: "a"}, {}]
    assert frame.item_publisher_labels.tolist() == [{0: frozenset({"a", "b"})}, {10: frozenset({"a"})}, {}]
    assert audit["publisher_coverage"] == 2/6
    split = split_steam_bundles(frame, split_mode="publisher_isolated")
    assert split.split_group_id.tolist() == ["split-10", "split-10", "split-30"]
    checks = verify_steam_split_no_leakage(split, split_mode="publisher_isolated")
    assert checks["publisher_overlap"] == 0 and checks["n_unlabeled_bundles"] == 1
    split.loc[[0, 1], "split"] = ["train", "test"]
    split.loc[[0, 1], "val_role"] = None
    with pytest.raises(ValueError, match="Explicit publisher crosses splits or val roles"):
        verify_steam_split_no_leakage(split, split_mode="publisher_isolated")

    legacy = split_steam_bundles(frame.drop(columns="item_publisher_labels"), split_mode="publisher_isolated")
    assert legacy.split_group_id.nunique() == 3  # Legacy callers still use the single-label map.
    assert verify_steam_split_no_leakage(legacy, split_mode="publisher_isolated")["n_unlabeled_bundles"] == 1
    for malformed in ({999: {"a"}}, {0: "a"}, {0: {None}}, {0: {"unknown"}}, None):
        split.at[0, "item_publisher_labels"] = malformed
        with pytest.raises(ValueError, match="publisher evidence labels"):
            split_steam_bundles(split, split_mode="publisher_isolated")
        with pytest.raises(ValueError, match="publisher evidence labels"):
            verify_steam_split_no_leakage(split, split_mode="publisher_isolated")


def test_train_only_stats_nested_masks_and_ground_truth_free_requests(catalog):
    frame, _, _ = load_steam_bundles(catalog)
    split = split_steam_bundles(frame, seed=7)
    train_sets = set(split.loc[split.split == "train", "items"])
    stats = fit_steam_bundle_stats(split)
    assert stats.n_train_member_sets == len(train_sets)
    assert stats.item_counts[10] == sum(10 in items for items in train_sets)
    assert stats.pair_counts[(10, 20)] == sum({10, 20}.issubset(items) for items in train_sets)
    # Force the duplicate listings into train in a separate deterministic split.
    for seed in range(20):
        train_dup = split_steam_bundles(frame, seed=seed)
        if train_dup.loc[train_dup.bundle_id == 70, "split"].iat[0] == "train":
            break
    else:
        pytest.fail("Duplicate train fixture did not produce a train duplicate")
    dup_stats = fit_steam_bundle_stats(train_dup)
    assert dup_stats.item_counts[101] == 1 and dup_stats.pair_counts[(10, 101)] == 1

    fixed = build_steam_bundle_instances(split, stats, seed=17, mask_mode="fixed_observed")
    reordered = build_steam_bundle_instances(split.iloc[::-1], stats, seed=17, mask_mode="fixed_observed",
                                             observed_sizes=(3, 1, 2))
    assert fixed == reordered and fixed
    half = dict((request.order_id, request) for _, request in build_steam_bundle_instances(split, stats, seed=17))
    assert len({request.order_id for _, request in fixed}) == len(fixed) // 3
    for start in range(0, len(fixed), 3):
        panel = fixed[start:start + 3]
        assert [len(request.observed_items) for _, request in panel] == [1, 2, 3]
        largest = panel[-1][1].observed_items
        assert half[panel[0][1].order_id].observed_items == largest[:2]
        for size, (instance, request) in enumerate(panel, 1):
            assert isinstance(request, PredictionRequest)
            assert request.observed_items == largest[:size]
            assert instance.domain_role == DOMAIN_ROLE and request.metadata == {"domain_role": DOMAIN_ROLE}
            assert request.order_id == request.user_id == panel[0][1].order_id
            assert request.order_id.startswith("steam-request-")
            assert request.mask_id == f"fixed_observed_{size}" and request.pool_id == "train_frequency"
            assert not hasattr(request, "target_items") and not hasattr(request, "member_set_group_id")
            assert not hasattr(request, "bundle_id") and not hasattr(request, "target_genres")
            assert not hasattr(request, "split_group_id") and instance.split_group_id == instance.member_set_group_id
            assert not (request.candidate_categories or request.item_prices or request.history_items
                        or request.forced_promo_items)
            assert set(request.candidate_pool) <= set(stats.catalog)
            assert not set(request.observed_items) & (set(request.candidate_pool) | set(instance.target_items))
            source_id = int(instance.instance_id.removeprefix("bundle-").split(":", 1)[0])
            assert request.order_id != str(source_id) and request.order_id != instance.instance_id
            source_items = split.loc[split.bundle_id == source_id, "items"].iat[0]
            assert set(request.observed_items) | set(instance.target_items) == set(source_items)
        first_instance, first_request = panel[0]
        assert set(first_instance.target_items) - set(first_request.candidate_pool)
    assert all(not instance.instance_id.startswith("bundle-71:") for instance, _ in fixed)
    declared = build_steam_bundle_instances(split, stats, candidate_items=[9000, 8000, 7000], pool_size=2)
    assert all(request.candidate_pool == [9000, 8000] and not set(instance.target_items) & {9000, 8000}
               for instance, request in declared)


def test_bundle_size_filter_and_unknown_catalog_leave_targets_intact(tmp_path):
    raw = _write_raw(tmp_path, [_bundle(1, (10, 11, 12)), _bundle(2, (0, 1, 2)), _bundle(3, (0, 1, 2, 3))])
    frame, _, _ = load_steam_bundles(raw)
    split = split_steam_bundles(frame).assign(split=["train", "test", "test"], val_role=None)
    verify_steam_split_no_leakage(split, split_mode="member_set")
    pairs = build_steam_bundle_instances(split, fit_steam_bundle_stats(split), mask_mode="fixed_observed")
    assert all(instance.instance_id.startswith("bundle-3:") for instance, _ in pairs)
    assert len({request.order_id for _, request in pairs}) == 1
    assert [len(instance.target_items) for instance, _ in pairs] == [3, 2, 1]
    assert all(request.candidate_pool == [10, 11, 12] for _, request in pairs)
    empty = build_steam_bundle_instances(split, fit_steam_bundle_stats(split), candidate_items=[])
    assert len(empty) == 1 and len(empty[0][0].target_items) == 2 and empty[0][1].candidate_pool == []


def test_pop_retrieval_display_order_and_two_item_masks(tmp_path):
    raw = _write_raw(tmp_path, [_bundle(1, (1, 9)), _bundle(2, (2, 9)), _bundle(381493, (50, 51))])
    frame, _, _ = load_steam_bundles(raw)
    split = split_steam_bundles(frame).assign(split=["train", "train", "test"], val_role=None)
    stats = fit_steam_bundle_stats(split)
    assert stats.catalog == (9, 1, 2)
    [(instance, request)] = build_steam_bundle_instances(split, stats, min_bundle_size=2, pool_size=2)
    assert instance.instance_id.startswith("bundle-381493:")
    assert request.user_id == request.order_id == "steam-request-0"
    assert "381493" not in repr(request) and request.metadata == {"domain_role": DOMAIN_ROLE}
    assert len(instance.target_items) == len(request.observed_items) == 1
    assert request.candidate_pool == [1, 9]  # retrieval must truncate before sorting for display
    ranked = rank_bundle_request(request, stats, {})
    assert ranked["Pop"] == [9, 1] and ranked["Pool-prefix@10"] == [1, 9]
    [(fixed, declared)] = build_steam_bundle_instances(split, stats, mask_mode="fixed_observed", observed_sizes=(1,),
                                                      min_bundle_size=2, pool_size=2, candidate_items=[9, 1, 2])
    assert fixed.target_items == instance.target_items and declared.observed_items == request.observed_items
    assert declared.candidate_pool == [9, 1]
    with pytest.raises(ValueError, match="must exceed the maximum fixed observed size"):
        build_steam_bundle_instances(split, stats, mask_mode="fixed_observed", observed_sizes=(1, 2), min_bundle_size=2)


def _request(observed, pool, mask="half_bundle", bundle="1"):
    return PredictionRequest("steam_bundle", bundle, bundle, mask, [], observed, pool, "synthetic_fixture")


def test_pop_cooc_conditional_marginal_fallback_and_ties(tmp_path):
    raw = _write_raw(tmp_path, [_bundle(1, (0, 1, 3)), _bundle(2, (0, 2, 3)),
                                _bundle(3, (1, 3, 4)), _bundle(4, (0, 1, 3))])
    frame, _, _ = load_steam_bundles(raw)
    stats = fit_steam_bundle_stats(frame.assign(split="train"))
    pool = [8, 4, 2, 1, 3]
    request = _request([0, 900], pool)
    assert stats.cooc_probabilities(request) == {8: 0, 4: 0, 2: .5, 1: .5, 3: 1}
    assert stats.cooc_probabilities(_request([0, 1], [2, 3, 4])) == {2: .25, 3: 1, 4: .25}
    assert stats.cooc_probabilities(_request([900], pool)) == {8: 0, 4: 1/3, 2: 1/3, 1: 2/3, 3: 1}
    ranked = rank_bundle_request(request, stats, {})
    assert ranked == {"Pop": [3, 1, 2, 4, 8], "Cooc-KNN": [3, 1, 2, 4, 8],
                      "Cooc-MultiLabel-CG": [3, 1, 2, 4, 8], "Pool-prefix@10": pool}


def test_multilabel_coverage_modes_no_known_genres_and_single_label_reduction():
    genres = {1: {"rpg", "action"}, 2: {"rpg", "strategy"}, 3: set(),
              4: {"strategy", "other"}, 5: {"other"}}
    assert multilabel_genre_coverage_at_k([4, 1, 5], {1, 2, 3}, genres, 2) == pytest.approx(2/3)
    assert multilabel_genre_coverage_at_k([4, 1, 5], {1, 2, 3}, genres, 2, mode="slate_union") == 1
    assert multilabel_genre_coverage_at_k([4, 1], {1, 2}, genres, 1) == 0
    assert math.isnan(multilabel_genre_coverage_at_k([4], {3, 99}, genres))
    assert math.isnan(multilabel_genre_coverage_at_k([4], {3, 99}, genres, mode="slate_union"))
    single = {1: 10, 2: 10, 3: 20, 4: 30, 6: 20}
    for k in range(6):
        expected = catcov_at_k([1, 6, 2, 3, 4], {1, 2, 3, 4}, single, k)
        assert multilabel_genre_coverage_at_k([1, 6, 2, 3, 4], {1, 2, 3, 4},
                                             {item: {genre} for item, genre in single.items()}, k) == pytest.approx(
                                                 expected, rel=0, abs=1e-12)


def test_multilabel_cg_improves_redundant_genre_and_is_deterministic(tmp_path):
    common = list(range(1, 11))
    raw = _write_raw(tmp_path, [_bundle(1, (0, *common, 11)), _bundle(2, (0, *common))])
    frame, _, _ = load_steam_bundles(raw)
    stats = fit_steam_bundle_stats(frame.assign(split="train"))
    request = _request([0], [11, *reversed(common)])
    genres = {**dict.fromkeys(common, {"rpg", "action"}), 11: {"puzzle"}}
    ranked = rank_bundle_request(request, stats, genres)
    cg = ranked["Cooc-MultiLabel-CG"]
    assert cg[:2] == [1, 11]
    targets = {1, 2, 11}
    assert multilabel_genre_coverage_at_k(cg, targets, genres) == 1
    assert multilabel_genre_coverage_at_k(ranked["Cooc-KNN"], targets, genres) == pytest.approx(2/3)
    for slate in ranked.values():
        assert len(slate) == len(set(slate)) == 10
        assert set(slate) <= set(request.candidate_pool) and 0 not in slate
    assert coverage_greedy_multilabel_select([4, 2, 4, 3, 1], {}, {}, tie_scores={3: 4}) == [3, 1, 2, 4]
    assert coverage_greedy_multilabel_select([3, 1, 2], {1: .6, 2: .5, 3: .15},
                                             {1: {"a", "b"}, 2: {"a"}, 3: {"c"}}) == [1, 2, 3]


@pytest.mark.parametrize("bad_probability", [-0.1, 1.1, math.nan, math.inf])
def test_cg_rejects_invalid_probabilities(bad_probability):
    with pytest.raises(ValueError, match="probabilities"):
        coverage_greedy_multilabel_select([0], {0: bad_probability}, {})


def test_stored_slate_metrics_keep_out_of_pool_targets_and_missing_genre_accounting():
    pairs = [(SteamBundleInstance("a", "fixed_observed_1", "one", "one", (1, 3)), _request([0], [2, 1], "fixed_observed_1")),
             (SteamBundleInstance("b", "fixed_observed_1", "two", "two", (4,)), _request([0], [4], "fixed_observed_1")),
             (SteamBundleInstance("c", "fixed_observed_2", "three", "three", (5, 6)), _request([0, 1], [6], "fixed_observed_2"))]
    slates = [BundleSlate("a", "A", (2, 1)), BundleSlate("b", "A", (4,)), BundleSlate("c", "A", (6,))]
    genres = {1: {"rpg"}, 2: {"puzzle"}, 3: {"puzzle"}, 4: set(), 5: {"rpg"}, 6: set()}
    scores, summary = evaluate_bundle_slates(slates, pairs, genres, methods=("A",))
    a = scores.set_index("instance_id").loc["a"]
    assert a.recall == recall_at_k([2, 1], {1, 3}, 10) == .5
    assert a.ndcg == ndcg_at_k([2, 1], {1, 3}, 10)
    assert a.genre_coverage_hit_only == .5 and a.genre_coverage_slate_union == 1
    assert math.isnan(scores.loc[scores.instance_id == "b", "genre_coverage_hit_only"].iat[0])
    assert summary.n_evaluable_genre_bundles.tolist() == [1, 1]
    assert summary.n_target_item_occurrences.tolist() == [3, 2]
    assert summary.unknown_genre_item_rate.tolist() == [1/3, .5]
    assert summary.genre_coverage_hit_only.tolist() == [.5, 0]
    for invalid in [(0,), (1, 1), (3,)]:
        with pytest.raises(ValueError, match="duplicate, observed or out-of-pool"):
            evaluate_bundle_slates([replace(slates[0], slate=invalid), *slates[1:]], pairs, genres, methods=("A",))
    with pytest.raises(ValueError, match="Missing stored slates"):
        evaluate_bundle_slates(slates[:-1], pairs, genres, methods=("A",))


@pytest.mark.parametrize("slate", [(), (1,), (1, 2, 3)])
def test_stored_slates_reject_any_nonexact_length_on_nonempty_pool(slate):
    instance = SteamBundleInstance("a", "half_bundle", "member-a", "split-a", (1,))
    pairs = [(instance, _request([0], [1, 2, 3]))]
    with pytest.raises(ValueError, match=f"exact length 2; got {len(slate)}"):
        evaluate_bundle_slates([BundleSlate("a", "A", slate)], pairs, {}, k=2, methods=("A",))


def test_stored_slates_accept_exactly_empty_and_small_pools():
    pairs = [(SteamBundleInstance("a", "half_bundle", "member-a", "split-a", (1,)), _request([0], [])),
             (SteamBundleInstance("b", "half_bundle", "member-b", "split-b", (1,)), _request([0], [1]))]
    scores, summary = evaluate_bundle_slates([BundleSlate("a", "A", ()), BundleSlate("b", "A", (1,))],
                                             pairs, {}, k=10, methods=("A",))
    assert scores.recall.tolist() == [0, 1] and summary.recall.iat[0] == .5


def test_summary_and_contrasts_use_identical_split_group_estimand_with_reversal():
    # Positive arm A's duplicate listings dominate a row mean, but not a split-group mean.
    fixture = [*( (f"dup-{i}", "member-common", "split-large", (1, 2, 3), (1, 2), (1, 91))
                   for i in range(4)),
               ("mixed-unknown", "member-mixed", "split-large", (5,), (91, 92), (91, 92)),
               ("opposite", "member-opposite", "split-opposite", (6,), (91, 92), (6, 91)),
               ("unknown-group", "member-unknown", "split-unknown", (7,), (91, 92), (91, 92))]
    pairs, slates = [], []
    for mask, observed in [("fixed_observed_1", [0]), ("fixed_observed_2", [0, 100])]:
        for name, member, group, targets, a, b in fixture:
            instance = SteamBundleInstance(f"{mask}:{name}", mask, member, group, targets)
            pairs.append((instance, _request(observed, sorted(set(a) | set(b)), mask)))
            slates.extend((BundleSlate(instance.instance_id, "A", a), BundleSlate(instance.instance_id, "B", b)))
    scores, summary = evaluate_bundle_slates(slates[::-1], pairs, {i: {str(i)} for i in (1, 2, 3, 6)},
                                             k=2, methods=("A", "B"))
    group_arm = summary.set_index(["mask_id", "method"])
    row_arm = scores.groupby(["mask_id", "method"])[list(METRICS)].mean()
    contrasts = paired_bundle_contrasts(scores.sample(frac=1, random_state=15), methods=("A", "B"))
    for row in contrasts.itertuples(index=False):
        a, b = (row.mask_id, "A"), (row.mask_id, "B")
        assert row_arm.loc[a, row.metric] - row_arm.loc[b, row.metric] > 0
        assert row.mean == group_arm.loc[a, row.metric] - group_arm.loc[b, row.metric] < 0
        genre = row.metric.startswith("genre")
        assert (row.n_instance_pairs, row.n_split_groups, row.n_member_set_groups) == ((5, 2, 2) if genre else (7, 3, 4))
        if genre:
            assert row.mean != np.mean([1/3, -1.0])  # independently rounded mean of differences is not the estimand
    assert set(summary.n_split_groups) == {3} and set(summary.n_member_set_groups) == {4}
    assert set(summary.n_evaluable_genre_bundles) == {5} and set(summary.n_evaluable_genre_split_groups) == {2}
    assert set(summary.unknown_genre_item_rate) == {2/15}


def test_paired_contrasts_match_by_instance_cluster_before_bootstrap_and_keep_missing():
    rows = []
    for instance, group, (a, b) in [("a1", "a", (1, 0)), ("a2", "a", (.5, 0)), ("b1", "b", (0, .25))]:
        for method, value in [("A", a), ("B", b)]:
            rows.append({"instance_id": instance, "member_set_group_id": instance, "split_group_id": group,
                         "method": method, "mask_id": "half",
                         "recall": value, "ndcg": 1.0, "genre_coverage_hit_only": math.nan,
                         "genre_coverage_slate_union": value if group == "b" else math.nan})
    scores = pd.DataFrame(rows).sample(frac=1, random_state=3)
    paired = paired_bundle_contrasts(scores, methods=("A", "B"), seed=5).set_index("metric")
    recall = paired.loc["recall"]
    assert recall.n_instance_pairs == recall.n_member_set_groups == 3 and recall.n_split_groups == 2
    ci = paired_user_bootstrap_ci(np.array([.75, -.25]), n_resamples=2000, seed=5)
    assert recall["mean"] == .25 and recall.n_bootstrap_resamples == 2000
    assert all(recall[key] == value for key, value in ci.items())
    assert recall.p_value == 1  # 2 component flips, not 3 separate member sets
    same = paired.loc["ndcg"]
    assert same["mean"] == same.se == same.ci_low == same.ci_high == 0 and same.p_value == same.p_holm == 1
    missing = paired.loc["genre_coverage_hit_only"]
    assert missing.n_instance_pairs == missing.n_split_groups == missing.n_member_set_groups == missing.n_bootstrap_resamples == 0
    assert missing.n_missing_pairs == 3
    assert all(math.isnan(missing[key]) for key in ("mean", "ci_low", "ci_high", "p_value", "p_holm"))
    partial = paired.loc["genre_coverage_slate_union"]
    assert partial.n_instance_pairs == partial.n_member_set_groups == partial.n_split_groups == 1
    assert partial.n_missing_pairs == 2 and partial["mean"] == -.25 and partial.p_value == 1
    broken = scores.copy()
    broken.loc[broken.index[0], "genre_coverage_hit_only"] = 0
    with pytest.raises(ValueError, match="jointly missing"):
        paired_bundle_contrasts(broken, methods=("A", "B"))
    with pytest.raises(ValueError, match="identical instance"):
        paired_bundle_contrasts(scores.iloc[1:], methods=("A", "B"))
    with pytest.raises(ValueError, match="split group key"):
        paired_bundle_contrasts(scores.drop(columns="split_group_id"), methods=("A", "B"))
    broken = scores.copy()
    broken.loc[broken.index[0], "split_group_id"] = "stale"
    with pytest.raises(ValueError, match="identical instance, member-set and split group keys"):
        paired_bundle_contrasts(broken, methods=("A", "B"))


def test_paired_sign_flips_are_two_sided_and_nonzero_identical_differences_are_not_p_zero():
    scores = pd.DataFrame([{"instance_id": str(i), "member_set_group_id": str(i), "split_group_id": str(i // 2), "mask_id": mask,
                            "method": method, **dict.fromkeys(METRICS, value)}
                           for i in range(5) for mask in ("fixed_1", "fixed_2")
                           for method, value in [("A", 1.), ("B", 0.)]])
    scores["instance_id"] += scores.mask_id
    contrasts = paired_bundle_contrasts(scores, methods=("A", "B"))
    reversed_contrasts = paired_bundle_contrasts(scores, methods=("B", "A"))
    assert len(contrasts) == 8 and set(contrasts.n_member_set_groups) == {5}
    assert set(contrasts.n_split_groups) == {3}
    assert set(contrasts.p_value) == set(reversed_contrasts.p_value) == {2 / 2**3}
    assert set(contrasts.p_holm) == {1.}  # one family over both masks and all four metrics
    assert set(contrasts["mean"]) == {1} and set(reversed_contrasts["mean"]) == {-1}


def _cli_command(raw, output, *flags):
    return [sys.executable, "-B", str(ROOT / "scripts/28_stage_e_steam_bundle.py"),
            "--raw-dir", str(raw), "--output-dir", str(output), *flags]


def _cli_env():
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    env.pop("PYTHONPATH", None)
    return env


def _run_cli(raw, output, *flags):
    return subprocess.run(_cli_command(raw, output, *flags), cwd=raw.parent, env=_cli_env(),
                          capture_output=True, text=True, timeout=45, check=False)


def test_cli_readback_per_mask_strict_json_write_once_and_opt_in_overwrite(catalog, tmp_path):
    out = tmp_path / "run"
    flags = ("--seed", "7", "--split-mode", "publisher_isolated", "--mask-mode", "fixed_observed",
             "--observed-sizes", "1", "2", "3", "--pool-size", "3")
    result = _run_cli(catalog, out, *flags)
    assert result.returncode == 0, result.stderr
    assert "Stage E PASS" in result.stdout
    receipt = read_receipt(out / "receipt.json")
    assert receipt["domain_role"] == DOMAIN_ROLE and receipt["status"] == "ok"
    assert receipt["protocol"] == "stage_e_steam_bundle_v5" and "follows display order" in receipt["catalog_and_pool"]
    assert "weight the evaluable groups equally" in receipt["group_estimand"]
    assert receipt["settings"]["observed_sizes"] == [1, 2, 3]
    assert receipt["split_verification"]["publisher_overlap"] == 0
    assert set(receipt["artifacts"]) == {path.name for path in out.iterdir()}
    with (out / "slates.csv").open(newline="", encoding="utf-8") as stream:
        stored = [BundleSlate(row["instance_id"], row["method"], tuple(json.loads(row["slate"])))
                  for row in csv.DictReader(stream)]
    assert len(stored) == receipt["n_slates"] == receipt["n_test_instances"] * len(METHODS)
    frame, genres, _ = load_steam_bundles(catalog)
    split = split_steam_bundles(frame, split_mode="publisher_isolated", seed=7)
    pairs = build_steam_bundle_instances(split, fit_steam_bundle_stats(split), mask_mode="fixed_observed", seed=7, pool_size=3)
    _, rescored = evaluate_bundle_slates(stored, pairs, genres)
    pd.testing.assert_frame_equal(pd.read_csv(out / "summary.csv"), rescored)
    summary = read_receipt(out / "summary.json")["summary"]
    assert len(summary) == 3 * len(METHODS)
    assert {row["mask_id"] for row in summary} == {f"fixed_observed_{size}" for size in (1, 2, 3)}
    assert all(row["n_evaluable_genre_bundles"] == 0 and row["unknown_genre_item_rate"] == 1 for row in summary)
    assert all(row["genre_coverage_hit_only"] is None and row["genre_coverage_slate_union"] is None for row in summary)
    contrasts = pd.read_csv(out / "paired_contrasts.csv")
    assert len(contrasts) == 3 * 6 * 4
    assert contrasts.loc[contrasts.metric.str.startswith("genre"), "p_holm"].isna().all()
    pool_prefix = {instance.instance_id: tuple(request.candidate_pool[:10]) for instance, request in pairs}
    assert {row.instance_id: row.slate for row in stored if row.method == "Pool-prefix@10"} == pool_prefix
    assert all(list(prefix) == sorted(prefix) for prefix in pool_prefix.values())

    before = {path.name: path.read_bytes() for path in out.iterdir()}
    refused = _run_cli(catalog, out, *flags)
    assert refused.returncode != 0 and "Refusing to overwrite" in refused.stderr
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before
    invalid = _run_cli(catalog, out, *flags, "--overwrite", "--min-bundle-size", "3")
    assert invalid.returncode != 0 and "must exceed the maximum fixed observed size" in invalid.stderr
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before
    replaced = _run_cli(catalog, out, "--overwrite", "--seed", "7", "--min-bundle-size", "2")
    assert replaced.returncode == 0, replaced.stderr
    replacement = read_receipt(out / "receipt.json")
    assert replacement["status"] == "ok" and replacement["settings"]["mask_mode"] == "half_bundle"
    assert replacement["settings"]["min_bundle_size"] == 2
    assert len(read_receipt(out / "summary.json")["summary"]) == len(METHODS)


@pytest.mark.parametrize("dangling", [False, True])
def test_cli_preflights_even_a_single_stale_artifact(catalog, tmp_path, dangling):
    out = tmp_path / "incomplete"
    out.mkdir()
    stale = out / "paired_contrasts.csv"
    if dangling:
        stale.symlink_to(tmp_path / "nonexistent")
    else:
        stale.write_text("stale data\n", encoding="utf-8")
    result = _run_cli(tmp_path / "unreadable_raw", out)
    assert result.returncode != 0 and "Refusing to overwrite" in result.stderr and stale.name in result.stderr
    assert list(out.iterdir()) == [stale]
    if dangling:
        assert stale.is_symlink() and not stale.exists()
    else:
        assert stale.read_text(encoding="utf-8") == "stale data\n"
    blocked = _run_cli(tmp_path / "unreadable_raw", out, "--overwrite")
    assert blocked.returncode == 1 and "must be a regular, non-symlink Stage E Steam receipt" in blocked.stderr
    assert list(out.iterdir()) == [stale]
    assert stale.is_symlink() and not stale.exists() if dangling else stale.read_bytes() == b"stale data\n"
    owner = {"dataset": "steam_bundle", "protocol": "stage_e_steam_bundle" if dangling else "stage_e_steam_bundle_v4",
             "status": "in_progress" if dangling else "ok"}
    (out / "receipt.json").write_text(json.dumps(owner), encoding="utf-8")
    replaced = _run_cli(catalog, out, "--overwrite")
    assert replaced.returncode == 0, replaced.stderr
    assert stale.is_file() and not stale.is_symlink() and (out / "receipt.json").is_file()


@pytest.mark.parametrize("kind", ["malformed", "nonfinite", "duplicate-key", "directory", "symlink", "dangling",
                                  "nonstring", "foreign-dataset", "foreign-protocol"])
def test_cli_refuses_invalid_ownership_receipt_even_as_only_artifact(tmp_path, kind):
    out = tmp_path / "occupied"
    out.mkdir()
    receipt = out / "receipt.json"
    valid = '{"dataset":"steam_bundle","protocol":"stage_e_steam_bundle_v3"}'
    payloads = {"malformed": "{", "nonfinite": valid[:-1] + ',"value":NaN}',
                "duplicate-key": valid[:-1] + ',"dataset":"steam_bundle"}',
                "nonstring": '{"dataset":"steam_bundle","protocol":3}',
                "foreign-dataset": valid.replace('"steam_bundle"', '"instacart"'),
                "foreign-protocol": valid.replace('"stage_e_steam_bundle_v3"', '"stage_b1"')}
    if kind == "directory":
        receipt.mkdir()
    elif kind in {"symlink", "dangling"}:
        target = tmp_path / "elsewhere.json"
        if kind == "symlink":
            target.write_text(valid, encoding="utf-8")
        receipt.symlink_to(target)
    else:
        receipt.write_text(payloads[kind], encoding="utf-8")
    denied = _run_cli(tmp_path / "unreadable_raw", out, "--overwrite")
    assert denied.returncode == 1 and "must be a regular, non-symlink Stage E Steam receipt" in denied.stderr
    assert list(out.iterdir()) == [receipt]
    if kind == "directory":
        assert receipt.is_dir()
    elif kind in {"symlink", "dangling"}:
        assert receipt.is_symlink() and receipt.readlink() == target
    else:
        assert receipt.read_text(encoding="utf-8") == payloads[kind]


def test_cli_refuses_to_overwrite_stage_b1_artifacts_preserving_all_bytes(tmp_path):
    out = tmp_path / "stage_b1"
    out.mkdir()
    contents = {"receipt.json": b'{"dataset":"instacart","protocol":"stage_b1","status":"ok"}\n',
                "summary.csv": b"method,recall\nStage B1,0.25\n", "slates.csv": b"original data\n",
                "paired_contrasts.csv": b"original contrast\n", "summary.json": b'{"original":true}\n'}
    for name, payload in contents.items():
        (out / name).write_bytes(payload)
    denied = _run_cli(tmp_path / "unreadable_raw", out, "--overwrite")
    assert denied.returncode == 1 and "foreign or missing dataset/protocol" in denied.stderr
    assert {path.name: path.read_bytes() for path in out.iterdir()} == contents


def test_cli_rejects_lookalike_protocol_without_family_boundary(tmp_path):
    out = tmp_path / "lookalike"
    out.mkdir()
    contents = {"receipt.json": b'{"dataset":"steam_bundle","protocol":"stage_e_steam_bundlex","status":"ok"}',
                "summary.csv": b"original data\n"}
    for name, payload in contents.items():
        (out / name).write_bytes(payload)
    denied = _run_cli(tmp_path / "unreadable_raw", out, "--overwrite")
    assert denied.returncode == 1 and "foreign or missing dataset/protocol" in denied.stderr
    assert {path.name: path.read_bytes() for path in out.iterdir()} == contents


def test_cli_first_publication_failure_keeps_owned_receipt_and_can_recover(catalog, tmp_path):
    strace = shutil.which("strace")
    if strace is None:
        pytest.skip("Linux strace is required for deterministic publication fault injection")
    out = tmp_path / "first-publication"
    # Real CLI: link the receipt first and one result next, then fail the next link.
    failed = subprocess.run([strace, "-qq", "-e", "trace=link", "-e", "inject=link:error=EIO:when=3",
                             *_cli_command(catalog, out)], cwd=tmp_path, env=_cli_env(),
                            capture_output=True, text=True, timeout=45, check=False)
    if "ptrace" in failed.stderr and "Operation not permitted" in failed.stderr and not out.exists():
        pytest.skip("ptrace is unavailable in this environment")
    assert failed.returncode == 1 and "Stage E failed: [Errno 5]" in failed.stderr, failed.stderr
    assert "(INJECTED)" in failed.stderr and "Stage E PASS" not in failed.stdout
    assert {path.name for path in out.iterdir()} == {"receipt.json", "paired_contrasts.csv"}
    claim = read_receipt(out / "receipt.json")
    assert (claim["status"], claim["dataset"], claim["protocol"]) == ("in_progress", "steam_bundle", "stage_e_steam_bundle_v5")
    before = {path.name: path.read_bytes() for path in out.iterdir()}
    denied = _run_cli(catalog, out)
    assert denied.returncode == 1 and "Refusing to overwrite" in denied.stderr
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before
    recovered = _run_cli(catalog, out, "--overwrite")
    assert recovered.returncode == 0, recovered.stderr
    receipt = read_receipt(out / "receipt.json")
    assert receipt["status"] == "ok" and set(receipt["artifacts"]) == {path.name for path in out.iterdir()}


def test_cli_overwrite_is_allowed_on_empty_output(catalog, tmp_path):
    out = tmp_path / "empty"
    out.mkdir()
    result = _run_cli(catalog, out, "--overwrite")
    assert result.returncode == 0, result.stderr
    receipt = read_receipt(out / "receipt.json")
    assert receipt["dataset"] == "steam_bundle" and receipt["status"] == "ok"


def test_cli_heldout_member_genres_only_change_evaluation_but_catalog_changes_cg(tmp_path):
    common, anchor, target = list(range(1, 11)), 0, 99
    train = _bundle(71121, (anchor, *common, target))
    test = _bundle(86672, (anchor, target))
    test_with_genre = {**test, "items": [{"item_id": anchor}, {"item_id": target, "genres": ["puzzle"]}]}
    games = [{"id": item, "genre": "action"} for item in common]
    baseline = _write_raw(tmp_path / "baseline", [train, test], games)
    heldout = _write_raw(tmp_path / "heldout", [train, test_with_genre], games)
    independent = _write_raw(tmp_path / "independent", [train, test], [*games, {"id": target, "genre": "puzzle"}])
    base_data, heldout_data = map(load_steam_bundle_data, (baseline, heldout))
    assert base_data.catalog_item_genres == heldout_data.catalog_item_genres
    assert base_data.evaluation_item_genres[target] == set()
    assert heldout_data.evaluation_item_genres[target] == {"puzzle"}
    for seed in range(32):
        split = split_steam_bundles(base_data.bundles, seed=seed)
        stats = fit_steam_bundle_stats(split)
        [(instance, request)] = build_steam_bundle_instances(split, stats, seed=seed, min_bundle_size=2)
        if instance.instance_id.startswith("bundle-86672:") and request.observed_items == [anchor]:
            break
    else:
        pytest.fail("Could not place the intended anchor and target in the held-out fixture")
    assert instance.target_items == (target,) and target in request.candidate_pool
    cg = "Cooc-MultiLabel-CG"
    assert target not in rank_bundle_request(request, stats, base_data.catalog_item_genres)[cg]
    assert target in rank_bundle_request(request, stats, heldout_data.evaluation_item_genres)[cg]

    outputs = [tmp_path / f"out-{raw.name}" for raw in (baseline, heldout, independent)]
    for raw, out in zip((baseline, heldout, independent), outputs, strict=True):
        result = _run_cli(raw, out, "--seed", str(seed), "--min-bundle-size", "2")
        assert result.returncode == 0, result.stderr
    assert (outputs[0] / "slates.csv").read_bytes() == (outputs[1] / "slates.csv").read_bytes()

    def slates(out):
        with (out / "slates.csv").open(newline="", encoding="utf-8") as stream:
            return {row["method"]: json.loads(row["slate"]) for row in csv.DictReader(stream)}

    base_slates, catalog_slates = map(slates, (outputs[0], outputs[2]))
    assert target not in base_slates[cg] and target in catalog_slates[cg]
    assert all(base_slates[method] == catalog_slates[method] for method in METHODS if method != cg)
    for out, evaluable, coverage in zip(outputs, (0, 1, 1), (None, 0, 1), strict=True):
        rows = read_receipt(out / "summary.json")["summary"]
        row = next(row for row in rows if row["method"] == cg)
        assert row["n_evaluable_genre_bundles"] == evaluable and row["genre_coverage_hit_only"] == coverage


def test_cli_writer_lock_denies_default_and_overwrite_while_first_writer_runs(catalog, tmp_path):
    blocked_raw = tmp_path / "blocked"
    blocked_raw.mkdir()
    fifo = blocked_raw / INPUT_FILES[0]
    os.mkfifo(fifo)
    (blocked_raw / INPUT_FILES[1]).write_bytes((catalog / INPUT_FILES[1]).read_bytes())
    out = tmp_path / "concurrent"
    lock = out / ".stage_e_steam_bundle.lock"
    writer = subprocess.Popen(_cli_command(blocked_raw, out), cwd=tmp_path, env=_cli_env(),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 20
        while not lock.is_dir() and writer.poll() is None and time.monotonic() < deadline:
            time.sleep(.02)
        assert lock.is_dir() and writer.poll() is None
        for flags in ((), ("--overwrite",)):
            denied = _run_cli(catalog, out, *flags)
            assert denied.returncode == 1 and "writer lock already exists" in denied.stderr
            assert list(out.iterdir()) == [lock] and writer.poll() is None
        with os.fdopen(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK), "wb") as stream:
            stream.write((catalog / INPUT_FILES[0]).read_bytes())
        stdout, stderr = writer.communicate(timeout=45)
        assert writer.returncode == 0 and "Stage E PASS" in stdout, stderr
    finally:
        if writer.poll() is None:
            writer.kill()
        writer.communicate()
    receipt = read_receipt(out / "receipt.json")
    assert receipt["status"] == "ok" and set(receipt["artifacts"]) == {path.name for path in out.iterdir()}
