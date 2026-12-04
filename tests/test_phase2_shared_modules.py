from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, asdict, fields
from threading import Barrier

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from slate_basket.analysis import guidebook_h1h2 as guide
from slate_basket.calibration import workflow
from slate_basket.calibration.isotonic import HitProbabilityCalibrator, raw_hit_probabilities
from slate_basket.data.datasets import SUPPORTED_DATASETS
from slate_basket.data.registry import DATASET_REGISTRY, FROZEN_THREE_DATASETS, get_dataset_spec, list_datasets
from slate_basket.data.statistics import TrainingStatistics
from slate_basket.evaluation.receipts import read_receipt, validate_receipt, write_receipt
from slate_basket.methods.registry import (
    METHOD_REGISTRY, MethodSpec, formal_methods, method_level_map, methods_by_levels, register_method_spec,
)
from slate_basket.models.base import BasketInstance, BatchSlateResult, PredictionRequest, normalize_batch_slates
from slate_basket.retrieval.pool_builder import build_candidate_pool_for_order
from slate_basket.retrieval.sparse_cooc import positive_cooc_sums


def test_dataset_registry_matches_loader_and_frozen_panel_metadata():
    assert tuple(DATASET_REGISTRY) == SUPPORTED_DATASETS == (
        "instacart", "complete_journey", "online_retail_ii", "hm_fashion",
    )
    assert list_datasets(frozen_only=True) == guide.DATASETS == FROZEN_THREE_DATASETS == (
        "instacart", "online_retail_ii", "complete_journey",
    )
    assert list_datasets(role="appendix") == ("complete_journey", "online_retail_ii")
    assert list_datasets(supports_bct=False) == ("hm_fashion",)
    expected = (
        ("Instacart", "aisle_id", "str", False, True, "main_N200", 108_963, True),
        ("Online Retail II", "text_pseudo_category", "str", True, False, "main_N200", 2_770, True),
        ("Complete Journey", "COMMODITY_DESC", "str", True, False, "main_N200", 1_590, True),
        ("H&M Fashion", "product_type_no", "int64", True, False, "nobct_N200", None, False),
    )
    for name, values in zip((*guide.DATASETS, "hm_fashion"), expected, strict=True):
        spec = get_dataset_spec(name)
        assert spec.name == name
        assert (spec.display_name, spec.category_source, spec.user_id_kind, spec.has_prices,
                spec.has_cart_order, spec.default_pool_tag, spec.frozen_test_users, spec.supports_bct) == values
        with pytest.raises(FrozenInstanceError):
            spec.name = "changed"
    with pytest.raises(KeyError):
        get_dataset_spec("not_a_dataset")


LEVEL_GROUPS = {
    "L0": ("Pop", "GP-TopFreq", "TIFU-KNN"),
    "L1": ("BCT", "SASRec"),
    "L2": ("MMR", "DPP"),
    "L3": ("Type-then-Item", "Pairwise-Greedy", "Coverage-Greedy"),
    "L4": ("AR-Gen", "TIGER-Set", "DMSG-H", "DDBC-H"),
    "L5": ("LLM-Rerank", "LLM-Cat->Item", "LLM-SID-Gen", "LLM-SID-Gen+CovRL"),
}


def test_frozen_method_tables_and_order():
    expected = {name: level for level, names in LEVEL_GROUPS.items() for name in names}
    assert tuple(expected) == formal_methods() == guide.FORMAL
    assert list(expected.items()) == list(guide.LEVELS.items()) == list(method_level_map(formal_only=True).items())
    assert guide.L5 == LEVEL_GROUPS["L5"]
    assert guide.L03 == (*LEVEL_GROUPS["L0"], *LEVEL_GROUPS["L1"], *LEVEL_GROUPS["L2"], *LEVEL_GROUPS["L3"])
    assert guide.L04 == (*guide.L03, *LEVEL_GROUPS["L4"])
    assert tuple(guide.CONTROLS.items()) == (("AR-Static", "L4"), ("Pool-prefix@10", "Control"))
    assert method_level_map() == expected | guide.CONTROLS
    assert methods_by_levels("L4", formal_only=False) == (*LEVEL_GROUPS["L4"], "AR-Static")


def test_registry_extensions_are_grouped_by_level_not_insertion_position():
    registry = METHOD_REGISTRY
    for name, level in (("LETTER", "L4"), ("HSTU", "L1"), ("TIGER", "L4")):
        spec = MethodSpec(name, name, level, True, False, True, "fixture")
        registry = register_method_spec(spec, registry=registry)
    assert methods_by_levels(("L0", "L1", "L2", "L3"), registry=registry) == (*guide.L03, "HSTU")
    assert methods_by_levels(("L0", "L1", "L2", "L3", "L4"), registry=registry) == (
        *guide.L04, "LETTER", "HSTU", "TIGER",
    )
    assert methods_by_levels("L5", registry=registry) == guide.L5
    assert set(registry) - set(METHOD_REGISTRY) == {"LETTER", "HSTU", "TIGER"}
    with pytest.raises(ValueError, match="already registered"):
        register_method_spec(METHOD_REGISTRY["Pop"])


@pytest.mark.parametrize("seed", [0, 13, 42])
@pytest.mark.parametrize("dtype", [np.int16, np.float32])
def test_native_csr_pool_equals_dense_with_shortlist_boundary_ties(seed, dtype):
    rng = np.random.default_rng(seed)
    n = 128
    mat = rng.integers(0, 5, (n, n)).astype(dtype)
    mat = np.maximum(mat, mat.T)
    np.fill_diagonal(mat, 0)
    # Deliberately unsorted CSR storage, and many ties around 4*N pruning.
    rev = np.arange(n - 1, -1, -1)
    csr = sparse.csr_matrix((mat[:, rev].ravel(), np.tile(rev, n), np.arange(n + 1) * n), shape=(n, n))
    counts = rng.integers(1, 3, n)
    args = (20, n, counts, counts / 20, counts > 0)
    dense_stats, csr_stats = TrainingStatistics(*args, mat), TrainingStatistics(*args, csr)
    popularity = np.argsort(-counts, kind="stable")
    for observed in ([3, 7], [3, 3, 4, -1, n], [3], []):
        history = dict(zip(range(15), rng.integers(1, 4, 15), strict=True))
        bct_items = rng.choice(n, 20, replace=False)
        bct_scores = rng.integers(0, 4, 20)
        for k in (3, 7, 30):
            for extra in ({}, {"bct_top_items": bct_items, "bct_top_scores": bct_scores}):
                expected = build_candidate_pool_for_order(history, observed, dense_stats, popularity, k, **extra)
                actual = build_candidate_pool_for_order(history, observed, csr_stats, popularity, k, **extra)
                assert actual == expected


def test_sparse_row_sum_accumulates_before_narrowing_and_does_not_densify(monkeypatch):
    matrix = sparse.csr_matrix(np.array([[0, 20_000, 4], [20_000, 0, 8], [4, 8, 0]], dtype=np.int16))

    def no_dense(*args, **kwargs):
        pytest.fail("CSR aggregation must not densify")

    monkeypatch.setattr(sparse.csr_matrix, "toarray", no_dense)
    monkeypatch.setattr(sparse.csr_matrix, "sum", no_dense)
    ids, vals = positive_cooc_sums(matrix, [0, 0, 1])
    np.testing.assert_array_equal(ids, [0, 1, 2])
    np.testing.assert_array_equal(vals, [20_000, 40_000, 16])


def test_float_csr_accumulates_in_the_same_row_order_as_dense():
    rng = np.random.default_rng(13)
    dense = (10 ** rng.uniform(-5, 7, (64, 128))).astype(np.float32)
    dense[rng.random(dense.shape) < 0.5] = 0
    observed = rng.integers(64, size=38).tolist()
    expected = positive_cooc_sums(dense, observed)
    actual = positive_cooc_sums(sparse.csr_matrix(dense), observed)
    for csr, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(csr, reference)


def test_prediction_request_strips_ground_truth_without_aliasing_evaluation_inputs():
    instance = BasketInstance(
        "fixture", "user", "order", "mask", [0], [1], [999], [2, 3], "pool",
        target_categories={999: 98}, candidate_categories={2: 4}, item_prices={2: 0.25}, forced_promo_items=[3],
    )
    request = instance.to_prediction_request()
    assert type(request) is PredictionRequest
    assert {field.name for field in fields(request)} == {
        "dataset", "user_id", "order_id", "mask_id", "history_items", "observed_items", "candidate_pool",
        "pool_id", "candidate_categories", "item_prices", "forced_promo_items", "metadata",
    }
    assert asdict(request) == {key: value for key, value in asdict(instance).items()
                               if key not in ("target_items", "target_categories")} | {"metadata": {}}
    request.candidate_pool.clear()
    request.candidate_categories.clear()
    assert instance.candidate_pool == [2, 3] and instance.candidate_categories == {2: 4}
    with pytest.raises(FrozenInstanceError):
        request.dataset = "changed"


def test_normalize_batch_slates_all_supported_shapes():
    slates, audits, scores = [[2, 1], [7, 4]], [{"fallback_slots": 0}, {}], [{2: 0.8}, {7: 0.3}]
    assert normalize_batch_slates(slates, expected_len=2) == BatchSlateResult(slates)
    assert normalize_batch_slates((slates, audits)) == BatchSlateResult(slates, audits)
    result = BatchSlateResult(slates, audits, scores)
    assert normalize_batch_slates((slates, scores, audits)) == result
    assert normalize_batch_slates(result) is result
    assert normalize_batch_slates(([], [], []), expected_len=0) == BatchSlateResult([], [], [])
    assert normalize_batch_slates((slates, None, None)) == BatchSlateResult(slates)


@pytest.mark.parametrize("raw, length", [
    ([[2]], 2), (([[2]], []), 1), (([[2]], [], [{}]), 1), (BatchSlateResult([[2]], [{}, {}]), None),
])
def test_normalize_batch_slates_rejects_inconsistent_lengths(raw, length):
    with pytest.raises(ValueError, match="Expected|length"):
        normalize_batch_slates(raw, expected_len=length)


def test_normalize_batch_slates_does_not_mislabel_sequence_scores_as_audits():
    with pytest.raises(TypeError, match="scalar sequence scores"):
        normalize_batch_slates(([[2]], [-0.3]))


def calibration_fixture():
    return pd.DataFrame({
        "user_id": ["u1", "u2"], "split": ["val", "val"], "val_role": ["calibration", "calibration"],
        "n_observed": [1, 2], "n_target": [2, 1],
    }), np.array([[0., -1., -2.], [-2., -1., 0.]]), np.array([[True, False, False], [False, True, False]])


@pytest.mark.parametrize("split, role, users", [
    (["val", "test"], ["calibration"] * 2, ["u1", "u2"]),
    (["val"] * 2, ["calibration", "selection"], ["u1", "u2"]),
    (["val"] * 2, ["tuning", "calibration"], ["u1", "u2"]),
    (["val"] * 2, pd.array(["calibration", None], dtype="string"), ["u1", "u2"]),
    (["val"] * 2, ["calibration"] * 2, ["u1", "u1"]),
    (["val"] * 2, ["calibration"] * 2, ["u1", None]),
])
def test_all_workflows_reject_leaky_or_invalid_fit_rows(split, role, users):
    frame, scores, labels = calibration_fixture()
    wrong = frame.assign(split=split, val_role=role, user_id=users)
    for fit in (workflow.probability_fit, workflow.fit_fixed_temperature):
        with pytest.raises(ValueError, match="val/calibration"):
            fit(wrong, scores, labels)
    with pytest.raises(ValueError, match="val/calibration"):
        workflow.fit_train_expected_m_temperature(wrong, scores, np.array([2., 1.]), labels)


def test_fixed_temperature_fit_exactly_matches_legacy_pipeline_and_supports_exposed_subsets():
    frame, scores, labels = calibration_fixture()
    scores, labels = (scores[0], scores[1, :2]), (labels[0], labels[1, :2])
    old = HitProbabilityCalibrator()
    old.fit_expected_m(np.array([1, 2]), np.array([2, 1]))
    raw = np.concatenate([raw_hit_probabilities(s, m) for s, m in zip(scores, (2, 1), strict=True)])
    expected = old.fit_isotonic(raw, np.concatenate(labels))
    model, report = workflow.fit_fixed_temperature(frame, scores, labels)
    assert report == expected
    np.testing.assert_array_equal(workflow.calibrated_hit_probabilities(model, scores[0], 1), old.transform(raw[:3]))
    with pytest.raises(ValueError, match="matching binary candidate labels"):
        workflow.fit_fixed_temperature(frame, scores, (labels[0], labels[1][:1]))


def test_receipt_roundtrip_validation_and_failure_do_not_touch_destination(tmp_path):
    path = tmp_path / "receipt.json"
    initial = {"version": 2, "dataset": "fixture", "nested": {"orders": 4}}
    write_receipt(path, initial)
    assert read_receipt(path) == initial
    validate_receipt(initial, {"version": 2})
    with pytest.raises(ValueError, match="invalid receipt missing"):
        validate_receipt(initial, {"missing": None})
    with pytest.raises(FileExistsError):
        write_receipt(path, {"version": 3})
    with pytest.raises(ValueError):
        write_receipt(path, {"bad": float("nan")}, overwrite=True)
    assert read_receipt(path) == initial
    assert list(tmp_path.iterdir()) == [path]
    write_receipt(path, {"version": 3}, overwrite=True)
    assert read_receipt(path) == {"version": 3}


def test_exclusive_receipt_publication_never_clobbers_a_concurrent_writer(tmp_path, monkeypatch):
    import slate_basket.io as io

    path = tmp_path / "receipt.json"
    link = io.os.link
    barrier = Barrier(2)

    def simultaneous_link(src, dst):
        barrier.wait(timeout=5)
        link(src, dst)

    monkeypatch.setattr(io.os, "link", simultaneous_link)

    def publish(version):
        try:
            write_receipt(path, {"version": version})
            return version
        except FileExistsError:
            return None

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(publish, (1, 2)))
    assert results.count(None) == 1
    assert read_receipt(path)["version"] == next(result for result in results if result is not None)
    assert list(tmp_path.iterdir()) == [path]
