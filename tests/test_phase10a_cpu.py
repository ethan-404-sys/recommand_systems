"""Synthetic protocol checks: split hygiene, paired contrasts and cohort audits."""

from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from slate_basket.analysis import h4_routing_value as h4


def test_stored_classic_and_l5_slates_share_the_k10_prefix_contract():
    frame = pd.DataFrame({"slate": [list(range(20)), list(range(10, 20))], "k": [20, 10]})
    assert h4.stored_top_k(frame).tolist() == [list(range(10)), list(range(10, 20))]
    with pytest.raises(ValueError, match="length-mismatched"):
        h4.stored_top_k(frame.assign(k=10))


def test_history_quintiles_and_novelty_exclude_focal_orders():
    orders = pd.DataFrame([
        ("a", "train", [0]), ("a", "val", [1]), ("a", "test", [2, 3, 4]),
    ], columns=["user_id", "split", "items"])
    val_history, val_lengths = h4.prefocal_history(orders, split="val")
    test_history, test_lengths = h4.prefocal_history(orders, split="test")
    assert val_history == {"a": {0: 1}}
    assert test_history == {"a": {0: 1, 1: 1}}
    assert val_lengths["a"] == 1 and test_lengths["a"] == 2
    counts = np.array([2, 0, 100, 1, 0, 1])
    cutoff = h4.popularity_cutoff(counts)
    assert cutoff == pytest.approx(np.quantile([1, 1, 2, 100], 0.8))
    assert h4.novelty_targets([0, 1, 2, 3, 4], test_history["a"], counts, cutoff) == (
        {0, 1}, {2}, {3, 4})
    changed = orders.copy()
    changed.at[2, "items"] = [1000] * 500
    assert h4.prefocal_history(changed, split="test")[0] == test_history
    index = pd.MultiIndex.from_tuples([(f"u{i}", f"o{i}") for i in range(10)], names=h4.KEYS)
    labels, bounds = h4.history_quintiles(pd.Series([2, 2, 2, 4, 7, 7, 7, 12, 14, 16], index=index))
    assert labels.tolist() == ["Q1", "Q1", "Q1", "Q2", "Q3", "Q3", "Q3", "Q4", "Q5", "Q5"]
    assert [b["n_orders"] for b in bounds] == [3, 1, 3, 1, 2]
    assert bounds[0]["upper_inclusive"] == 2 and bounds[1]["lower_exclusive"] == 2
    _, all_tied = h4.history_quintiles(pd.Series([2] * len(index), index=index))
    assert [b["n_orders"] for b in all_tied] == [len(index), 0, 0, 0, 0]


def test_selection_lock_never_uses_test_labels_or_other_roles():
    selection = pd.DataFrame([
        ("val", "selection", f"u{i:02}", f"v{i}", i, 0.2, 0.4, [100])
        for i in range(20)
    ], columns=["split", "val_role", *h4.KEYS, *h4.FEATURES, "target_items"])
    tuning = selection.assign(val_role="tuning", history_order_count=1000)
    calibration = selection.assign(val_role="calibration", bct_pool_entropy=1000)
    test = selection.assign(split="test", order_id=lambda d: "t" + d["order_id"],
                            history_order_count=50, target_items="poison")
    fit = h4.fit_routing_thresholds(pd.concat([selection, tuning, calibration, test]))
    assert asdict(fit) == asdict(h4.fit_routing_thresholds(selection.drop(columns="target_items")))
    assert fit.n_selection == 20 and fit.mean[0] == -9.5
    assert fit.cutoffs["policy_low_history"][0.2] == (-3.0, 1.0)
    # The high histories shift realized spend to zero instead of re-ranking test to hit 20%.
    decisions = h4.apply_routing_thresholds(test, fit)
    assert decisions["policy_low_history", 0.2].sum() == 0
    shifted = test.assign(history_order_count=0, target_items=None)
    assert h4.apply_routing_thresholds(shifted, fit)["policy_low_history", 0.2].sum() == len(test)
    pd.testing.assert_frame_equal(decisions, h4.apply_routing_thresholds(
        test.sample(frac=1, random_state=1).drop(columns="target_items"), fit))
    with pytest.raises(ValueError, match="selection"):
        h4.fit_routing_thresholds(pd.concat([tuning, test]))


def test_selection_cohort_excludes_only_unmaskable_orders_within_role():
    users = pd.DataFrame([("u", "selection"), ("v", "selection"), ("w", "tuning")],
                         columns=["user_id", "val_role"])
    val_orders = pd.DataFrame([("val", "u", "a", [0, 1]), ("val", "v", "b", [0]), ("val", "w", "c", [0, 1])],
                              columns=["split", *h4.KEYS, "items"])
    masks = pd.DataFrame([("val", "u", "a"), ("val", "w", "c"), ("test", "u", "d"),
                          ("test", "v", "e"), ("test", "w", "f")], columns=["split", *h4.KEYS])
    selection, test = h4.routing_observation_cohorts(masks, users, val_orders)
    assert selection["user_id"].tolist() == ["u"] and len(test) == 3
    with pytest.raises(ValueError, match="mask-eligible"):
        h4.routing_observation_cohorts(masks.iloc[1:], users, val_orders)


def test_observable_features_project_only_h_o_and_pool():
    frame = pd.DataFrame([dict(split="test", val_role="selection", user_id="a", order_id="b",
                               observed_items=[9], candidate_pool=[1, 2], target_items=object(),
                               attainable_recall=object())])

    def score(history, observed, pools):
        assert history == [{1: 2}] and observed == [[9]] and pools == [[1, 2]]
        return [[0.0, 0.0]]

    result = h4.observable_features(frame, {"a": {1: 2}}, pd.Series({"a": 3}), score)
    assert result[h4.FEATURES[0]].item() == 3
    assert result[h4.FEATURES[1]].item() == 0.5
    assert result[h4.FEATURES[2]].item() == pytest.approx(1.0)
    assert "target_items" not in result and "attainable_recall" not in result


def test_exact_random_call_rate_and_user_paired_intervals():
    weights = h4.matched_random_weights(37, 9)
    np.testing.assert_array_equal(weights, h4.matched_random_weights(37, 9))
    assert weights.sum() == pytest.approx(9)
    np.testing.assert_allclose(np.round(200 * weights), 200 * weights)
    index = pd.MultiIndex.from_tuples([("u", 1), ("u", 2), ("v", 1)], names=h4.KEYS)
    estimates, lo, hi, users = h4.user_intervals(np.array([[1, 0], [1, 0], [0, 0]]), index)
    np.testing.assert_array_equal(estimates, [0.5, 0.0])
    assert users == 2 and lo[1] == hi[1] == 0
    decisions = pd.DataFrame({("policy_low_history", 0.3): [True, False, False]}, index=index)
    scores = {method: np.zeros((3, 3)) for method in h4.CHEAP}
    scores[h4.COVRL] = np.ones((3, 3))
    latencies = dict(zip([*h4.CHEAP, h4.COVRL], [1, 2, 100], strict=True))
    out = h4.routing_frontier(decisions, scores, latencies)
    assert set(out["cheap_method"]) == set(h4.CHEAP)
    routed = out.loc[out["policy"].eq("policy_low_history")]
    random = out.loc[out["policy"].eq("random_routing")]
    assert (routed["n_llm_calls"] == random["n_llm_calls"].to_numpy()).all()
    np.testing.assert_allclose(routed["relative_gpu_cost"], 1 / 3)
    np.testing.assert_allclose(routed["delta_vs_all_cheap"], 0.25)  # average across users
    np.testing.assert_allclose(routed["delta_vs_random"], routed["estimate"] - random["estimate"].to_numpy())
    assert (out.loc[out["policy"].eq("all_llm"), "average_latency_ms_p50_proxy"] == 100).all()


def test_unit_prices_join_train_order_and_household_and_reject_invalid_lines():
    transactions = pd.DataFrame([
        (1, 11, 101, 2, 8), (1, 11, 101, 4, 8), (1, 11, 102, 2, 18),
        (1, 11, 103, 0, 1e6), (1, 11, 103, -1, 1e6), (1, 11, 103, 10, 0),
        (1, 12, 101, 1, 1e6), (1, 13, 104, 1, 1e6), (2, 11, 101, 1, 1e6),
    ], columns=["household_key", "BASKET_ID", "PRODUCT_ID", "QUANTITY", "SALES_VALUE"])
    orders = pd.DataFrame([("1", "11", "train"), ("1", "12", "val"), ("1", "13", "test")],
                          columns=[*h4.KEYS, "split"])
    items = pd.DataFrame({"item_idx": [0, 1, 2, 3], "orig_product_id": [101, 102, 103, 104]})
    prices, info = h4.train_unit_prices(transactions, orders, items)
    assert prices == {0: 3, 1: 9, 2: 4, 3: 4}
    assert info["global_train_median_unit_price"] == 4
    assert info["n_valid_train_transaction_lines"] == 3
    assert info["n_items_using_fallback"] == 2


def test_promo_exact_fallback_counts_and_p0_pairing():
    mask = h4.promo_cohort_mask(pd.Series([2, 0, 1, 2]), p=2)
    assert {key: v.sum() for key, v in mask.items()} == {h4.FULL: 4, h4.EXACT: 2, h4.FALLBACK: 2}
    with pytest.raises(ValueError, match="slot count"):
        h4.promo_cohort_mask(pd.Series([4]), p=3)
    orders = [("a", "o1"), ("b", "o2"), ("c", "o3")]
    index = pd.MultiIndex.from_tuples(orders, names=h4.KEYS)
    targets = pd.Series([[0], [0], [0]], index=index)
    realized = pd.Series([[2.], [2.], [2.]], index=index)
    stored = []
    for method in ["BCT", "Coverage-Greedy", "AR-Gen"]:
        for p in range(4):
            for i, (user, order) in enumerate(orders):
                slate = list(range(10)) if not p else list(range(1, 11))
                stored.append(dict(user_id=user, order_id=order, method=method, p=p, slate=slate,
                                   forced_items=slate[:p], exact_store_week_slots=p if i < p else 0))
    table, info = h4.promo_sensitivity(pd.DataFrame(stored), targets, realized, {0: 0})
    assert info["promo_cohort_counts_by_p"][2][h4.EXACT] == 2
    assert info["promo_cohort_counts_by_p"][2][h4.FALLBACK] == 1
    focus = table.loc[table["method"].eq("BCT") & table["metric"].eq("catcov")
                      & table["cohort"].eq(h4.EXACT) & table["cohort_reference_p"].eq(2)]
    assert focus.set_index("p")["n_orders"].to_dict() == {0: 2, 2: 2}
    assert focus.set_index("p")["delta_vs_p0"].to_dict() == {0: 0, 2: -1}
    stored[-1]["exact_store_week_slots"] = 0
    with pytest.raises(ValueError, match="must agree"):
        h4.promo_sensitivity(pd.DataFrame(stored), targets, realized, {0: 0})


def test_fig11_empty_slices_and_fig12_paired_price_sensitivity():
    index = pd.MultiIndex.from_tuples([("u", "o")], names=h4.KEYS)
    targets = pd.Series([[0, 1]], index=index)
    slates = {m: pd.Series([[0, *range(2, 11)]], index=index)
              for m in {*h4.H4_METHODS, *h4.VALUE_METHODS}}
    slates[h4.COVRL] = pd.Series([[1, *range(2, 11)]], index=index)
    fig11, info = h4.history_novelty_table(
        targets, slates, {0: 0, 1: 1}, {"u": {0}}, pd.Series([3], index=index), np.array([3, 1]))
    repeat = fig11.loc[fig11["method"].eq(h4.COVRL) & fig11["reference"].eq(h4.SFT)
                       & fig11["slice"].eq("Repeat") & fig11["metric"].eq("recall")]
    assert repeat["estimate"].item() == repeat["estimate_ci_low"].item() == -1
    assert info["quintiles"][1]["n_orders"] == 0
    assert fig11.loc[fig11["slice"].eq("Q2"), "estimate"].isna().all()
    assert fig11.loc[fig11["method"].eq(h4.RERANK), "annotation"].str.contains("Reference only").all()
    fig12 = h4.price_sensitivity(targets, slates, {
        "row_sales_mean_price": {0: 4, 1: 1}, "train_only_unit_price": {0: 1, 1: 1},
    })
    covrl = fig12.loc[fig12["method"].eq(h4.COVRL)].set_index("price_source")
    assert covrl.loc["train_only_unit_price", "delta_vs_row_sales_mean_price"] == pytest.approx(0.3)
    assert covrl.loc["row_sales_mean_price", "delta_vs_bct"] == pytest.approx(-0.6)
