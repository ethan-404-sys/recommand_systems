import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from slate_basket.analysis.economic_value import (
    compute_conversion_sensitivity,
    compute_revcov_summary,
    load_complete_journey_promotions,
    prepare_complete_journey_simulation_orders,
    run_economic_value_analysis,
    run_promotional_slot_simulation,
)
from slate_basket.evaluation.inference import paired_user_bootstrap_ci
from slate_basket.evaluation.metrics import recall_at_k, revcov_at_k


@pytest.fixture
def journey(tmp_path):
    categories = {1: 1, 2: 2, 3: 1, 4: 4, 5: 5, 6: 6, 9: 9}
    categories.update({item: 0 for item in range(20, 29)})
    items = pd.DataFrame({
        "item_idx": list(categories),
        "orig_product_id": [1000 + item for item in categories],
        "category_id": list(categories.values()),
    })
    items_path = tmp_path / "items.parquet"
    items.to_parquet(items_path, index=False)
    pd.DataFrame(
        [(101, 10, 3), (987, 99, 3), (101, 10, 3), (102, 11, 3)],
        columns=["BASKET_ID", "STORE_ID", "WEEK_NO"],
    ).to_csv(tmp_path / "transaction_data.csv", index=False)
    pd.DataFrame(
        [
            (1003, 10, 3, "0", "A"),  # exact (mailer only)
            (1009, 10, 3, "1", "0"),  # exact but already observed
            (1002, 10, 3, "0", "0"),  # no promotion
            (9999, 10, 3, "1", "A"),  # outside the catalog
            (1004, 10, 2, "2", "0"),  # same store, wrong week
            (1004, 11, 3, "1", "0"),  # another store in week 3
            (1005, 12, 3, "0", "B"),
            (1006, 13, 1, "1", "0"),
            (1006, 10, 4, "1", "0"),  # not yet visible at either focal basket
            (1006, 12, 4, "1", "0"),
        ],
        columns=["PRODUCT_ID", "STORE_ID", "WEEK_NO", "display", "mailer"],
    ).to_csv(tmp_path / "causal_data.csv", index=False)
    pool = [1, *range(20, 28), 2, 3, 4, 5, 6, 9, 28]
    orders = pd.DataFrame([{
        "dataset": "complete_journey", "split": "test", "mask_id": "half_basket_main",
        "user_id": "u1", "order_id": "101", "candidate_pool": pool,
        "observed_items": [9], "target_items": [1, 2, 3], "target_sales_values": [1.0, 8.0, 1.0],
        "bct_scores": list(range(len(pool), 0, -1)),
        "hit_probs": [0.95, *([0.01] * 8), 0.8, 0.91, 0.01, 0.01, 0.01, 0.99, 0.01],
    }])
    return items_path, categories, orders


def _score_row(method, user, order, recall, revcov, **overrides):
    return {
        "dataset": "complete_journey", "split": "test", "mask_id": "half_basket_main", "k": 10,
        "user_id": user, "order_id": order, "method": method, "recall": recall, "revcov": revcov,
        **overrides,
    }


def test_revcov_favors_high_value_complements_and_pairs_by_user():
    prices = {1: 1.0, 2: 9.0}
    targets = set(prices)
    cheap_recall, expensive_recall = (recall_at_k([item], targets, 10) for item in targets)
    cheap, expensive = (revcov_at_k([item], targets, prices, 10) for item in (1, 2))
    assert cheap_recall == expensive_recall == 0.5
    assert (cheap, expensive) == (0.1, 0.9)
    frame = pd.DataFrame([
        _score_row("BCT", "u1", "1", cheap_recall, cheap),
        _score_row("Coverage-Greedy", "u2", "3", 0.5, 0.2),
        _score_row("BCT", "u1", "2", 0.5, 0.4),
        _score_row("BCT", "u2", "3", 0.5, 0.6),
        _score_row("Coverage-Greedy", "u1", "2", 0.5, 0.6),
        _score_row("Coverage-Greedy", "u1", "1", expensive_recall, expensive),
        _score_row("BCT", "u1", "1", 1.0, 1.0, split="val"),
        _score_row("BCT", "u1", "1", 1.0, 1.0, dataset="instacart"),
        _score_row("BCT", "u1", "1", 1.0, 1.0, mask_id="leave_one"),
        _score_row("BCT", "u1", "1", 1.0, 1.0, k=5),
    ])
    summary = compute_revcov_summary(frame).set_index("method")
    assert summary.loc["BCT", "revcov"] == pytest.approx((0.1 + 0.4 + 0.6) / 3)
    cg = summary.loc["Coverage-Greedy"]
    assert cg["n_users"] == 2
    assert cg["n_orders"] == 3
    assert cg["revcov_minus_recall"] == pytest.approx((0.9 + 0.6 + 0.2) / 3 - 0.5)
    expected = paired_user_bootstrap_ci(np.array([0.75, 0.2]), np.array([0.25, 0.6]))
    for key, field in (("mean", "delta_vs_bct"), ("ci_low", "delta_ci_low"), ("ci_high", "delta_ci_high")):
        assert cg[f"revcov_{field}"] == pytest.approx(expected[key])
    with pytest.raises(ValueError, match="same test orders"):
        compute_revcov_summary(frame.drop(index=1))


def test_loader_exact_pair_and_time_safe_global_fallback(tmp_path, journey):
    items_path, _, _ = journey
    promotions = load_complete_journey_promotions(tmp_path, items_path, ["101", "102"], chunksize=2)
    assert promotions.order_store_week == {101: (10, 3), 102: (11, 3)}
    assert promotions.store_week_items == {(10, 3): {3, 9}, (11, 3): {4}}
    assert promotions.select("101", [6, 5, 4, 3, 2], 3) == ([3, 4, 5], 1)
    assert promotions.select("102", [6, 5, 4, 3, 2], 3) == ([4, 3, 5], 1)
    with pytest.raises(ValueError, match="even after backfill"):
        promotions.select("101", [1, 2, 3], 2)


def test_adaptation_reuses_forced_category_and_zero_loss_is_exact(tmp_path, journey):
    items_path, categories, orders = journey
    promotions = load_complete_journey_promotions(tmp_path, items_path, ["101"], chunksize=2)
    path = tmp_path / "slates.parquet"
    scored, panel = run_promotional_slot_simulation(orders, promotions, categories, slates_path=path)
    assert (panel.loc[panel["p"].eq(0), ["loss_pp", "loss_ci_low", "loss_ci_high"]] == 0.0).all().all()
    assert set(panel["p"]) == {0, 1, 2, 3}
    one_slot = panel.loc[panel["p"].eq(1)].set_index("method")
    assert one_slot.loc["BCT", "loss_pp"] == 50.0
    assert one_slot.loc["Coverage-Greedy", "loss_pp"] == 0.0
    assert one_slot.loc["BCT", "revcov"] == 0.2
    assert one_slot.loc["Coverage-Greedy", "revcov"] == 1.0
    assert (scored["sales_value"] == 10.0).all()
    assert not scored["method"].eq("AR-Gen").any()
    for row in pd.read_parquet(path).itertuples(index=False):
        assert len(set(row.slate)) == 10
        assert 9 not in row.slate
        assert row.slate[:row.p].tolist() == [3, 4, 5][:row.p]
        assert row.exact_store_week_slots == min(row.p, 1)


@pytest.mark.parametrize("use_batch_model", [False, True])
def test_ar_gen_conditions_on_promotions_and_respects_pool(tmp_path, journey, use_batch_model):
    items_path, categories, orders = journey
    promotions = load_complete_journey_promotions(tmp_path, items_path, ["101"])
    received = []

    def decode(user, observed, pool, k):
        assert user == "u1"
        assert set(observed).isdisjoint(pool)
        received.append(list(observed))
        return pool[:k]

    class Model:
        cfg = SimpleNamespace(max_obs=3)

        def generate_slates_batch(self, histories, observed, pools, k):
            assert histories == [{99: 2}]
            return [decode("u1", obs, pool, k) for obs, pool in zip(observed, pools)], [0.0]

    scored, panel = run_promotional_slot_simulation(
        orders, promotions, categories, slates_path=tmp_path / "ar.parquet",
        ar_gen=Model() if use_batch_model else decode, ar_user_history={"u1": {99: 2}},
    )
    assert received == [[9], [9, 3], [9, 3, 4], [3, 4, 5, 9] if use_batch_model else [9, 3, 4, 5]]
    assert panel.loc[panel["method"].eq("AR-Gen") & panel["p"].eq(0), "loss_pp"].iat[0] == 0.0
    assert scored.loc[scored["method"].eq("AR-Gen") & scored["p"].eq(3), "slate"].iat[0][:3].tolist() == [3, 4, 5]


def test_bad_ar_completion_is_rejected(tmp_path, journey):
    items_path, categories, orders = journey
    promotions = load_complete_journey_promotions(tmp_path, items_path, ["101"])
    with pytest.raises(ValueError, match="AR-Gen produced an invalid"):
        run_promotional_slot_simulation(
            orders, promotions, categories, slates_path=tmp_path / "invalid.parquet",
            ar_gen=lambda user, observed, pool, k: [9] * k,
        )


def test_conversion_uses_per_order_covered_dollars_before_averaging():
    results = compute_conversion_sensitivity(pd.DataFrame({
        "method": ["BCT", "BCT"], "p": [0, 0], "sales_value": [10.0, 30.0], "revcov": [0.8, 0.2],
    }))
    assert results["recoverable_sales_value_per_order"].tolist() == [7.0] * 4
    assert results["conversion_rate"].tolist() == [0.05, 0.1, 0.2, 0.3]
    assert results["expected_incremental_revenue_per_order"].tolist() == [7 * r for r in [0.05, 0.1, 0.2, 0.3]]
    assert results["expected_incremental_revenue_per_1000_orders"].tolist() == [
        7 * r * 1000 for r in [0.05, 0.1, 0.2, 0.3]
    ]


def test_prepare_simulation_uses_calibration_only_and_aligned_realized_sales():
    masks = pd.DataFrame([
        ("val", "tune", "100", [2], [3]),
        ("val", "cal", "200", [2], [3]),
        ("test", "cal", "300", [1], [3, 2]),
    ], columns=["split", "user_id", "order_id", "observed_items", "target_items"])
    masks = masks.assign(mask_id="half_basket_main", n_observed=1, n_target=[1, 1, 2])
    pools = masks[["split", "mask_id", "user_id", "order_id"]].assign(candidate_pool=[[3, 4], [3, 4], [3, 2]])
    users = pd.DataFrame({"user_id": ["tune", "cal"], "val_role": ["tuning", "calibration"]})
    orders = pd.DataFrame([
        ("train", "cal", "10", [4], [99.0]),
        ("val", "cal", "200", [2, 3], [10.0, 15.0]),
        ("test", "cal", "300", [1, 2, 3], [20.0, 25.0, 30.0]),
    ], columns=["split", "user_id", "order_id", "items", "sales_values"])
    seen = []

    class BCT:
        def score_batch_candidates(self, histories, observed, candidates):
            seen.append((histories, observed, candidates))
            return np.array([[2.0, 0.0]])

    ready = prepare_complete_journey_simulation_orders(pools, masks, orders, users, BCT()).iloc[0]
    assert seen == [([{4: 1}], [[2]], [[3, 4]]), ([{4: 1, 2: 1, 3: 1}], [[1]], [[3, 2]])]
    assert ready["target_sales_values"] == [30.0, 25.0]
    assert ready["bct_scores"].tolist() == [2.0, 0.0]
    assert ready["hit_probs"].tolist() == pytest.approx([1 - 1e-6, 1e-6])


def test_orchestrator_writes_figure_tables_and_fallback_audit(tmp_path, journey):
    items_path, _, orders = journey
    per_order = pd.DataFrame([
        _score_row("BCT", "u1", "101", 0.5, 0.4),
        _score_row("DPP", "u1", "101", 0.5, 0.6),
        _score_row("Coverage-Greedy", "u1", "101", 0.5, 0.7),
    ])
    out = tmp_path / "tables"
    fig_dir = tmp_path / "figures"
    summary = run_economic_value_analysis(
        per_order, orders, tmp_path, items_path, out, out_slate_dir=tmp_path / "slates",
        out_fig_dir=fig_dir, chunksize=2,
    )
    assert summary["exact_store_week_promo_rate"] == pytest.approx(1 / 3)
    assert summary["exact_store_week_promo_rate_by_p"] == {"1": 1.0, "2": 0.0, "3": 0.0}
    assert summary["exact_store_week_slot_rate"] == 0.5
    assert json.loads((out / "economic_value_summary_complete_journey.json").read_text()) == summary
    assert len(pd.read_csv(out / "table_sec8_revcov.csv")) == 3
    assert len(pd.read_csv(out / "table_sec8_promotional_slots.csv")) == 8
    assert len(pd.read_csv(out / "table_sec8_conversion_sensitivity.csv")) == 32
    with Image.open(fig_dir / "fig12_revenue_and_promotional_slots.png") as fig:
        assert fig.format == "PNG"
        assert fig.width > fig.height > 0
        fig.verify()


def test_revcov_clamps_floating_point_sum_order_drift():
    from slate_basket.evaluation.metrics import revcov_at_k

    # Distinct summation orders of identical float prices can drift above 1.0 by 1 ULP.
    prices = {1: 0.1, 2: 0.2, 3: 0.3, 4: 0.7, 5: 1.1, 6: 2.3}
    val = revcov_at_k([6, 4, 2, 5, 3, 1], set(prices), prices, k=6)
    assert 0.0 <= val <= 1.0
    assert val == pytest.approx(1.0)

    per_order = pd.DataFrame([
        _score_row("BCT", "u1", "101", 1.0, 1.0),
        _score_row("MMR", "u1", "101", 1.0, 1.0 + 2.22e-16),
    ])
    summary = compute_revcov_summary(per_order, k=10, n_bootstrap=10, bootstrap_seed=7)
    assert float(summary.loc[summary["method"] == "MMR", "revcov"].iloc[0]) == pytest.approx(1.0)
