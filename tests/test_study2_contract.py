"""Executable Section 6 contracts; no production orders or model inference."""

from itertools import combinations
import json

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from slate_basket.analysis.study2_structure import (
    FIG6_APPENDIX,
    FIG6_STEM,
    FOCAL_PAIRS,
    MAIN_MASK,
    compute_order_structure_features,
    run_slot_budget_analysis,
    run_study2_analysis,
    run_table8_panel_a,
    run_table8_panel_b,
)
from slate_basket.data.statistics import (
    build_training_statistics,
    build_user_item_history,
    load_training_statistics,
    save_training_statistics,
)
from slate_basket.evaluation.inference import paired_user_bootstrap_ci
from slate_basket.evaluation.metrics import catcov_at_k, recall_at_k
from slate_basket.evaluation.slate_store import load_slates, save_slates


def _key(i, user=None, split="test"):
    return {"split": split, "user_id": user or f"u{i // 2}", "order_id": f"o{i}", "mask_id": MAIN_MASK}


def _order(key, items):
    return {
        **{k: key[k] for k in ("split", "user_id", "order_id")},
        "items": items, "n_items": len(items),
    }


def _slate(key, method, items, k=None):
    return {
        **key, "pool_id": "main_N200", "dataset": "synthetic", "method": method, "seed": 13,
        "level": {"BCT": "L1", "Coverage-Greedy": "L3"}.get(method, "L4"),
        "checkpoint": method, "k": len(items) if k is None else k, "slate": items,
        "latency_ms": 1.0, "forward_passes": 1,
    }


def _finite(df):
    assert not df.empty
    assert np.isfinite(df.select_dtypes(include="number").to_numpy()).all()


def test_training_only_features_and_standardization(tmp_path):
    item_to_cat = {0: 0, 1: 1, 2: 1, 3: 2, 4: 3, 5: 4}
    key = _key(0)
    baskets = [[0, 1, 2, 4], [0, 1, 3, 4], [0, 2, 3, 4], [1, 2, 3, 4], [0, 1, 4, 5]]
    orders = pd.DataFrame([
        *[_order(_key(i + 10, "other", "train"), items) for i, items in enumerate(baskets)],
        _order(_key(100, key["user_id"], "val"), [1, 4, 5]),
        _order(key, [0, 1, 2, 3]),
    ])
    save_training_statistics(build_training_statistics(orders, 6), tmp_path)
    stats = load_training_statistics(tmp_path)
    hist = build_user_item_history(orders, include_val=True)
    masks = pd.DataFrame([
        {**key, "observed_items": [0], "target_items": [1, 2, 3]},
        {**_key(1), "observed_items": [0], "target_items": [1, 3]},
    ])
    pools = pd.DataFrame([
        {**key, "pool_id": "main_N200", "candidate_pool": [1, 3, 4]},
        {**_key(1), "pool_id": "main_N200", "candidate_pool": [1, 3, 4]},
    ])
    frame = compute_order_structure_features(masks, pools, item_to_cat, hist, stats, orders)
    _finite(frame)
    row = frame.iloc[0]
    def npmi(joint, a, b):
        return np.log(joint / (a * b)) / -np.log(joint)

    n12 = npmi(2 / 5, 4 / 5, 3 / 5)
    n23 = npmi(2 / 5, 3 / 5, 3 / 5)
    assert row["n_target"] == 3 and row["n_target_cats"] == 2
    assert row["cat_share"] == pytest.approx(2 / 3)
    assert row["target_concentration"] == pytest.approx(1 / 3)
    assert row["obs_tgt_npmi"] == pytest.approx((npmi(3 / 5, 4 / 5, 4 / 5) + 2 * n12) / 3)
    assert row["within_cat_npmi"] == pytest.approx(n12)
    assert row["cross_cat_npmi"] == pytest.approx((n12 + n23) / 2)
    assert bool(row["has_within_cat_pairs"])
    assert row["mixed_repeat_new"] == 1 and row["history_length"] == 3
    assert row["mean_target_pop"] == pytest.approx(2 / 3)
    assert row["candidate_reachability"] == pytest.approx(2 / 3)
    assert frame.iloc[1]["within_cat_npmi"] == 0.0
    assert not bool(frame.iloc[1]["has_within_cat_pairs"])

    # Neither changing other test rows nor removing the held-out baskets from
    # the standardization input may change this order's standardized features.
    changed = compute_order_structure_features(
        masks.iloc[:1], pools.iloc[:1], item_to_cat, hist, stats, orders[orders["split"].eq("train")],
    )
    pd.testing.assert_series_equal(changed.iloc[0], row)
    assert {f"{col}_std" for col in ("obs_tgt_npmi", "within_cat_npmi", "cross_cat_npmi", "mean_target_pop")} <= set(frame)


def test_distinct_target_categories_make_reversals_impossible():
    item_to_cat = {0: 0, 1: 1, 2: 2, 3: 2, 4: 3}
    targets = {0, 1, 2}
    # Every subset can be a slate prefix. Fillers may share target categories
    # but can never count toward CatCov without an exact target hit.
    prefixes = [s for k in range(6) for s in combinations(item_to_cat, k)]
    scores = [(recall_at_k(s, targets, len(s)), catcov_at_k(s, targets, item_to_cat, len(s)))
              for s in prefixes]
    assert all(item == cat for item, cat in scores)
    assert all((ia - ib) * (ca - cb) >= 0 for (ia, ca), (ib, cb) in combinations(scores, 2))

    features, slates = [], []
    methods = sorted({method for pair in FOCAL_PAIRS for method in pair})
    for i, (recall, catcov) in enumerate(scores):
        key = _key(i)
        features.append({
            **key, "n_target": 3, "target_concentration": 0.0, "cat_share": 1.0, "cat_share_sq": 1.0,
            "obs_tgt_npmi_std": 0.0, "within_cat_npmi_std": 0.0, "cross_cat_npmi_std": 0.0,
            "mixed_repeat_new": 0, "mean_target_pop_std": 0.0, "candidate_reachability": 1.0,
            "history_length": 0,
        })
        for method, (r, c) in zip(methods, [(recall, catcov), scores[-1 - i], scores[i // 2]]):
            slates.append({**key, "method": method, "recall": r, "catcov": c})
    panel_a = run_table8_panel_a(pd.DataFrame(slates), pd.DataFrame(features))
    _finite(panel_a)
    assert len(panel_a["pair"].unique()) == 4
    assert set(panel_a["term"]) == {"intercept"}
    assert (panel_a[["reversal_rate", "coef", "se", "ci_low", "ci_high"]] == 0.0).all().all()
    assert panel_a["tie_rate"].between(0, 1).all()
    assert panel_a.loc[panel_a["pair"].eq("Pooled"), "tie_rate"].iat[0] > 0


def test_table8_strict_ties_and_user_clustered_coefficients():
    features, slates, reversal, gain = [], [], [], []
    # 3 target shares at fixed |T|; scores are exact multiples of the order's
    # metric denominators, and each user contributes two correlated orders.
    outcomes = [
        (3, 1, 2, 2), (3, 1, 2, 2), (1, 1, 2, 1), (2, 1, 2, 2),
        (2, 2, 1, 1), (3, 2, 1, 1), (2, 1, 0, 0), (1, 1, 1, 1),
        (1, 1, 2, 2), (2, 2, 2, 1), (2, 2, 3, 3), (3, 3, 1, 1),
    ]
    for i, (ha, ca, hb, cb) in enumerate(outcomes):
        key = _key(i)
        n_categories = (2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4)[i]
        share = n_categories / 5
        features.append({
            **key, "n_target": 5, "target_concentration": 1 - share,
            "cat_share": share, "cat_share_sq": share**2,
            "obs_tgt_npmi_std": 0.0, "within_cat_npmi_std": 0.0, "cross_cat_npmi_std": 0.0,
            "mixed_repeat_new": 0, "mean_target_pop_std": 0.0, "candidate_reachability": 1.0,
            "history_length": 0,
        })
        reversal.append(int((ha - hb) * (ca - cb) < 0))
        gain.append((cb - ca) / n_categories)
        for method, hits, cats in [("BCT", ha, ca), ("Coverage-Greedy", hb, cb)]:
            slates.append({**key, "method": method, "recall": hits / 5, "catcov": cats / n_categories})
    features, slates = pd.DataFrame(features), pd.DataFrame(slates)
    for result, y, terms in [
        (run_table8_panel_a(slates, features), reversal, ["target_concentration"]),
        (run_table8_panel_b(slates, features), gain, ["cat_share", "cat_share_sq"]),
    ]:
        result = result.loc[result["pair"].eq("Coverage-Greedy - BCT")].set_index("term")
        _finite(result)
        assert set(result.index) == {"intercept", *terms}
        design = features[terms].assign(intercept=1.0)[["intercept", *terms]]
        model = sm.OLS(y, design).fit(
            cov_type="cluster", cov_kwds={"groups": features["user_id"]}, use_t=True,
        )
        np.testing.assert_allclose(result["coef"], model.params, atol=1e-12)
        np.testing.assert_allclose(result["se"], model.bse, atol=1e-12)
        np.testing.assert_allclose(result[["ci_low", "ci_high"]], model.conf_int(), atol=1e-12)
        assert (result["n_obs"] == len(outcomes)).all()
        assert (result["reversal_rate"] == np.mean(reversal)).all()
        assert (result["tie_rate"] == np.mean([ha == hb or ca == cb for ha, ca, hb, cb in outcomes])).all()


def test_slot_budgets_use_prefixes_exact_policies_and_user_bootstrap(tmp_path):
    keys = [_key(0), _key(1), _key(2)]
    masks = pd.DataFrame([{**key, "target_items": [1, 2]} for key in keys])
    filler = list(range(10, 20))
    slates = pd.DataFrame([
        *[_slate(key, "BCT", filler) for key in keys],
        # Store a separate shorter BCT policy: prefix methods use the K=10 list.
        *[_slate(key, "BCT", [2]) for key in keys],
        *[_slate(key, "Coverage-Greedy", [1, *filler[:9]] if i < 2 else filler, k=20)
          for i, key in enumerate(keys)],
        *[_slate(key, "DMSG-H", [2, *filler[:4]]) for key in keys],
    ])
    result = run_slot_budget_analysis(slates, masks, {1: 1, 2: 2}, tmp_path, n_bootstrap=100)
    _finite(result)
    assert set(result["k"]) == {1, 5, 10}
    assert set(result.loc[result["method"].eq("DMSG-H"), "k"]) == {5}
    assert set(result["metric"]) == {"Recall", "CatCov", "CoveredCategories"}
    assert set(result["n_obs"]) == {3} and set(result["n_users"]) == {2}
    row = result.loc[(result["method"] == "Coverage-Greedy") & (result["k"] == 1)
                     & (result["metric"] == "CatCov")].iloc[0]
    ci = paired_user_bootstrap_ci(np.array([0.5, 0.0]), np.zeros(2), n_resamples=100)
    assert row["mean"] == pytest.approx(0.25)
    assert row["bct_mean"] == 0.0
    assert row["delta_vs_bct"] == ci["mean"]
    for field in ("se", "ci_low", "ci_high"):
        assert row[field] == pytest.approx(ci[field])
    pd.testing.assert_frame_equal(result, pd.read_csv(tmp_path / "fig7_slot_budget.csv"))
    assert (tmp_path / "fig7_slot_budget.png").stat().st_size > 1000


@pytest.mark.parametrize("with_ar", [False, True])
def test_study2_end_to_end_on_stored_slates(tmp_path, with_ar):
    rng = np.random.default_rng(27)
    item_to_cat = {i: i // 6 for i in range(60)}
    masks, pools, slates, orders = [], [], [], []
    methods = ["BCT", "Coverage-Greedy", "AR-Gen"] if with_ar else ["BCT", "Coverage-Greedy"]
    for i in range(70):
        # Support all five target category counts and several target-size FE.
        n_cats = 1 + i % 5
        n_tgt = 4 + (i // 5) % 3 if n_cats < 5 else 5
        targets = [*range(n_tgt - n_cats + 1), *range(6, n_cats * 6, 6)]
        observed = rng.choice(list(set(item_to_cat) - set(targets)), size=5, replace=False).tolist()
        pool = sorted(set(item_to_cat) - set(observed))
        key = _key(i)
        masks.append({**key, "observed_items": observed, "target_items": targets})
        pools.append({**key, "pool_id": "main_N200", "candidate_pool": pool})
        orders.extend([
            _order(key, observed + targets),
            _order(_key(i, key["user_id"], "train"),
                   rng.choice(60, size=5 + i % 6, replace=False).tolist()),
        ])
        filler = list(set(pool) - set(targets))
        for method in methods:
            hits = rng.choice(targets, size=rng.integers(len(targets) + 1), replace=False).tolist()
            if i == 1 and method in {"BCT", "Coverage-Greedy"}:
                # Three hits in one category lose to two in distinct categories.
                hits = targets[:3] if method == "BCT" else [targets[0], targets[-1]]
            top = rng.permutation(hits + filler[:10 - len(hits)]).tolist()
            slates.append(_slate(key, method, top + filler[10:20] if with_ar else top))
    orders = pd.DataFrame(orders)
    stats = build_training_statistics(orders, 60)
    slate_path = tmp_path / "slates.parquet"
    save_slates(pd.DataFrame(slates), slate_path)
    tables, figures = tmp_path / "tables", tmp_path / "figures"
    summary = run_study2_analysis(
        "synthetic", load_slates(slate_path), pd.DataFrame(masks), pd.DataFrame(pools), orders,
        item_to_cat, stats, tables, figures, n_bootstrap=50,
    )
    assert summary["slot_budgets"] == ([1, 5, 10, 20] if with_ar else [1, 5, 10])
    assert summary["n_test_orders"] == 70
    assert len(summary["pairs_at_main_k"]) == (4 if with_ar else 2)
    assert summary["table8_panel_a_coefficients"] > 0 and summary["table8_panel_b_coefficients"] > 0
    assert json.loads(
        (tables / "study2_summary_synthetic.json").read_text(),
        parse_constant=lambda x: pytest.fail(f"Nonfinite summary value: {x}"),
    ) == summary

    for stem in [
        "table8_determinants_reversal_and_gains", f"{FIG6_STEM}_reversal", f"{FIG6_STEM}_gains",
        FIG6_APPENDIX, "fig7_slot_budget",
    ]:
        _finite(pd.read_csv(tables / f"{stem}.csv"))
    for stem in [FIG6_STEM, FIG6_APPENDIX, "fig7_slot_budget"]:
        png = (figures / f"{stem}.png").read_bytes()
        assert png.startswith(b"\x89PNG\r\n\x1a\n") and len(png) > 1000
    reversal = pd.read_csv(tables / f"{FIG6_STEM}_reversal.csv")
    boundary = reversal.loc[reversal["concentration_bin_upper"] == 0]
    assert len(boundary) == (3 if with_ar else 1)
    assert (boundary["reversal_rate"] == 0.0).all()
    assert (boundary["n_obs"] > 0).all()
    assert reversal.loc[
        reversal["pair"].eq("Coverage-Greedy - BCT") & reversal["concentration_bin_upper"].gt(0),
        "reversal_rate",
    ].gt(0).any()
    fig6 = pd.read_csv(tables / f"{FIG6_STEM}_gains.csv")
    appendix = pd.read_csv(tables / f"{FIG6_APPENDIX}.csv")
    assert set(fig6["n_target"]) == {5}
    assert set(fig6["n_target_cats"]) == {1, 2, 3, 4, 5}
    np.testing.assert_allclose(
        fig6["delta_catcov_pp"] * fig6["n_target_cats"] / 100, appendix["delta_covered_categories"],
        atol=1e-14,
    )
    if with_ar:
        no_pairs = fig6.loc[fig6["dependence"].eq("within_cat_npmi") & fig6["n_target_cats"].eq(5)]
        assert no_pairs["tercile"].tolist() == ["No pairs"]
