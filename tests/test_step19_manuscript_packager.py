"""Small stored-slate and receipt fixtures; no live data or model inference."""

import json
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import pytest

from slate_basket.analysis import guidebook_h1h2 as g


@pytest.fixture(scope="module")
def pack():
    return runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/19_package_manuscript_assets.py"))


def test_b1_and_table5a_use_correct_eligibility_and_holm(pack):
    focal = pd.DataFrame(dict(user_id=["u", "v", "w", "x"], n_target=[1, 11, 2, 3]))
    sets = {"new_explore": [{1}, set(), {3}, set()]}
    frames, base = {}, []
    for i, method in enumerate(pack["METHODS"]):
        bct = method == "BCT"
        main = pd.DataFrame(dict(recall=[1., 1/11, 0., 0.] if bct else [0., 2/11, .5, 1/3],
                                 catcov=[1., .1, 0., 0.] if bct else [0., .2, .5, .5],
                                 hits=[1., 1, 0, 0] if bct else [0., 2, 1, 1],
                                 covered_categories=[1., 1, 0, 0] if bct else [0., 2, 1, 1],
                                 complete=[1., 0, 0, 0] if bct else [0., 0, 0, 0]))
        explore = pd.DataFrame(dict(recall=[1., np.nan, 0. if i % 2 else 1., np.nan] if bct else
                                    [0., np.nan, 1. if i % 2 else 0., np.nan]))
        frames["all", method, 10] = main
        frames["new_explore", method, 10] = explore
        base.append(dict(method=method, n_orders=4, **main.drop(columns="complete").mean().to_dict(),
                         complete_at_10=main["complete"].iloc[[0, 2, 3]].mean(),
                         explore_recall=explore["recall"].mean(),
                         recall_user_ci_low=.01, recall_user_ci_high=.99,
                         catcov_user_ci_low=.02, catcov_user_ci_high=.98))
    base.append(dict(method="Pool-Ceiling@10", n_orders=4))
    b1, full = pack["uncertainty_tables"](pd.DataFrame(base), frames, focal, sets)
    assert len(b1) == 17 * 5 and set(b1["reference"]) == {"BCT"}
    assert not b1.method.isin(["BCT", *g.CONTROLS]).any()
    for _, group in b1.groupby("metric"):
        assert group.p_holm.tolist() == pytest.approx(g.holm_bonferroni(group.p_value))
    assert b1.loc[b1.metric.eq("Explore-Recall@10"), "n_users"].unique().tolist() == [2]
    assert b1.loc[b1.metric.eq("Hits@10"), "n_users"].unique().tolist() == [4]
    row = full.set_index("method").loc["BCT"]
    assert row.complete_at_10 == pytest.approx(1/3)
    assert row.complete_at_10_all_orders == .25
    assert [row.complete_at_10_user_n_users, row.complete_at_10_all_orders_user_n_users] == [3, 4]
    assert row.recall_user_ci_low == .01
    assert row.hits_user_se > 0 and row.complete_at_10_user_se > 0
    assert row.supplement_bootstrap_seed == g.SEED and row.supplement_n_resamples == 2000
    assert pd.isna(full.set_index("method").at["Pool-Ceiling@10", "hits_user_se"])


def test_target_strata_excludes_test_and_uses_personal_history(pack, tmp_path):
    orders = pd.DataFrame(dict(split=["train", "val", "test", "train"],
                               user_id=["a", "a", "a", "b"], items=[[1], [2], [3, 4], [3]]))
    orders.to_parquet(tmp_path / "orders.parquet")
    np.savez(tmp_path / "train_stats.npz", high_pop_mask=[False, True, False, True, False])
    focal = pd.DataFrame(dict(user_id=["a"], target_items=[[1, 2, 3, 4]], n_target=[4]))
    sets = pack["target_strata"](tmp_path, focal)
    assert sets["repeat"] == [{1, 2}]
    assert sets["new_explore"] == [{3, 4}]
    assert sets["high_pop"] == [{1, 3}]
    assert sets["low_pop"] == [{2, 4}]


def test_table6_standalone_values_use_subset_denominator(pack):
    sets = {s: [{1}, set(), {2}] for s in g.STRATA}
    scores = {(s, m, 10): pd.DataFrame(dict(recall=[1., np.nan, 0.], catcov=[1., np.nan, 1.]))
              for s in g.STRATA for m in pack["COMPOSITION_METHODS"]}
    base = pd.DataFrame(dict(stratum=list(g.STRATA), n_orders=2, estimate=.2))
    table = pack["composition_table"](base, scores, sets)
    assert table["TIFU-KNN_recall_at_10"].tolist() == [.5]*5
    assert table["BCT_catcov_at_10"].tolist() == [1.]*5
    pd.testing.assert_frame_equal(table[base.columns], base)
    with pytest.raises(ValueError, match="denominator"):
        pack["composition_table"](base.assign(n_orders=3), scores, sets)


def test_conversion_is_order_weighted_in_dollars_not_product_of_means(pack):
    focal = pd.DataFrame(dict(split="test", user_id=["a", "b"], order_id=[1, 2], mask_id=g.MAIN,
                              n_target=1, target_items=[[1], [2]]))
    methods = pack["CONVERSION_METHODS"]
    slates = pd.concat([focal[g.KEYS].assign(method=m, slate=[[1], [3]]) for m in methods])
    prices = {"row_sales_mean_price": {1: 2., 2: 10.}, "train_only_unit_price": {1: 4., 2: 20.}}
    fig12 = pd.DataFrame([dict(panel="A", metric="revcov", method=m, price_source=p, n_orders=2, n_users=2,
                               estimate=.5, estimate_ci_low=0., estimate_ci_high=1.)
                          for m in methods for p in prices])
    out = pack["conversion_table"](fig12, focal, slates, prices)
    assert len(out) == 56 and set(out["conversion_rate"]) == {.01, .02, .05, .10}
    assert out.groupby("price_source")["recoverable_sales_value_per_order"].first().to_dict() == {
        "row_sales_mean_price": 1., "train_only_unit_price": 2.}
    row = out.loc[out["method"].eq("AR-Gen") & out["price_source"].eq("train_only_unit_price")
                  & out["conversion_rate"].eq(.1)].iloc[0]
    assert row["revcov_at_10"] == .5 and row["expected_incremental_revenue_per_1000_orders"] == 200
    with pytest.raises(ValueError, match="does not match canonical"):
        pack["conversion_table"](fig12.assign(estimate=.6), focal, slates, prices)


def test_reliability_heldout_only_and_legend_metrics(pack, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    import matplotlib.pyplot as plt

    reliability = pd.DataFrame([dict(split=s, arm=a, bin=i, count=n, n_candidates=2, brier=.12, ece=.03,
                                     mean_prediction=.4 if n else np.nan, empirical_hit_rate=.5 if n else np.nan)
                                for s in ("val_selection", "test", "val_calibration")
                                for a in ("raw_bct_sigmoid", "uncalibrated_m_formula", "calibrated_isotonic")
                                for i, n in enumerate((2, 0))])
    fig = pack["reliability_figure"](reliability)
    assert [ax.get_title() for ax in fig.axes] == ["Validation selection", "Test"]
    for ax in fig.axes:
        assert ax.lines[0].get_xdata().tolist() == ax.lines[0].get_ydata().tolist()
        assert sum("Brier 0.12, ECE 0.03" in t.get_text() for t in ax.get_legend().get_texts()) == 3
    plt.close(fig)


def test_unified_table10_keeps_quality_matched_and_flags_probe(pack, tmp_path):
    dataset = "online_retail_ii"
    focal = pd.DataFrame(dict(split="test", user_id=["a", "b"], order_id=[1, 2], mask_id=g.MAIN))
    ablation, decoder, cost, ab_slates, arm_slates = pack["table10_sources"](tmp_path, dataset)
    ab_methods = ("LLM-SID-Gen", *pack["ABLATORS"], "memorization_probe")
    arms = tuple(pack["ARMS"])
    metrics = dict(recall=.3, catcov=.4, explore_recall=.1, n_orders=2, fallback_rate=.95)
    g.write_artifact(ablation, pd.DataFrame([
        dict(method=m, invalid_or_dup_rate=.1, probe_pre_fill_matched_recall=.002, **metrics) for m in ab_methods]))
    g.write_artifact(decoder, pd.DataFrame([dict(method=m, **metrics) for m in arms]))
    baseline = ("AR-Gen", "TIFU-KNN", "Coverage-Greedy", "Pool-prefix@10", "LLM-Cat->Item", "LLM-Rerank")
    g.write_artifact(cost, pd.DataFrame([
        dict(method=m, gpu_model="A800", precision="fp32", batch_size=1, n_bench_orders=256,
             uses_gpu=True, gpu_sec_per_1k_orders=3.5)
        for m in (*baseline, "LLM-SID-Gen") if m != "Pool-prefix@10"]))

    def keys(methods):
        return pd.concat([focal.assign(method=m, dataset=dataset, seed=g.SEED, pool_id=g.POOL, k=10)
                          for m in methods], ignore_index=True)

    g.write_artifact(ab_slates, keys(ab_methods))
    g.write_artifact(arm_slates, keys(arms))
    index = g.index_of(focal)
    scores = {("all", m, 10): pd.DataFrame(dict(recall=[.1, .3], catcov=[.2, .4]), index=index) for m in baseline}
    scores.update({("new_explore", m, 10): pd.DataFrame(dict(recall=[.2, np.nan]), index=index) for m in baseline})
    result = pack["unified_table10"](tmp_path, dataset, focal, scores).set_index("method")
    assert len(result) == len(arms) + len(ab_methods) + len(baseline)
    assert result.at["TIFU-KNN", "recall"] == pytest.approx(.2)
    assert result.at["TIFU-KNN", "gpu_sec_per_1k_orders"] == 3.5
    assert pd.isna(result.at["no_item_text", "gpu_sec_per_1k_orders"])
    assert pd.isna(result.at["Pool-prefix@10", "gpu_sec_per_1k_orders"])
    probe = result.loc["memorization_probe"]
    assert probe.pre_fill_matched_recall == .002 and probe.fallback_rate == .95 and probe.post_fill_recall == .3
    assert "inflate" in probe.reporting_note
    g.write_artifact(arm_slates, keys(arms).assign(order_id=lambda frame: frame.order_id + 10))
    with pytest.raises(ValueError, match="identical test keys"):
        pack["unified_table10"](tmp_path, dataset, focal, scores)


def test_table11_deltas_are_paired_and_require_full_receipts(pack, tmp_path):
    setting_paths, rows = {}, []
    focal = pd.DataFrame(dict(split="test", user_id=["a", "b"], order_id=[1, 2], mask_id=g.MAIN,
                              target_items=[[0, 1], [0, 1]], n_target=2, observed_items=[[12], [12]]))
    g.write_artifact(g.proc_path(tmp_path, "instacart") / "masks.parquet", focal)
    for setting in g.GAP_SETTINGS:
        meta = dict(dataset="instacart", pool_id=g.POOL, seed=g.SEED, k=10)
        path, bct_path = [tmp_path / f"{name}_{setting}.parquet" for name in ("sid", "bct")]
        pool = tmp_path / f"pool_{setting}.parquet"
        g.write_artifact(path, focal[g.KEYS].assign(method="LLM-SID-Gen", slate=[list(range(10))]*2, **meta))
        g.write_artifact(bct_path, focal[g.KEYS].assign(method="BCT", slate=[list(range(2, 12)), list(range(10))], **meta))
        setting_paths[setting] = dict(dataset="instacart", seed=g.SEED, appendix_c1_passed=True, n_masked_orders=2,
                                      n_users=2, max_test_orders=0, pool_tag=g.POOL, pool_path=str(pool), pool_size=200,
                                      masks=[g.MAIN], category_column="category_id",
                                      sources={"evaluated_slates": str(bct_path)})
        receipt = dict(dataset="instacart", setting=setting, seed=g.SEED, split="test", appendix_c1_passed=True,
                       cohort="full", pool_tag=g.POOL, pool_size=200, n_orders=2, n_users=2, n_eligible_users=2,
                       pool_source=str(pool), slates=str(path), artifacts={path.name: pack["artifact_stamp"](path)})
        g.write_artifact(tmp_path / pack["TABLES"] / "instacart" / f"table11_l5_gaps_{setting}_full.json", receipt)
        for metric in ("Recall@10", "CatCov@10"):
            for name, estimate in (("BCT", .5), ("LLM-SID-Gen", 1.)):
                rows.append(dict(setting=setting, dataset="instacart", name=name, kind="method", metric=metric,
                                 cohort="full" if name == "LLM-SID-Gen" else None, estimate=estimate, k=10,
                                 seed=g.SEED, n_users=2, n_masked_orders=2, pool_tag=g.POOL,
                                 appendix_c1_passed=True, max_test_orders=0))
    g.write_artifact(tmp_path / pack["TABLES"] / "table11_robustness_summary.json", {"settings": setting_paths})
    base = pd.DataFrame(rows)
    cats = {i: i for i in range(13)}
    result = pack["table11_supplement"](tmp_path, base, cats, 2)
    added = result.loc[result.kind.eq("contrast")]
    assert len(added) == 8 and set(added["setting"]) == set(g.GAP_SETTINGS)
    assert set(added["estimate"]) == {.5} and set(added["ci_low"]) == {0} and set(added["ci_high"]) == {1}
    assert set(added["name"]) == {"LLM-SID-Gen - BCT"}
    pd.testing.assert_frame_equal(result.loc[:len(base)-1, base.columns], base)
    with pytest.raises(ValueError, match="full-cohort"):
        pack["table11_supplement"](tmp_path, base, cats, 3)


def test_receipt_and_step8_overlay_fail_closed(pack, tmp_path):
    ds = "complete_journey"
    primary = {p.as_posix() for p in g.fig5_paths(ds).values()}
    untouched = f"outputs/tables/{ds}/table5a_18_{ds}.csv"

    def put(name, value):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)
        return pack["artifact_stamp"](path)

    original = {name: put(name, "legacy") for name in {*primary, untouched}}
    stamps = {p.as_posix(): put(p, "Part 1") for p in pack["expected_outputs"](ds)}
    path = tmp_path / pack["receipt_path"](ds)
    payload = dict(schema=pack["SCHEMA"], datasets=[ds], seed=g.SEED, n_resamples=g.N_BOOT,
                   job_id="42", artifacts=stamps)
    put(path, json.dumps(payload))
    assert pack["verify_receipt"](tmp_path, ds, job_id="42") == len(stamps)
    step8 = pack["step8_builder"]()
    step8.verify_artifacts(tmp_path, original)
    with pytest.raises(ValueError, match="allocation"):
        pack["verify_receipt"](tmp_path, ds, job_id="43")
    put(untouched, "changed outside bundle")
    with pytest.raises(ValueError, match="table5a_18"):
        step8.verify_artifacts(tmp_path, original)
    put(next(iter(primary)), "changed after packaging")
    with pytest.raises(ValueError, match="Stale"):
        pack["verify_receipt"](tmp_path, ds)


def test_index_is_explicit_and_complete(pack):
    index = pack["artifact_index"]()
    assert set(index["tables"]) == {*map(str, range(1, 12)), "Online Appendix B1"}
    assert set(index["figures"]) == {*map(str, range(1, 13)), "App. Fig. 6", "App. B Reliability"}
    assert set(index["diagnostics"]) == {"C.1", "C.2", "C.3"}
    assert index["figures"]["1"]["status"] == "guidebook_only"
    assert index["excluded"]["outputs/tables/table11_guide.csv"]["status"] == "excluded"
