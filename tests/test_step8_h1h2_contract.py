"""Small synthetic contracts; no live model inference or experiment files."""

from pathlib import Path
import json
import runpy

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from slate_basket.analysis import guidebook_h1h2 as g
from slate_basket.data.statistics import TrainingStatistics


def test_formal_ranks_and_rank_bootstrap_ignore_controls():
    assert [len(g.L03), len(g.L04), len(g.FORMAL)] == [10, 14, 18]
    assert len(set(g.FORMAL) - {"Pop"}) == 17
    assert not set(g.FORMAL) & set(g.CONTROLS)
    methods = [*g.FORMAL, *g.CONTROLS, "Pool-Ceiling@10"]
    recall = list(range(18, 0, -1)) + [100, -100, 300]
    catcov = [0] + list(range(17, 0, -1)) + [-100, -500, 800]
    table = g.formal_ranks(pd.DataFrame(dict(method=methods, recall=recall, catcov=catcov)))
    assert table.loc[:17, "rank_recall"].tolist() == list(range(1, 19))
    assert table.loc[18:, ["rank_recall", "rank_catcov"]].isna().all().all()
    rec, cov = (pd.DataFrame([v, v, v], columns=methods) for v in (recall, catcov))
    rho = g.rank_intervals(rec, cov, ["a", "b", "c"])
    assert rho["rho_17"]["estimate"] == pytest.approx(1)
    assert rho["rho_18"]["estimate"] < 1
    assert all(row["valid_draws"] == 2000 for row in rho.values())


def test_holm_stepdown_and_preplanned_missing_hypothesis():
    assert g.holm_bonferroni([.04, .01, .03]).tolist() == pytest.approx([.06, .03, .06])
    a = g.holm_bonferroni([np.nan, .01, 1, .02])
    assert a[1:].tolist() == pytest.approx([.04, 1, .06])
    assert np.isnan(a[0])
    rows = [{"family": "A", "p_value": .03}, {"family": "A", "p_value": .02},
            {"family": "B", "p_value": .02}]
    g.adjust_rows(rows)
    assert [r["p_holm"] for r in rows] == pytest.approx([.04, .04, .02])


def test_lind_mehlum_requires_two_directional_slopes_and_interior_vertex():
    cov = np.diag([.0001, .0001])
    fit = g.lind_mehlum(2., -1., cov, 0., 2., 80)
    assert fit["vertex"] == pytest.approx(1.)
    assert fit["inverted_u_supported"]
    assert fit["lower_slope"] > 0 > fit["upper_slope"]
    assert fit["p_value"] == max(fit["p_lower_positive"], fit["p_upper_negative"])
    boundary = g.lind_mehlum(2., -1., cov, 0., 1., 80)
    assert not boundary["vertex_in_support"]
    assert boundary["p_upper_negative"] == pytest.approx(.5)
    assert not boundary["inverted_u_supported"]
    weak = g.lind_mehlum(2., -1., 10_000*cov, 0., 2., 80)
    assert weak["vertex_in_support"] and not weak["inverted_u_supported"]
    assert not g.lind_mehlum(-2., 1., cov, 0., 2., 80)["inverted_u_supported"]


def _focal():
    return pd.DataFrame({"split": ["val", "val", "test", "val"], "user_id": ["u", "v", "u", "w"],
                         "order_id": ["u1", "v1", "u2", "w1"], "mask_id": g.MAIN})


def _slates(focal, methods):
    return pd.concat([focal.assign(method=m) for m in methods], ignore_index=True)


def test_table7_never_falls_back_to_test_or_partial_selection():
    users = pd.DataFrame({"user_id": ["u", "v", "w"], "val_role": ["selection", "tuning", "calibration"]})
    focal = g.selection_cohort(_focal(), users)
    assert focal["order_id"].tolist() == ["u1"]
    base = _slates(focal, g.L04)
    assert [len(x) for x in g.selection_methods(base, None, focal)] == [10, 14]
    l5 = _slates(focal, g.L5).assign(val_role="selection")
    assert [len(x) for x in g.selection_methods(base, l5, focal)] == [10, 14, 18]
    with pytest.raises(ValueError, match="test fallback"):
        g.selection_methods(base, l5.assign(split="test", order_id="u2"), focal)
    with pytest.raises(ValueError, match="val_role"):
        g.selection_methods(base, l5.assign(val_role="tuning"), focal)
    with pytest.raises(ValueError, match="formal methods"):
        g.selection_methods(base, l5.iloc[:-1], focal)
    with pytest.raises(ValueError, match="out-of-cohort"):
        g.selection_methods(base, l5.assign(user_id="v", order_id="v1"), focal)


def test_probe_pool_identical_under_both_contexts_and_disjoint_distractors():
    a = g.probe_inputs([10, 11], [23, 24, 25], np.arange(240), np.random.default_rng(8))
    b = g.probe_inputs([10, 11], [23, 24, 25], np.arange(240), np.random.default_rng(8))
    j, obs, full, pool = a
    assert a == b and j in (23, 24, 25)
    assert set(obs) < set(full) == {10, 11, 23, 24, 25} - {j}
    assert len(set(pool)) == 200 and set(pool).isdisjoint(full)
    assert len(set(pool) - {j}) == 199
    assert not (set(pool) - {j}) & ({10, 11, 23, 24, 25})
    with pytest.raises(ValueError, match="support"):
        g.probe_inputs([10], [23], np.arange(100), np.random.default_rng(8))


def test_frozen_tifu_fit_excludes_validation_and_test_from_cross_user_matrix():
    orders = pd.DataFrame(dict(user_id=["a", "b", "a", "a", "b", "val_only"],
                               order_seq=[1, 1, 2, 3, 2, 1],
                               split=["train", "train", "val", "test", "val", "val"],
                               items=[[0], [1], [3], [4], [5], [6]]))
    stats = TrainingStatistics(2, 7, np.ones(7, dtype=int), np.ones(7)/7, np.zeros(7, bool),
                               sparse.csr_matrix((7, 7)))
    bank = g.fit_frozen_neighbor_bank(orders, stats)
    assert set(bank.user_to_row) == {"a", "b"}
    assert set(bank.user_matrix_raw.indices) == {0, 1}
    assert g.train_neighbor_orders(orders)["split"].tolist() == ["train", "train"]


def test_selection_history_reads_only_training(tmp_path):
    runner = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/15_step8_l5_gaps_and_probe.py"))
    orders = pd.DataFrame(dict(user_id=["u", "u", "u", "v"], split=["train", "val", "test", "train"],
                               items=[[1, 2], [3], [4], [5]]))
    orders.to_parquet(tmp_path / "orders.parquet")
    focal = _focal().iloc[:1]
    assert runner["allowed_histories"](tmp_path, focal, selection=True) == {"u": {1: 1, 2: 1}}
    assert runner["allowed_histories"](tmp_path, focal, selection=False) == {"u": {1: 1, 2: 1, 3: 1}}
    cli = runner["parse_args"](["--mode", "l5_selection", "--dataset", "instacart", "--max-orders", "12"])
    out = runner["destinations"](cli, None)[0]
    assert out.parent.name == "smoke" and "_smoke12" in out.name


def test_user_clusters_average_repeated_masks_and_share_draws():
    point, draws, n = g.user_bootstrap([[0, 0], [0, 0], [1, 1]], ["a", "a", "b"])
    assert n == 2 and point.tolist() == [.5, .5]
    assert np.array_equal(draws[:, 0], draws[:, 1])
    ci = g.paired_rows(np.zeros(3), ["a", "a", "b"], ["tie"])["tie"]
    assert [ci[k] for k in ("estimate", "ci_low", "ci_high", "p_value")] == [0, 0, 0, 1]


def test_exact_equal_hits_even_in_six_plus_and_common_complete_denominator():
    focal = _focal().iloc[:2].assign(n_target=[4, 7])
    methods = ("BCT", "Coverage-Greedy", "Pairwise-Greedy", "AR-Gen")
    scored = {("all", method, 10): pd.DataFrame(dict(hits=[4, 6 if method != "AR-Gen" else 7],
              covered_categories=[2, 2 if method == "BCT" else 4],
              catcov=[1, .5 if method == "BCT" else 1])) for method in methods}
    cond, equal, dist, pmf = g.conditional_tables(scored, focal)
    pair = "AR-Gen - BCT"
    tied6 = equal.loc[equal.h.eq(6) & equal["pair"].eq(pair)].iloc[0]
    assert tied6["n_orders"] == 0 and tied6["tie_share"] == 0 and tied6["n_either_hits_bin"] == 1
    summary = dist.loc[dist.stratum.eq("all_orders") & dist["pair"].eq(pair)].iloc[0]
    assert summary["mean"] == 1 and summary["catcov_mean"] == .25
    assert cond.loc[cond.method.eq("AR-Gen") & cond.h.eq(6), "covered_categories"].item() == 4
    whole = pmf.loc[pmf.stratum.eq("all_orders") & pmf["pair"].eq(pair)]
    assert whole["delta_covered_categories"].tolist() == [0, 1, 2]
    assert whole["count"].tolist() == [1, 0, 1]
    assert whole["share"].tolist() == [.5, 0, .5]
    budget = {("all", "BCT", 10): pd.DataFrame(dict(recall=[1., .5], catcov=[1., .5],
                                                  covered_categories=[2, 2], complete=[1, 0]))}
    row = g.slot_budget_table(budget, focal).iloc[0]
    assert row["complete_common_le5"] == 1 and row["complete_native_le_k"] == .5


def test_cpu_builder_small_stored_slate_fixture(tmp_path, monkeypatch):
    from slate_basket.data.statistics import build_training_statistics, save_training_statistics
    from slate_basket.retrieval.ceilings import compute_pool_ceilings

    script = Path(__file__).resolve().parents[1] / "scripts/07_build_figures_tables.py"
    builder = runpy.run_path(str(script))["build_dataset"]
    monkeypatch.setitem(builder.__globals__, "ROOT", tmp_path)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    dataset = "complete_journey"
    proc = g.proc_path(tmp_path, dataset)
    proc.mkdir(parents=True)
    n = 24
    users = [f"u{i:02}" for i in range(n)]
    cats = {i: i//2 for i in range(40)}
    pd.DataFrame({"item_idx": list(cats), "category_id": list(cats.values())}).to_parquet(proc / "items.parquet")
    pd.DataFrame(dict(user_id=users, val_role=np.resize(["selection", "tuning", "calibration"], n))).to_parquet(
        proc / "users.parquet")
    orders, masks = [], []
    rng = np.random.default_rng(311)
    for i, user in enumerate(users):
        for seq, split in enumerate(("train", "val", "test")):
            order = f"{user}-{seq}"
            items = rng.choice(40, size=4 + (i % 7), replace=False).tolist()
            orders.append(dict(split=split, order_id=order, user_id=user, items=items,
                               n_items=len(items), order_seq=seq))
            if split != "train":
                o, t = items[::2], items[1::2]
                masks.append(dict(split=split, order_id=order, user_id=user, mask_id=g.MAIN,
                                  observed_items=o, target_items=t, n_observed=len(o), n_target=len(t)))
    orders, masks = pd.DataFrame(orders), pd.DataFrame(masks)
    orders.to_parquet(proc / "orders.parquet")
    masks.to_parquet(proc / "masks.parquet")
    save_training_statistics(build_training_statistics(orders, len(cats)), proc)
    pools = masks[g.KEYS].assign(pool_id=g.POOL, candidate_pool=[
        sorted(set(cats) - set(o)) for o in masks["observed_items"]])
    g.write_artifact(g.pool_path(tmp_path, dataset), pools)
    paired = masks.merge(pools, on=g.KEYS, validate="one_to_one")
    bounds = [compute_pool_ceilings(r.target_items, r.candidate_pool, cats, k=10)
              for r in paired.loc[paired.split.eq("test")].itertuples()]
    ceiling = {"n_orders": n, **{f"{key}_k10" if key.startswith("attainable") else key:
                               np.mean([p[key] for p in bounds]) for key in bounds[0]}}
    g.write_artifact(g.pool_path(tmp_path, dataset).parent / f"ceilings_{g.POOL}.json", {g.MAIN: ceiling})

    def slates(methods, split, k):
        groups = []
        source = paired if split is None else paired.loc[paired.split.eq(split)]
        for method in methods:
            groups.append(source[g.KEYS].assign(method=method, seed=g.SEED, dataset=dataset, pool_id=g.POOL,
                          k=k, slate=[rng.choice(x, size=k, replace=False).tolist() for x in source.candidate_pool]))
        return pd.concat(groups, ignore_index=True)

    base = g.base_path(tmp_path, dataset)
    g.write_artifact(base, slates((*g.L04, "AR-Static"), None, 20))
    g.write_artifact(base.parent / "slates_l5_qwen1p5b_full_main_N200_seed13.parquet", slates(g.L5[:3], "test", 10))
    g.write_artifact(base.parent / "slates_l5_covrl_qwen1p5b_full_main_N200_seed13.parquet", slates(g.L5[3:], "test", 10))
    # The exact discovery filename must not make test predictions eligible to select a model.
    g.write_artifact(base.parent / "step8/slates_l5_selection_complete_journey.parquet", slates(g.L5, "test", 10))
    paths = builder(dataset)
    assert all(path.stat().st_size > 0 for path in paths)
    tables = tmp_path / "outputs/tables" / dataset
    summary = json.loads((tables / f"table5a_18_summary_{dataset}.json").read_text())
    assert summary["l5_selection_available"] is False
    assert "test fallback" in summary["l5_selection_status"]
    table7 = pd.read_csv(tables / f"table7_selection_{dataset}.csv")
    assert table7["n_methods"].unique().tolist() == [10, 14]
    assert summary["appendix_c1_passed"]
    assert (tables / f"appendix_c3_full_pmf_{dataset}.csv").is_file()


def test_table11_recomputes_paired_direction_and_ignores_pilot(tmp_path):
    root = tmp_path
    dataset, setting = "online_retail_ii", "online_retail_ii_recall"
    focal = pd.DataFrame(dict(split=["test"]*2, mask_id=[g.MAIN]*2, user_id=["a", "b"],
                              order_id=["a01", "b01"], observed_items=[[3], [3]],
                              target_items=[[0, 1], [0, 1]], n_target=[2, 2]))
    proc = g.proc_path(root, dataset)
    g.write_artifact(proc / "masks.parquet", focal)
    g.write_artifact(proc / "items.parquet", pd.DataFrame(dict(item_idx=list(range(14)),
                                                              category_id=list(range(14)))))
    slate_path = root / "sec9-stored.parquet"
    slates = _slates(focal[g.KEYS], ("AR-Gen", "Coverage-Greedy")).assign(dataset=dataset, seed=g.SEED,
                    pool_id=g.POOL, k=10, slate=[list(range(10))]*2 + [list(range(4, 14))]*2)
    g.write_artifact(slate_path, slates)
    folder = root / "outputs/tables"
    g.write_artifact(folder / "table11_robustness_summary.json", {"settings": {setting: dict(
        dataset=dataset, seed=g.SEED, appendix_c1_passed=True, n_users=2, n_masked_orders=2, masks=[g.MAIN],
        pool_tag=g.POOL, category_column="category_id", sources={"evaluated_slates": str(slate_path)})}})
    baseline = pd.DataFrame([dict(dataset=dataset, setting=setting, name=method, metric=metric, estimate=.5)
                             for method in ("AR-Gen", "Coverage-Greedy")
                             for metric in ("CatCov@10", "Recall@10")])
    g.write_artifact(folder / "table11_robustness.csv", baseline)
    g.write_artifact(folder / "instacart" / f"table11_l5_gaps_{g.GAP_SETTINGS[0]}_pilot2k.csv",
                     pd.DataFrame([{"name": "LLM-SID-Gen"}]))
    result = g.table11_guide(root)
    assert len(result) == 5
    contrast = result.loc[result["name"].eq("AR-Gen - Coverage-Greedy")].iloc[0]
    assert contrast["estimate"] == contrast["ci_low"] == contrast["ci_high"] == 1
    assert contrast["p_holm"] == pytest.approx(1/2001)
    assert pd.isna(contrast["or2_primary_recall"]) and contrast["or2_pseudo_category_catcov"] == 1
