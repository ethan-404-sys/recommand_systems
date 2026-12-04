import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from slate_basket.analysis import guidebook_h1h2 as g
from slate_basket.analysis import stage_a_diagnostics as a
from slate_basket.evaluation.metrics import catcov_at_k, hr_and_ndcg_single_item, ndcg_at_k, recall_at_k

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/22_stage_a_recompute_ndcg_funnel_taxonomy.py"


def test_binary_ndcg_all_hidden_targets_duplicates_and_rank_swaps():
    d2, d3, d4 = (1 / math.log2(i) for i in (3, 4, 5))
    assert ndcg_at_k([1, 1, 9, 2], {1, 2, 777}, 4) == pytest.approx((1 + d4) / (1 + d2 + d3))
    assert ndcg_at_k([1], {1, 2, 777}, 2) == 1 / (1 + d2)
    assert ndcg_at_k([1, 2], {1, 2, 777}, 2) == 1
    assert ndcg_at_k([1, 2], {1, 2}, 0) == 0
    assert ndcg_at_k([], {1}, 10) == 0
    assert ndcg_at_k([1, 2], set(), 10) == 0
    targets, cats = {1, 2, 4}, {1: 10, 2: 10, 4: 20}
    left, right = [1, 2, 9, 4], [9, 2, 1, 4]
    assert ndcg_at_k(left, targets, 3) > ndcg_at_k(right, targets, 3)
    assert recall_at_k(left, targets, 3) == recall_at_k(right, targets, 3)
    assert catcov_at_k(left, targets, cats, 3) == catcov_at_k(right, targets, cats, 3)


@pytest.mark.parametrize("k", [0, 1, 2, 3, 4, 10])
def test_single_target_ndcg_is_exactly_legacy(k):
    for slate in ([9, 1, 2, 1], [1, 1, 9], [8, 9], [], np.array([8, 9, 1, 1])):
        assert ndcg_at_k(slate, {1}, k) == hr_and_ndcg_single_item(slate, 1, k)[1]


def test_funnel_exclusive_and_paired_rescue_denominators():
    cats = {i: i for i in range(31)}
    cats.update({2: 1, 3: 1})
    targets, pool = {1, 2, 3, 4, 5, 6, 20}, list(range(1, 16))
    slate = [2, 1, 7, 8, 9, 10, 11, 12, 13, 14]
    exact = [2, 4, 7, 8, 9, 10, 11, 12, 13, 14]
    counts, stage, duplicates, hits = a.classify_order(targets, pool, slate, cats, exact_top=exact, endpoint=True)
    assert counts == {
        "not_in_pool": 1, "in_pool_low_exact_score": 3, "endpoint_hit_delta_vs_exact4tok": 1, "hit_in_slate": 2,
    }
    assert (sum(counts.values()), stage, duplicates, hits) == (7, "not_in_pool", 1, 2)
    plain, *_ = a.classify_order(targets, pool, slate, cats, copied=True)
    assert plain["hit_in_slate"] == 2
    assert plain["missed_but_category_already_covered"] == 1  # only the missed sibling
    assert plain["position_copying"] == 3

    focal = pd.DataFrame([dict(split="test", user_id=1, order_id=2, mask_id=g.MAIN, observed_items=[0],
                               target_items=sorted(targets), n_target=len(targets), candidate_pool=pool)])
    c = a.SlateCohort(focal, cats)
    baseline = c.score_slots(np.array([slate]), "greedy")
    rescued = c.score_slots(np.array([exact]), "exact")
    reference = a.ExactReference(np.array([exact]), a.D, "different_prefix_and_repetition_policies")
    rows = pd.DataFrame(a.funnel_rows(c, baseline, "greedy", family="test", name="test",
                                     exact=reference))
    exclusive = rows[rows["accounting"] == "exclusive"]
    assert exclusive.groupby("unit")["count"].sum().to_dict() == {"order": 1, "target": 7}
    assert exclusive.groupby("unit")["denominator"].unique().map(list).to_dict() == {"order": [1], "target": [7]}
    by_target = exclusive.loc[exclusive["unit"] == "target"].set_index("stage")
    assert by_target["n_hits"].unique().tolist() == [2]
    assert by_target["n_misses"].unique().tolist() == [5]
    assert by_target.at["hit_in_slate", "count"] == hits
    assert by_target.drop(index="hit_in_slate")["count"].sum() == len(targets) - hits
    duplicate = rows.loc[rows["stage"] == "duplicate_hit_category_slots"].iloc[0]
    assert (duplicate["count"], duplicate["denominator"]) == (1, 2)
    pair = a.Contrast("test", "test", "exact", "greedy", np.array([0]), rescued, baseline)
    rates = pd.DataFrame(a.stage_rescue_rows(pair, c, exact=reference))
    endpoint = rates.loc[rates["unit"] == "baseline_in_pool_missed_target"].squeeze()
    assert endpoint["stage"] == "plug_in_rescue_from_baseline_stage"
    assert endpoint["baseline_stage"] == "endpoint_hit_delta_vs_exact4tok"
    assert endpoint[["count", "denominator", "rate", "applicable"]].tolist() == [1, 4, 0.25, True]
    stages = rates.loc[rates["unit"] == "baseline_missed_target"].set_index("baseline_stage")
    assert stages["denominator"].sum() == 4
    assert stages.loc["in_pool_low_exact_score", ["count", "denominator"]].tolist() == [0, 3]
    assert stages.loc["not_in_pool", ["count", "denominator"]].tolist() == [0, 1]
    orders = rates.loc[rates["unit"] == "paired_order"].set_index("baseline_stage")
    assert orders["denominator"].sum() == 1
    assert orders.loc["not_in_pool", ["count", "denominator", "rate"]].tolist() == [1, 1, 1.0]


@pytest.mark.parametrize("pooled_miss,denominator,rate", [(True, 1, 0.0), (False, 0, None)])
def test_endpoint_target_rescue_without_exact_hits(pooled_miss, denominator, rate):
    targets = [1, 11, 20] if pooled_miss else [1, 20]
    focal = pd.DataFrame([dict(split="test", user_id=1, order_id=2, mask_id=g.MAIN, observed_items=[0],
                               target_items=targets, n_target=len(targets), candidate_pool=list(range(1, 16)))])
    cohort = a.SlateCohort(focal, {i: i for i in range(21)})
    baseline = cohort.score_slots(np.arange(1, 11)[None, :], "greedy")
    pair = a.Contrast("test", "test", "exact", "greedy", np.array([0]), baseline, baseline)
    reference = a.ExactReference(baseline.slots, a.D, "different_prefix_and_repetition_policies")
    endpoint, = (row for row in a.stage_rescue_rows(pair, cohort, exact=reference)
                 if row["unit"] == "baseline_in_pool_missed_target")
    assert (endpoint["count"], endpoint["denominator"], endpoint["rate"], endpoint["applicable"]) == (
        0, denominator, rate, denominator > 0,
    )


def test_taxonomy_train_only_and_features_labelled():
    cats, coarse = {0: 0, 1: 1, 2: 0, 3: 2, 4: 2}, {x: 0 for x in range(5)}
    orders = pd.DataFrame([
        ("train", 1, 1, [0, 1]), ("train", 1, 3, [0, 1, 2]), ("train", 1, 5, [0, 1]),
        ("train", 2, 1, [0, 1]), ("train", 2, 2, [0, 1]),
        ("train", 3, 1, [3]), ("train", 3, 2, [3]), ("train", 4, 1, [4]),
    ], columns=["split", "user_id", "order_seq", "items"])
    focal = pd.DataFrame(dict(user_id=[1, 4], order_seq=[7, 4], observed_items=[[0, 1], [4]],
                              target_items=[[2], [3]]))
    base, info = a.taxonomy_features(orders, focal, cats, coarse)
    protected = pd.DataFrame([
        ("val", 1, 6, [0, 3, 4]), ("test", 1, 7, [1, 2, 3, 4]), ("val", 99, 1, [999]),
    ], columns=orders.columns)
    mixed, mixed_info = a.taxonomy_features(pd.concat([orders, protected]), focal, cats, coarse)
    pd.testing.assert_frame_equal(base, mixed)
    assert info == mixed_info and info["n_train_orders"] == 8 and info["n_supported_pairs"] == 1
    assert set(base) == set(a.FEATURES)
    row = base.iloc[0]
    assert row["rel_obs_size"] == pytest.approx(2 / (7 / 3))
    assert row["trip_mission"] == "stock_up"
    assert row["obs_cat_span"] == 2
    assert row["obs_fine_to_coarse_ratio"] == 2
    assert row["user_repeat_rate_train"] == pytest.approx(2 / 3)
    assert row["obs_novel_share_ex_ante"] == 0
    assert row["replenishment_sync_ex_ante"] == 1
    assert row["obs_item_replenishment_sync_ex_ante"] == 1
    assert row["obs_to_target_lift_density_ex_post"] == 0.5
    assert row["norm_target_cat_entropy_ex_post"] == 0
    assert row["obs_coherence_ex_ante"] == pytest.approx(math.log(0.5 / ((7 / 12) ** 2)) / math.log(2))
    assert base["insufficient_history"].tolist() == [False, True]
    assert pd.isna(base["replenishment_sync_ex_ante"].iloc[1])
    assert base["rel_obs_size"].iloc[1] == pytest.approx(1 / (14 / 8))
    altered = focal.assign(target_items=[[2, 3], [3]])
    different, _ = a.taxonomy_features(orders, altered, cats, coarse)
    ex_ante = [name for name, (_, timing) in a.FEATURES.items() if timing == a.EX_ANTE]
    pd.testing.assert_frame_equal(base[ex_ante], different[ex_ante])
    assert different["obs_to_target_lift_density_ex_post"].iloc[0] == 0.25
    assert different["norm_target_cat_entropy_ex_post"].iloc[0] == 1
    with pytest.raises(ValueError, match="strictly before"):
        a.taxonomy_features(orders, focal.assign(order_seq=[5, 4]), cats, coarse)


def test_taxonomy_holm_families_across_regimes_only():
    n = 40
    positions = np.arange(n)
    focal = pd.DataFrame({"user_id": positions})
    features = pd.DataFrame({feature: np.ones(n) for feature in a.FEATURES}).assign(
        trip_mission=np.where(positions < n // 2, "fill_in", "stock_up"),
        rel_obs_size=positions + 1,
        insufficient_history=positions < 4,
        replenishment_sync_ex_ante=np.where(positions < 4, np.nan, positions / n),
    )
    baseline = a.ScoredSlate(np.empty((n, 0)), np.tile([0.2, 0.2, 0.2, 1.0], (n, 1)))
    candidate_values = baseline.metrics.copy()
    candidate_values[:, a.CATCOV] = 0.6 + 0.02 * (positions % 10)
    candidate = a.ScoredSlate(baseline.slots, candidate_values)
    pilot = positions[:30]  # Q4 is predefined but empty in this probe.
    rows, _ = a.taxonomy_rows(features, focal, [
        a.Contrast("formal", "test", a.CG, a.BCT, positions, candidate, baseline),
        a.Contrast("probe", "pilot", a.CG, a.BCT, pilot, candidate.take(pilot), baseline.take(pilot)),
    ])
    keys = ["source", "cohort", "dimension", "feature", "method", "reference", "metric"]
    assert rows.groupby(keys)["family"].nunique().eq(1).all()
    assert rows["family"].nunique() == len(rows.groupby(keys))
    assert rows["family_size"].eq(rows.groupby("family")["regime"].transform("nunique")).all()
    assert {2, 4, 5} <= set(rows["family_size"])

    family = "formal|test|trip_mission|rel_obs_size|Coverage-Greedy-vs-BCT|CatCov@10"
    strong = rows.loc[rows["family"] == family]
    assert set(strong["regime"]) == {"Q1", "Q2", "Q3", "Q4"}
    assert strong["n_resamples"].eq(2000).all()
    assert strong["p_value"].to_numpy() == pytest.approx(np.full(4, 1 / 2001))
    assert strong["p_holm"].to_numpy() == pytest.approx(np.full(4, 4 / 2001))
    assert strong["p_holm"].lt(0.05).all()
    assert rows.loc[rows["family"] == family.replace("CatCov@10", "Recall@10"), "p_holm"].eq(1).all()

    probe = rows.loc[rows["family"] == family.replace("formal|test", "probe|pilot")].set_index("regime")
    assert probe["family_size"].eq(4).all()
    assert probe.at["Q4", "n_orders"] == 0 and pd.isna(probe.at["Q4", "p_holm"])
    assert probe.loc[["Q1", "Q2", "Q3"], "p_holm"].to_numpy() == pytest.approx(np.full(3, 4 / 2001))


def build_fixture(root, dataset, *, probes):
    proc, src = g.proc_path(root, dataset), root / "outputs/slates" / dataset
    users = pd.DataFrame(dict(user_id=range(8), val_role=["selection"] * 2 + ["tuning"] * 6))
    pool = list(range(1, 21))

    def save(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(path, index=False)

    def slate(*preferred):
        return list(dict.fromkeys([*preferred, *range(12, 21), *pool]))[:10]

    def slots(method, u):
        if method == a.PREFIX or (method == "LLM-Rerank" and u % 3 == 0):
            return pool[:10]
        if method in (a.BCT, a.B, a.SID):
            return slate(2, 1)
        if method in (a.CG, a.TIFU_CG, a.C):
            return slate(1, 11) if u % 2 == 0 else slate(3)
        if method in (a.TOP, a.D, a.TIFU):
            return slate(11, 2)
        return slate(*([1] if (u + len(method)) % 3 else [11]))

    tests, vals, orders = [], [], []
    for u in users["user_id"]:
        common = dict(user_id=u, mask_id=g.MAIN, observed_items=[0, 30],
                      target_items=[1, 2, 11, 22], n_target=4)
        tests.append(dict(common, split="test", order_id=100 + u))
        vals.append(dict(common, split="val", order_id=200 + u))
        for seq, split, basket, order in [
            (1, "train", [0, 1, 30], 300 + u), (3, "train", [0, 11, 30], 400 + u),
            (4, "val", [0, 30, 1, 2, 11, 22], 200 + u), (5, "test", [0, 30, 1, 2, 11, 22], 100 + u),
        ]:
            orders.append(dict(user_id=u, order_id=order, order_seq=seq, split=split, items=basket))
    save(proc / "orders.parquet", orders)
    save(proc / "masks.parquet", [*tests, *vals])
    save(proc / "users.parquet", users)
    items = np.arange(40)
    save(proc / "items.parquet", dict(item_idx=items, category_id=items // 3, coarse_category_id=items // 12))
    save(g.pool_path(root, dataset), [dict({k: r[k] for k in g.KEYS}, pool_id=g.POOL, candidate_pool=pool)
                                     for r in [*tests, *vals]])

    def stored(methods, cohort=tests):
        # Reverse stored key order to exercise joins, not positional pairing.
        return [dict({k: row[k] for k in g.KEYS}, method=m, k=10, dataset=dataset,
                     pool_id=g.POOL, seed=g.SEED, slate=slots(m, row["user_id"]))
                for m in methods for row in reversed(cohort)]

    save(g.base_path(root, dataset), stored((*g.L04, "AR-Static")))
    if dataset == "instacart":
        save(src / "slates_phase4_l5_qwen1p5b_full108k.parquet", stored(g.L5))
    else:
        save(src / "slates_l5_qwen1p5b_full_main_N200_seed13.parquet", stored(g.L5[:-1]))
        save(src / "slates_l5_covrl_qwen1p5b_full_main_N200_seed13.parquet", stored(g.L5[-1:]))
    save(src / "sec6" / f"slates_pool_prefix_{dataset}.parquet", stored([a.PREFIX]))
    scores = []
    for row in [*tests, *vals]:
        exact = slots(a.TOP, row["user_id"])
        priority = {i: -float(j + 1) for j, i in enumerate(exact)}
        scores.append(dict({k: row[k] for k in g.KEYS}, dataset=dataset, seed=g.SEED, pool_id=g.POOL,
                           val_role="test" if row["split"] == "test" else "calibration",
                           decoder="exact4tok_noprefix", repetition_penalty=1.0, candidate_pool=pool,
                           logprobs=[priority.get(i, -99.0) for i in pool]))
    cohorts = {"pilot2k": tests[:4], "out_of_pilot2k": tests[4:]} if dataset == "instacart" else {"full": tests}
    for name, cohort in cohorts.items():
        user_ids = {r["user_id"] for r in cohort}
        save(src / f"probes/exact4tok_scores_{name}.parquet", [r for r in scores if r["user_id"] in user_ids])
    if probes:
        tifu = [dict(x, val_role=None) for x in stored(a.TIFU_ARMS)]
        tifu += [dict(x, val_role="selection") for x in stored(a.TIFU_ARMS, vals[:2])]
        save(src / "probes" / f"slates_tifu_cg_{dataset}.parquet", tifu)
        step7_path = ("slates_step7_decoder_decomp_step7-ic-2k.parquet" if dataset == "instacart"
                      else "probes/slates_cj_decoder_decomp.parquet")
        save(src / step7_path, stored(a.STEP7_METHODS, next(iter(cohorts.values()))))
        for name, cohort in cohorts.items():
            save(src / "probes" / f"slates_l3xl5_{dataset}_{name}.parquet",
                 stored((*a.HYBRID_ARMS, a.BCT, a.CG, a.TIFU, a.PREFIX, a.TIFU_CG), cohort))


FIXTURE_COUNTS = dict.fromkeys(g.DATASETS, 8) | {"instacart_2k": 4}


def run_cli(root, datasets, *, job="synthetic-test", counts=None, check=True, allow_partial_overwrite=False):
    env = dict(os.environ, SLURM_JOB_ID=job, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    argv = [sys.executable, "-B", str(RUNNER), "--root", str(root), "--datasets", datasets]
    if counts is not None:
        argv.extend(["--fixture-cohort-counts", json.dumps(counts)])
    if allow_partial_overwrite:
        argv.append("--allow-partial-overwrite")
    return subprocess.run(argv, env=env, check=check, capture_output=True, text=True)


def test_stage_a_cli_end_to_end_stored_only_and_missing_probe_status(tmp_path):
    with_probes, missing_probes = "complete_journey", "online_retail_ii"
    build_fixture(tmp_path, with_probes, probes=True)
    build_fixture(tmp_path, missing_probes, probes=False)
    build_fixture(tmp_path, "instacart", probes=True)
    tables = tmp_path / "outputs/tables"
    tables.mkdir()
    old_receipt = tables / "step10b_receipt.json"
    old_receipt.write_text('{"frozen": true}')
    result = run_cli(tmp_path, f"{with_probes},{missing_probes},instacart", counts=FIXTURE_COUNTS)
    assert "complete_with_missing_inputs" in result.stdout
    assert old_receipt.read_text() == '{"frozen": true}'
    assert {p.name for p in tables.iterdir()} == {old_receipt.name, "stage_a"}
    stage = tables / "stage_a"
    assert (tmp_path / "outputs/logs/stage-a1-publish.lock").is_file()
    assert not any(stage.glob("*.lock"))
    receipt = json.loads((stage / "stage_a1_receipt.json").read_text())
    assert receipt["n_resamples"] == 2000
    assert receipt["receipt_version"] == 4
    assert receipt["legacy_endpoint_rescue_datasets"] == []
    assert "baseline_in_pool_missed_target" in receipt["definitions"]["rescue"]
    assert "source/cohort/dimension/feature/method/reference/metric" in receipt["definitions"]["strata"]
    assert receipt["datasets"][with_probes]["status"] == "ok"
    assert receipt["datasets"]["instacart"]["status"] == "ok"
    assert receipt["datasets"]["instacart"]["expected_test_orders"] == 8
    assert receipt["datasets"]["instacart"]["expected_probe_test_orders"] == 4
    for ds in g.DATASETS:
        assert json.loads((stage / f"stage_a1_receipt_{ds}.json").read_text()) == receipt["datasets"][ds]
    partial = receipt["datasets"][missing_probes]
    missing = {row["family"] for row in partial["probe_inputs"] if row["status"] == "missing_input"}
    assert missing == {"tifu_cg", "step7", "l3xl5"}
    assert any(row["status"] == "ok" and row["family"] == "exact4tok_cache" for row in partial["probe_inputs"])
    assert receipt["datasets"][with_probes]["taxonomy"]["insufficient_history_fraction"] == 0
    assert set(artifact for ds in receipt["datasets"].values() for artifact in ds["artifacts"]) == {
        path.name for path in stage.glob("*.csv")
    }

    def read(name, ds=with_probes):
        return pd.read_csv(stage / f"{name}_{ds}.csv")

    summary = read("ndcg_summary").set_index("method")
    assert summary["formal_member"].sum() == 18 and len(summary) == 20
    assert summary.loc[a.BCT, "Recall@10"] == 0.5
    assert summary.loc[a.BCT, "NDCG@10"] == pytest.approx(ndcg_at_k([2, 1], {1, 2, 11, 22}, 10))
    assert summary.loc[a.BCT, "CatCov@10"] == pytest.approx(1 / 3)
    ranks = read("ndcg_rank_corr")
    assert ranks["n_methods"].value_counts().to_dict() == {18: 3, 17: 3}
    assert ranks["valid_draws"].eq(2000).all() and ranks["estimate"].between(-1, 1).all()
    probes = read("ndcg_probes")
    assert set(probes["family"]) == {"l3xl5", "tifu_cg", "step7"}
    assert set(a.STEP7_ARMS) <= set(probes["method"])
    assert probes.loc[probes["cohort"] == "val_selection", "n_orders"].eq(2).all()
    assert read("ndcg_probes", missing_probes).empty
    ic_probes = read("ndcg_probes", "instacart")
    ic_hybrid = ic_probes.loc[ic_probes["family"] == "l3xl5"]
    assert set(ic_hybrid["cohort"]) == {"pilot2k", "out_of_pilot2k"} and ic_hybrid["n_orders"].eq(4).all()
    funnel = read("bad_case_funnel")
    copying = funnel.loc[funnel["stage"] == "pool_prefix_exact_order_matches"].iloc[0]
    assert (copying["count"], copying["denominator"]) == (3, 8)
    assert {"cg_rescue_rate", "plug_in_rescue_from_baseline_stage"} <= set(funnel["stage"])
    assert not {"hit_redundant_category", "high_exact_missed_by_greedy"} & set(funnel["stage"])
    step7 = funnel.loc[(funnel["family"] == "step7") & (funnel["unit"] == "target")]
    methods = step7.loc[step7["stage"] == "endpoint_hit_delta_vs_exact4tok"].set_index("method")
    assert set(methods.index[methods["applicable"]]) == {a.A, a.B}
    assert methods.loc[a.A, ["exact_source", "exact_context", "exact_reference_kind"]].tolist() == [
        a.D, "different_prefix_and_repetition_policies", "static_no_prefix_ranking",
    ]
    assert methods.loc[a.B, ["exact_source", "exact_context", "exact_reference_kind"]].tolist() == [
        a.C, "same_prefix_and_repetition_policies_slot_context_unverified", "prefix_conditioned_endpoint",
    ]
    assert step7.loc[(step7["method"] == a.B) & (step7["stage"] == "in_pool_low_exact_score"),
                     "applicable"].tolist() == [False]
    assert "exact4tok_cache" in set(read("bad_case_funnel", missing_probes)["family"])
    taxonomy = read("basket_taxonomy")
    assert set(taxonomy["feature"]) == set(a.FEATURES)
    assert set(taxonomy["source"]) == {"formal", "step7", "tifu_cg", "l3xl5"}
    assert (taxonomy["p_holm"] >= taxonomy["p_value"]).all()
    assert taxonomy["family_size"].eq(taxonomy.groupby("family")["regime"].transform("nunique")).all()
    cases = read("bad_case_rescue_cases")
    assert 2 <= len(cases) <= 3 and set(cases["outcome"]) == {"rescue_success", "rescue_failure"}
    assert not {"user_id", "order_id"} & set(cases.columns)

    older = {ds: dict(detail) for ds, detail in receipt["datasets"].items() if ds != with_probes}
    older["instacart"]["receipt_version"] = 3
    (stage / "stage_a1_receipt_instacart.json").write_text(json.dumps(older["instacart"]) + "\n")
    retained_bytes = {
        name: (stage / name).read_bytes()
        for ds, detail in older.items()
        for name in [f"stage_a1_receipt_{ds}.json", *detail["artifacts"]]
    }
    # Rebuild a stale index from per-dataset receipts, including legacy and missing-input status.
    index_path = stage / "stage_a1_receipt.json"
    index_path.write_text(json.dumps(dict(receipt, datasets={with_probes: receipt["datasets"][with_probes]})))
    before = {path.name: path.read_bytes() for path in stage.iterdir()}
    refused = run_cli(tmp_path, with_probes, counts=FIXTURE_COUNTS, check=False)
    assert refused.returncode != 0 and "--allow-partial-overwrite" in refused.stderr
    assert {path.name: path.read_bytes() for path in stage.iterdir()} == before
    run_cli(tmp_path, with_probes, job="synthetic-subset-rerun", counts=FIXTURE_COUNTS, allow_partial_overwrite=True)
    merged = json.loads(index_path.read_text())
    assert merged["receipt_version"] == 4
    assert merged["updated_datasets"] == [with_probes]
    assert merged["status"] == "complete_with_missing_inputs"
    assert set(merged["datasets"]) == set(g.DATASETS)
    assert merged["legacy_endpoint_rescue_datasets"] == ["instacart"]
    assert "legacy_endpoint_rescue_datasets" in merged["definitions"]["rescue"]
    assert "receipt version 4 or later" in merged["definitions"]["rescue"]
    assert merged["datasets"][with_probes]["receipt_version"] == 4
    assert merged["datasets"][missing_probes]["receipt_version"] == 4
    assert merged["datasets"][with_probes]["slurm_job_id"] == "synthetic-subset-rerun"
    for ds, detail in older.items():
        assert merged["datasets"][ds] == detail
    for name, original in retained_bytes.items():
        assert (stage / name).read_bytes() == original


def test_frozen_counts_fail_closed_without_explicit_fixture_override(tmp_path):
    build_fixture(tmp_path, "complete_journey", probes=False)
    rejected = run_cli(tmp_path, "complete_journey", check=False)
    assert rejected.returncode != 0
    assert "complete_journey main test: expected 1,590 frozen test orders, found 8" in rejected.stderr
    assert not (tmp_path / "outputs/tables/stage_a/stage_a1_receipt.json").exists()
    rejected_at_repo = run_cli(ROOT, "complete_journey", counts=FIXTURE_COUNTS, check=False)
    assert rejected_at_repo.returncode != 0
    assert "cannot override counts at the real repository root" in rejected_at_repo.stderr


@pytest.mark.parametrize("corrupt,expected_scope", [
    ("slates_step7_decoder_decomp_step7-ic-2k.parquet", "Step 7/pilot2k"),
    ("probes/slates_l3xl5_instacart_out_of_pilot2k.parquet", "L3×L5/out_of_pilot2k"),
    ("probes/exact4tok_scores_out_of_pilot2k.parquet", "exact4tok_cache/out_of_pilot2k"),
])
def test_truncated_instacart_probe_is_rejected(tmp_path, corrupt, expected_scope):
    build_fixture(tmp_path, "instacart", probes=True)
    path = tmp_path / "outputs/slates/instacart" / corrupt
    rows = pd.read_parquet(path)
    reduced = rows.loc[rows["user_id"] != rows["user_id"].iat[0]]
    reduced.to_parquet(path, index=False)
    rejected = run_cli(tmp_path, "instacart", counts=FIXTURE_COUNTS, check=False)
    assert rejected.returncode != 0
    assert f"instacart {expected_scope}: expected 4 frozen test orders, found 3" in rejected.stderr
    assert not (tmp_path / "outputs/tables/stage_a/stage_a1_receipt_instacart.json").exists()
