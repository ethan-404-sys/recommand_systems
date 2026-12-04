"""Synthetic contracts for the pure-CPU Step 20 probe."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from slate_basket.analysis import guidebook_h1h2 as g
from slate_basket.data.statistics import build_training_statistics, save_training_statistics
from slate_basket.models.l0_frequency.tifu_knn import TIFUKNNRecommender


spec = importlib.util.spec_from_file_location(
    "step20", Path(__file__).resolve().parents[1] / "scripts" / "20_run_tifu_cg_probe.py"
)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def orders_from_rows(rows):
    orders = pd.DataFrame(rows, columns=["user_id", "split", "order_seq", "items"])
    return orders.assign(n_items=orders["items"].str.len(),
                         order_id=orders["user_id"] + "-" + orders["order_seq"].astype(str))


def test_score_pools_batch_reproduces_canonical_order_and_raw_blend():
    train = orders_from_rows([("u", "train", 1, [0, 1]), ("v", "train", 1, [0, 2])])
    stats = build_training_statistics(train, n_items=8)
    stats.item_order_counts[5] = 2  # Nontrivial popularity tie among raw zeroes.
    bank = TIFUKNNRecommender(stats, n_items=8, alpha=0.5, k_neighbors=1)
    bank.fit(train)
    ids = ["u", "cold", "v", "cold", "u"]
    obs = [[4], [], [], [0], []]
    pools = [[2, 1, 0, 3], [7, 3, 5, 4], [], [6, 2, 1, 4], [1, 4, 5, 0, 2, 6]]
    for batch_size in (1, 2, 128):
        scores, times = bank.score_pools_batch(ids, obs, pools, batch_size=batch_size)
        assert len(times) == len(ids) and np.isfinite(times).all() and min(times) >= 0
        np.testing.assert_array_equal(scores[0], [0.5, 0.5, 1.0, 0.0])
        np.testing.assert_array_equal(scores[1], [0.0, 0.0, 0.0, 0.0])
        assert [len(s) for s in scores] == list(map(len, pools))
        for k in (1, 2, 10):
            got = []
            for items, raw in zip(pools, scores, strict=True):
                pool = np.array(items, dtype=int)
                ranked = np.lexsort((pool, -stats.item_order_counts[pool], -raw))
                got.append(pool[ranked[:k]].tolist())
            reference, _ = bank.recommend_slates_batch(ids, obs, pools, k=k, batch_size=batch_size)
            assert got == reference
            assert got[1] == [5, 3, 4, 7][:k]
    with pytest.raises(ValueError, match="aligned"):
        bank.score_pools_batch(ids, obs[:-1], pools)


def test_training_histories_and_expected_m_ignore_heldout_orders():
    orders = orders_from_rows([
        ("u", "val", 3, [5, 6, 7, 8, 9, 10, 11, 12]),
        ("u", "train", 2, [0, 1, 2]),
        ("u", "train", 1, [0, 1, 2, 3]),
        ("v", "train", 1, [0, 1, 2, 3, 4, 5, 6]),
        ("u", "test", 4, [14, 15]),
    ])
    stats = build_training_statistics(orders, n_items=16)
    validation = probe.fit_scoring_bank(orders, stats, test=False)
    testing = probe.fit_scoring_bank(orders, stats, test=True)
    assert validation.user_matrix_raw[validation.user_to_row["u"], 12] == 0
    assert testing.user_matrix_raw[testing.user_to_row["u"], 12] > 0
    assert testing.user_matrix_raw[:, 14:16].nnz == 0
    m, n = probe.fit_train_m(orders)
    assert n == 3
    assert m.expected_m_by_obs_len == {2: 1.5, 4: 3.0}
    assert m.get_expected_m(100) == 2.0


def test_stable_exact_ties_are_distinct_from_frozen_pool_order():
    pool = np.array([4, 3, 2, 1, 0])
    raw = np.array([0.0, 1.0, 2.0, 2.0, 4.0])
    cats = np.array([0, 1, 2, 3, 4])
    pop = np.array([0, 1, 2, 0, 0])
    plateau = np.full(len(pool), 0.1)
    result = probe.matched_slates(pool, raw, plateau, plateau, cats, pop, k=3)
    assert result[probe.TIFU] == result[probe.UNCAL] == result[probe.ISO_TIFU] == [0, 2, 1]
    assert result[probe.ISO_POOL] == [4, 3, 2]
    perm = [4, 2, 1, 0, 3]
    shuffled = probe.matched_slates(pool[perm], raw[perm], plateau[perm], plateau[perm], cats[perm], pop, k=3)
    assert shuffled[probe.ISO_TIFU] == result[probe.ISO_TIFU]
    assert shuffled[probe.ISO_POOL] == pool[perm][:3].tolist()
    # Same probability but used category loses first; strict gains are never epsilon-perturbed.
    plateau[0] += 5e-14
    cats[0] = cats[4]
    result = probe.matched_slates(pool, raw, plateau, plateau, cats, pop, k=3)
    assert result[probe.ISO_TIFU] == [4, 2, 1]


def test_temperature_uses_only_calibration_and_fits_brier():
    # In these three orders the same salient first item hits exactly once.
    # The fitted candidate probability should be about 1/3, not close to 1.
    cal = pd.DataFrame({
        "user_id": ["a", "b", "c"], "split": "val", "val_role": "calibration", "mask_id": g.MAIN,
        "n_observed": 1, "observed_items": [[200]] * 3, "target_items": [[0], [201], [201]],
        "candidate_pool": [list(range(probe.N))] * 3,
    })

    class Bank:
        def score_pools_batch(self, ids, observed, pools, batch_size):
            return [np.r_[10.0, np.zeros(probe.N - 1)].astype(np.float32) for _ in ids], [0.] * len(ids)

    train = orders_from_rows([("u", "train", 1, [0, 1])])
    estimator, _ = probe.fit_train_m(train)
    log_tau, iso, info = probe.fit_probability_mapping(cal, Bank(), estimator)
    centered = np.tile(np.r_[0., np.full(probe.N - 1, -10.)], (3, 1))
    probs = probe.m_probabilities(centered, np.ones(3), log_tau)
    labels = probe.candidate_labels(cal)
    assert probs[0, 0] == pytest.approx(1 / 3, abs=0.005)
    assert info["calibration_uncalibrated_brier"] < np.square(
        probe.m_probabilities(centered, np.ones(3), 0.0) - labels).mean()
    assert iso.out_of_bounds == "clip" and iso.y_min == 1e-7 and iso.y_max == 1.0 - 1e-7
    with pytest.raises(ValueError, match="calibration"):
        probe.fit_probability_mapping(cal.assign(val_role=["calibration", "selection", "calibration"]),
                                      Bank(), estimator)
    with pytest.raises(ValueError, match="split"):
        probe.fit_probability_mapping(cal.assign(split="test"), Bank(), estimator)


def test_table7_uses_only_selection_scores_and_excludes_pool_tie():
    val_scored = {}
    for method in (*g.FORMAL, *probe.ARMS[1:]):
        val_scored["all", method, 10] = pd.DataFrame({"recall": [0.1], "catcov": [0.1]})
    val_scored["all", probe.TIFU, 10].loc[0] = [0.6, 0.5]
    val_scored["all", probe.UNCAL, 10].loc[0] = [0.8, 0.4]
    val_scored["all", probe.ISO_TIFU, 10].loc[0] = [0.4, 0.8]
    val_scored["all", probe.ISO_POOL, 10].loc[0] = [1.0, 1.0]
    table = probe.select_table7(val_scored, 1)
    assert len(table) == 12
    both = table.loc[table["expansion"].eq("both")]
    assert both["chosen_by_val_recall"].eq(probe.UNCAL).all()
    assert both["chosen_by_val_catcov"].eq(probe.ISO_TIFU).all()
    assert both["changed_vs_baseline_recall"].all() and both["changed_vs_baseline_catcov"].all()
    assert both["selection_disagrees"].all()


def synthetic_artifacts(root):
    ds = "complete_journey"
    proc = g.proc_path(root, ds)
    users = pd.DataFrame({"user_id": ["a", "b", "c", "d"],
                          "val_role": ["calibration", "selection", "selection", "tuning"]})
    orders = orders_from_rows([
        (uid, split, position, items)
        for uid in users["user_id"]
        for position, split, items in (
            (1, "train", [5, 7, 200, 15]), (2, "val", [200, 201, 195, 196]),
            (3, "test", [200, 201, 195, 198]),
        )
    ])
    n_items = probe.N + 4
    stats = build_training_statistics(orders, n_items=n_items)
    g.write_artifact(proc / "orders.parquet", orders)
    g.write_artifact(proc / "users.parquet", users)
    g.write_artifact(proc / "items.parquet",
                     pd.DataFrame(dict(item_idx=range(n_items), category_id=np.arange(n_items) % 19)))
    save_training_statistics(stats, proc)
    focal = orders.loc[orders["split"].isin(["val", "test"]), ["split", "user_id", "order_id"]].assign(
        mask_id=g.MAIN, n_observed=2, n_target=2,
        observed_items=[[200, 201]] * 8,
    )
    # Assign by split instead of relying on frame order.
    focal["target_items"] = [[195, 196 if split == "val" else 198] for split in focal["split"]]
    g.write_artifact(proc / "masks.parquet", focal)
    frozen_pool = list(range(probe.N - 1, -1, -1))
    pools = focal[g.KEYS].assign(pool_id=g.POOL, candidate_pool=[frozen_pool] * len(focal))
    g.write_artifact(g.pool_path(root, ds), pools)
    base = g.base_path(root, ds)
    val, test = (focal.loc[focal["split"].eq(split)].reset_index(drop=True) for split in ("val", "test"))
    base_parts = []
    for is_test, rows in ((False, val), (True, test)):
        bank = probe.fit_scoring_bank(orders, stats, test=is_test)
        ranks, _ = bank.recommend_slates_batch(rows["user_id"].tolist(), rows["observed_items"].tolist(),
                                               [frozen_pool] * len(rows), k=20)
        for method in g.L04:
            slate = ranks if method == probe.TIFU else [list(range(20))] * len(rows)
            base_parts.append(rows[g.KEYS].assign(dataset=ds, seed=g.SEED, pool_id=g.POOL,
                                                   method=method, k=20, slate=slate))
    g.write_artifact(base, pd.concat(base_parts, ignore_index=True))
    val = val.loc[val["user_id"].isin(["b", "c"])]
    iso_competitor = [195, 196, *range(8)]
    l5_rows = [val[g.KEYS].assign(dataset=ds, seed=g.SEED, pool_id=g.POOL, val_role="selection",
                                 method=m, k=10, slate=[iso_competitor] * len(val)) for m in g.L5]
    g.write_artifact(base.parent / "step8" / f"slates_l5_selection_{ds}.parquet", pd.concat(l5_rows))
    g.write_artifact(base.parent / "step8" / f"pools_l5_selection_{ds}.parquet",
                     pools.merge(val[g.KEYS], on=g.KEYS, validate="one_to_one"))
    g.write_artifact(base.parent / f"slates_l5_qwen1p5b_full_{g.POOL}_seed{g.SEED}.parquet",
                     test[g.KEYS].assign(dataset=ds, seed=g.SEED, pool_id=g.POOL,
                                         method=g.L5[0], k=10, slate=[iso_competitor] * len(test)))
    g.write_artifact(base.parent / f"slates_l5_covrl_qwen1p5b_full_{g.POOL}_seed{g.SEED}.parquet",
                     test[g.KEYS].assign(dataset=ds, seed=g.SEED, pool_id=g.POOL,
                                         method=g.L5[-1], k=10, slate=[iso_competitor] * len(test)))
    g.write_artifact(base.parent / "sec6" / f"slates_pool_prefix_{ds}.parquet",
                     test[g.KEYS].assign(dataset=ds, seed=g.SEED, pool_id=g.POOL,
                                         method=probe.PREFIX, k=10, slate=[frozen_pool[:10]] * len(test)))
    return ds


def test_synthetic_pipeline_publishes_and_validates_receipt(tmp_path, monkeypatch):
    ds = synthetic_artifacts(tmp_path)
    probe.run(tmp_path, ds, g.SEED)
    probe.verify(tmp_path, ds, g.SEED)
    files = probe.destinations(tmp_path, ds)
    slates = pd.read_parquet(files["slates"])
    assert slates.groupby(["split", "method"]).size().to_dict() == {
        (split, arm): n for split, n in [("val", 2), ("test", 4)] for arm in probe.ARMS
    }
    assert set(slates.loc[slates["split"].eq("val"), "user_id"]) == {"b", "c"}
    metrics = pd.read_csv(files["metrics"])
    contrasts = metrics.loc[metrics["kind"].eq("contrast")]
    assert len(contrasts) == len(probe.METRICS) * len(probe.CONTRASTS)
    assert contrasts["n_resamples"].eq(2000).all()
    assert contrasts["n_orders"].eq(4).all()  # All test targets include item 198, unseen pre-test.
    assert metrics.loc[metrics["kind"].eq("reliability"), "estimate"].between(0, 1).all()
    table7 = pd.read_csv(files["table7"])
    assert table7.loc[table7["candidate_set"].eq("All 18"), "chosen_by_val_catcov"].eq(g.L5[0]).all()
    monkeypatch.setattr(probe, "ROOT", tmp_path)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    probe.main(["--dataset", ds, "--seed", "13", "--verify-only"])
    # Updating or swapping a table cannot pass the existing success receipt.
    with files["table7"].open("a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="does not match its receipt"):
        probe.verify(tmp_path, ds, g.SEED)


def test_canonical_overlap_rejects_order_disagreement():
    focal = pd.DataFrame([["test", "u", "o", g.MAIN]], columns=g.KEYS)
    generated = focal.assign(method=probe.TIFU, slate=[list(range(10))])
    canonical = generated.assign(slate=[list(reversed(range(10)))])
    with pytest.raises(ValueError, match="did not reproduce"):
        probe.canonical_overlap(generated, canonical, focal)
