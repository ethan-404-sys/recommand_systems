"""Offline Online Retail II contracts using only synthetic invoices and embeddings."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import random
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from slate_basket.analysis.study1_misalignment import METHOD_ORDER
from slate_basket.data.datasets import load_online_retail_ii
from slate_basket.data.statistics import build_user_item_history, load_training_statistics
from slate_basket.evaluation.slate_store import save_slates
from slate_basket.models.l5_llm import semantic_ids
from slate_basket.verify import PHASE3_L4_ADDITIONS, verify_processed_data, verify_study1_run

ROOT = Path(__file__).resolve().parents[1]
DATASET = "online_retail_ii"
FIELDS = ("Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country")
KEYS = ["split", "user_id", "order_id", "mask_id"]
N_USERS = 12
NONPRODUCT = (
    "POST", "D", "DOT", "M", "m", "BANK CHARGES", "ADJUST", "ADJUST2", "C2", "C3", "CRUK",
    "B", "S", "PADS", "AMAZONFEE", "TEST001", "SP1002", "gift_0001_10", "DCGS0003",
)


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _main(monkeypatch, script_name, tmp_path, *args):
    script = _script(script_name)
    monkeypatch.setattr(script, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", [script_name, *args])
    script.main()


def _write_rows(raw_dir, rows):
    raw_dir.mkdir(parents=True, exist_ok=True)
    with (raw_dir / "online_retail_II.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        writer.writerows(rows)


def _vectors(count):
    return np.random.default_rng(821).normal(size=(count, 6)).astype(np.float32)


@pytest.fixture
def raw_catalog(tmp_path):
    raw = tmp_path / "data" / "raw" / DATASET
    rows = []

    def line(invoice, code, desc="", qty=1, day=2, price=1, user="10001"):
        return (invoice, code, desc, qty, f"2010-01-{day:02d} 08:00:00", price, user, "United Kingdom")

    extras = [str(i) for i in range(10101, 10121)]
    codes = ["01234", "10001", "10002a", "10003", "10004", "10005", *extras]
    for uid in range(10001, 10001 + N_USERS):
        user, decimal_user = str(uid), f" {uid}.0 "
        # The chronological first invoice has the largest number and mixed timestamps.
        rows.extend([
            line("700030", "10002a", " Birch ", user=user),
            line(" 700030 ", " 01234 ", "Tea", day=1, user=decimal_user),
            line("700030", extras[0], user=user),
            line("700030", extras[1], user=user),
            line("700010", "10001", "Bowl", user=user),
            line("700010", "10002a", "Birch", user=decimal_user),
            line("700010", "10003", "Lamp", user=user),
            line("700020", "10004", "Zebra", qty=1, price=5, user=decimal_user),
            line("700020", "10002a", "A variant", user=user),
            line("700020", "10003", "Lamp", user=user),
            line("700020", "10005", "  ", user=user),
            line("700020", "10004", " Apple ", qty=3, price=2, user=user),
        ])
    # Valid catalog entries need not occur in eligible-user histories.
    rows.extend(line("9", code, f"Catalog item {code}", user="13000") for code in extras)
    for user, invoices in (("14000", (("a1", 4), ("a2", 4), ("a3", 2))), ("15000", (("a1", 4), ("a2", 4)))):
        for invoice, count in invoices:
            rows.extend(line(invoice, code, user=user) for code in codes[:count])
            rows.append(line(invoice, codes[0], qty=10, user=user))
    rows.extend([
        line(" c700020 ", "99991"),
        line("C700020", "99992"),
        line("700020", "99993", user="   "),
        line("700020", "99994", user=""),
        line("700020", "99995", qty=-1),
        line("700020", "99996", qty=0),
        line("700020", "99997", price=0),
        line("700020", "99998", price=-1),
        line("700020", "99999", price="inf"),
        *(line("700020", code) for code in NONPRODUCT),
    ])
    random.Random(73).shuffle(rows)
    _write_rows(raw, rows)
    return raw, rows, codes


def test_canonical_catalog_paid_invoices_and_eligibility(raw_catalog):
    raw, _, codes = raw_catalog
    ds = load_online_retail_ii(raw, item_embeddings=_vectors(len(codes)))
    assert ds.name == DATASET and ds.has_prices and not ds.has_add_to_cart_order
    assert ds.items["orig_product_id"].tolist() == codes
    assert ds.items["item_idx"].tolist() == list(range(len(codes)))
    assert ds.items["item_idx"].dtype == ds.orders["order_seq"].dtype == np.int32
    assert ds.items["mean_price"].dtype == np.float32
    catalog = ds.items.set_index("orig_product_id")
    assert catalog.loc[["10002a", "10004", "10005"], "product_name"].tolist() == ["Birch", "Apple", "10005"]
    assert catalog.at["10004", "mean_price"] == pytest.approx(3.5)
    assert set(ds.orders["user_id"]) == {str(uid) for uid in range(10001, 10001 + N_USERS)}
    customer = ds.orders.loc[ds.orders["user_id"].eq("10001")]
    assert customer["order_id"].tolist() == ["700030", "700010", "700020"]
    assert customer["order_seq"].tolist() == [1, 2, 3]
    assert len(ds.orders) == 3 * N_USERS  # repeated invoice IDs across users do not merge
    assert customer.iloc[-1]["items"] == [2, 3, 4, 5]
    assert customer.iloc[-1]["n_items"] == 4
    assert customer.iloc[-1]["sales_values"] == pytest.approx([1, 1, 11, 1])


def test_catalog_order_and_clusters_are_repeatable_and_scale_invariant(raw_catalog):
    raw, rows, codes = raw_catalog
    vectors = _vectors(len(codes))
    kw = dict(n_pseudo_categories=4, n_coarse_categories=2, cluster_seed=7)
    original = load_online_retail_ii(raw, item_embeddings=vectors, **kw)
    _write_rows(raw, reversed(rows))
    repeated = load_online_retail_ii(raw, item_embeddings=vectors * (2.0 ** np.arange(len(codes)))[:, None], **kw)
    pd.testing.assert_frame_equal(original.items, repeated.items)
    pd.testing.assert_frame_equal(original.orders, repeated.orders)
    for col, count in (("category_id", 4), ("coarse_category_id", 2)):
        assert repeated.items[col].dtype == np.int32
        assert set(repeated.items[col]) == set(range(count))


def test_product_code_filter_can_be_disabled_but_purchase_filters_remain(raw_catalog):
    raw, _, codes = raw_catalog
    ds = load_online_retail_ii(raw, drop_non_product_lines=False,
                               item_embeddings=_vectors(len(codes) + len(NONPRODUCT)))
    assert set(ds.items["orig_product_id"]) == set(codes) | set(NONPRODUCT)


@pytest.mark.parametrize("bad", ["count", "shape", "nan", "zero"])
def test_bad_embeddings_are_rejected(raw_catalog, bad):
    raw, _, codes = raw_catalog
    n = len(codes)
    vectors = {"count": np.ones((n + 1, 2)), "shape": np.ones(n),
               "nan": np.full((n, 2), np.nan), "zero": np.zeros((n, 2))}
    with pytest.raises(ValueError, match="one finite nonzero embedding per sorted StockCode"):
        load_online_retail_ii(raw, item_embeddings=vectors[bad])


def test_default_encoder_path_and_category_count_clamp(tmp_path, monkeypatch):
    _write_rows(tmp_path, [
        ("1", "10000", "Item", 1, "2010-02-01", 1, "1.0", "United Kingdom"),
    ])

    def encode(names, model_path):
        assert names.to_dict(orient="list") == {"product_name": ["Item"]}
        assert model_path == ROOT / "data/models/bge-base-en-v1.5"
        return np.array([[3, 4]], dtype=np.float32)

    monkeypatch.setattr(semantic_ids, "encode_item_texts", encode)
    ds = load_online_retail_ii(tmp_path)
    assert ds.items[["category_id", "coarse_category_id"]].to_numpy().tolist() == [[0, 0]]
    assert ds.orders.empty


@pytest.fixture
def prepared(raw_catalog, tmp_path, monkeypatch):
    _, _, codes = raw_catalog
    calls = []
    model_dir = tmp_path / "offline-model"

    def encode(names, model_path):
        calls.append(model_path)
        assert list(names) == ["product_name"]
        assert names["product_name"].head(6).tolist() == ["Tea", "Bowl", "Birch", "Lamp", "Apple", "10005"]
        return _vectors(len(codes))

    monkeypatch.setattr(semantic_ids, "encode_item_texts", encode)
    config = tmp_path / "configs"
    config.mkdir()
    shutil.copyfile(ROOT / "configs" / "protocol.yaml", config / "protocol.yaml")
    _main(monkeypatch, "01_prepare_data", tmp_path, "--datasets", DATASET, "--bge-model-dir", str(model_dir),
          "--pseudo-categories", "4", "--coarse-categories", "2")
    assert calls == [model_dir]
    return tmp_path / "data" / "processed" / DATASET


def test_preprocessing_and_frozen_pool_never_include_held_out_history(prepared, tmp_path, monkeypatch):
    items = pd.read_parquet(prepared / "items.parquet")
    orders = pd.read_parquet(prepared / "orders.parquet")
    masks = pd.read_parquet(prepared / "masks.parquet")
    assert items["orig_product_id"].head(3).tolist() == ["01234", "10001", "10002a"]
    assert (items["category_id"].nunique(), items["coarse_category_id"].nunique()) == (4, 2)
    assert orders.loc[orders["user_id"].eq("10001"), "split"].tolist() == ["train", "val", "test"]
    evidence = verify_processed_data(DATASET, project_root=tmp_path)
    assert evidence["ok"] and evidence["n_eligible_users"] == N_USERS
    assert evidence["val_role_counts"] == {"tuning": 5, "calibration": 4, "selection": 3}
    assert evidence["masks_checked"] == 8 * N_USERS  # no seq mask or leave-multi mask on 3-item val
    assert "half_basket_sequential" not in set(masks["mask_id"])
    stats = load_training_statistics(prepared)
    assert stats.n_train_orders == N_USERS
    assert stats.item_order_counts[:6].tolist() == [N_USERS, 0, N_USERS, 0, 0, 0]
    assert stats.cooc_matrix[0, 2] == N_USERS and stats.cooc_matrix.nnz == 12
    assert build_user_item_history(orders, include_val=False)["10001"] == {0: 1, 2: 1, 6: 1, 7: 1}
    assert build_user_item_history(orders, include_val=True)["10001"] == {0: 1, 1: 1, 2: 2, 3: 1, 6: 1, 7: 1}

    _main(monkeypatch, "02_build_candidate_pools", tmp_path, "--dataset", DATASET, "--pool-size", "20",
          "--workers", "1", "--no-bct")
    pools = pd.read_parquet(tmp_path / "data" / "pools" / DATASET / "pools_nobct_N20.parquet")
    pool_masks = pools.merge(masks, on=KEYS, validate="one_to_one")
    assert len(pool_masks) == len(pools) == 5 * N_USERS
    assert all(len(set(row.candidate_pool)) == 20 and set(row.observed_items).isdisjoint(row.candidate_pool)
               for row in pool_masks.itertuples(index=False))


def test_stored_slate_studies_verification_and_multiseed(prepared, tmp_path, monkeypatch):
    _main(monkeypatch, "02_build_candidate_pools", tmp_path, "--dataset", DATASET, "--pool-size", "20",
          "--workers", "1", "--no-bct")
    tag = "nobct_N20"
    pools = pd.read_parquet(tmp_path / "data" / "pools" / DATASET / f"pools_{tag}.parquet")
    masks = pd.read_parquet(prepared / "masks.parquet")
    matched = pools.merge(masks, on=KEYS, validate="one_to_one")
    slate_dir = tmp_path / "outputs" / "slates" / DATASET
    tables = tmp_path / "outputs" / "tables" / DATASET
    baseline, additions = [], []
    for row in matched.to_dict("records"):
        targets = set(row["target_items"])
        hits = [int(item) for item in row["candidate_pool"] if item in targets]
        misses = [int(item) for item in row["candidate_pool"] if item not in targets]
        for i, (level, method) in enumerate(pair for pair in METHOD_ORDER if pair[0] != "L5"):
            # Fixed synthetic policies for metrics wiring; not model estimates.
            slate = hits + misses if i % 2 == 0 or method == "Coverage-Greedy" else misses + hits
            if method == "Pop":
                slate = misses + hits
            dest = additions if method in PHASE3_L4_ADDITIONS else baseline
            dest.append({
                **{key: row[key] for key in KEYS}, "dataset": DATASET, "pool_id": tag, "seed": 13,
                "method": method, "level": level, "checkpoint": "fixture", "k": 20, "slate": slate,
                "latency_ms": 1.0, "forward_passes": 1,
            })
    save_slates(pd.DataFrame(baseline), slate_dir / f"slates_phase2_{tag}_seed13.parquet")
    save_slates(pd.DataFrame(baseline + additions), slate_dir / f"slates_phase3_l4_{tag}_seed13.parquet")
    (slate_dir / f"calibration_report_{tag}_seed13.json").write_text(
        '{"raw_brier": 0.10, "calibrated_brier": 0.08}', encoding="utf-8",
    )

    def sample_sets(histories, observed, pools, *, n_samples, seed, batch_size):
        assert len(histories) == len(observed) == len(pools) == N_USERS
        return [[list(pool[:2])] * n_samples for pool in pools]

    study = _script("06_run_studies")
    monkeypatch.setattr(study.ARGenRecommender, "load", staticmethod(
        lambda _: SimpleNamespace(sample_missing_sets_batch=sample_sets)))
    ar_path = tmp_path / "outputs" / "checkpoints" / DATASET / "ar_gen_seed13.pt"
    ar_path.parent.mkdir(parents=True)
    ar_path.touch()
    for stage, n in (("phase2", 12), ("phase3_l4", 15)):
        args = ("--dataset", DATASET, "--pool-tag", tag, "--slates-tag", stage)
        _main(monkeypatch, "05_run_diagnostics", tmp_path, *args)
        options = ("--run-study2", "--run-ar-diagnostics", "--panel-b-samples", "3") if stage == "phase2" else ()
        _main(monkeypatch, "06_run_studies", tmp_path, *args, "--n-bootstrap", "8", *options)
        report = verify_study1_run(DATASET, project_root=tmp_path, pool_tag=tag, slates_tag=stage)
        assert report["ok"] and report["diagnostics_methods_passed"] == n
        assert report["regimes"]["half_basket_main"]["n_test_orders"] == N_USERS
        assert report["optional_artifacts"]["Study 2"] == report["optional_artifacts"]["Study 3 Panel B (Table 9)"] == "PASS"
        if stage == "phase2":
            shutil.copytree(tables, tmp_path / "phase2-tables")

    panel_b = json.loads((tables / f"study3_panel_b_{DATASET}.json").read_text())
    assert panel_b["n_test_orders"] == panel_b["n_users"] == N_USERS
    study2 = json.loads((tables / f"study2_summary_{DATASET}.json").read_text())
    assert study2["slot_budgets"] == [1, 5, 10, 20]
    seed29 = shutil.copytree(tmp_path / "phase2-tables", tables / "seed29")
    aggregate = _script("07_aggregate_multiseed")
    monkeypatch.setattr(aggregate, "PROJECT_ROOT", tmp_path)
    with pytest.raises(ValueError, match="do not mix Phase 2 and Phase 3 L4"):
        aggregate.aggregate_dataset(DATASET, [13, 29])
    for path in tables.glob(f"*{DATASET}*"):
        if path.is_file():
            shutil.copyfile(path, seed29 / path.name)
    result = aggregate.aggregate_dataset(DATASET, [13, 29])
    assert len(result["study1_methods"]) == 15 and result["section8"] is None
    assert len(result["study3_panel_b"]) == 5


def test_l5_synthetic_taxonomy_and_full_default_cohort(prepared):
    stage = _script("09_run_l5_stage")
    items = pd.read_parquet(prepared / "items.parquet")
    names = stage.load_category_names(DATASET, items, Path("unused"))
    assert names == {i: f"Pseudo-category {i}" for i in range(4)}
    cohort = stage.select_test_cohort(pd.read_parquet(prepared / "masks.parquet"),
                                      pd.read_parquet(prepared / "users.parquet"), max_test_orders=0)
    assert len(cohort) == N_USERS
