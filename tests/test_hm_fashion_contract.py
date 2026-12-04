"""Offline H&M onboarding contracts; no real data, models, or Slurm jobs."""

from __future__ import annotations

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy import sparse

from slate_basket.data import datasets
from slate_basket.data.splits import assign_temporal_splits
from slate_basket.data.statistics import TrainingStatistics, load_training_statistics
from slate_basket.models.l5_llm import semantic_ids
from slate_basket.retrieval.pool_builder import build_candidate_pool_for_order

ROOT = Path(__file__).resolve().parents[1]
DATASET = "hm_fashion"
N_USERS = 12
ARTICLE_IDS = list(range(100, 620))
MASKS = {"leave_one", "leave_multi_m3", "half_basket_main"}
KEYS = ["split", "user_id", "order_id", "mask_id"]


def _script(name, monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    return module


def _main(module, monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", [module.__name__, *args])
    module.main()


@pytest.fixture
def raw_data(tmp_path):
    raw = tmp_path / "data" / "raw" / DATASET
    raw.mkdir(parents=True)
    ids = [*ARTICLE_IDS, 999]  # 999 is in metadata but never in transactions.
    articles = pd.DataFrame({
        "article_id": [f"{i:010d}" for i in ids],
        "product_type_no": [30, 100, -1] * (len(ids) // 3) + [30] * (len(ids) % 3),
        "garment_group_no": [300 if i % 2 else 90 for i in ids],
        "prod_name": ["  Linen\n   shirt ", "  ", *[f"Item {i}" for i in ids[2:]]],
        "product_type_name": [("  Shirt  ", "Trouser", "Top")[i % 3] for i in range(len(ids))],
        "colour_group_name": [" Rust  red ", "", *["Blue"] * (len(ids) - 2)],
        "detail_desc": [" Airy weave. " + "fabric " * 80, None, *[""] * (len(ids) - 2)],
        "ignored": "not a text feature",
    })
    articles.loc[1, "product_type_name"] = ""
    articles.loc[articles.index[-1], ["product_type_no", "garment_group_no"]] = 9999
    articles.loc[articles.index[-1], "product_type_name"] = "Inactive type"
    rows = []

    def line(user, day, item, price=2, time=""):
        rows.append((user, f"2020-09-{day:02d}{time}", f"{item:010d}", price, "ignored"))

    for uid in range(N_USERS):
        user = f"customer-{uid:02d}"
        for item, price in [(100, 1), (101, 2), (102, 3), (100, 3)]:
            line(user, 1, item, price, "T19:00:00" if price == 3 else "")
        rows[-1] = (*rows[-1][:2], "100", *rows[-1][3:])  # same article as the padded line
        line(user, 3, 100, 5)
        line(user, 3, 104, 7)
        for item in ([100] if uid == 0 else [100, 103, 105, 106]):
            line(user, 4, item, 500)
        for item in (109, 110, 107, 108, 107):
            line(user, 7, item, 900)

    # A high price from an ineligible customer must not affect an eligible mean.
    for item in ARTICLE_IDS:
        line("a-ineligible-one-day", 7, item, 2000)
    for day in (1, 7):
        for item in (100, 101, 102, 103):
            line("b-ineligible-two-days", day, item)
    for day, items in [(1, [100, 101, 102, 103]), (3, [100]), (7, [100, 100, 100, 101, 102])]:
        for item in items:
            line("c-ineligible-final-distinct", day, item)
    tx = pd.DataFrame(rows, columns=["customer_id", "t_dat", "article_id", "price", "ignored"])
    tx = tx.sample(frac=1, random_state=10).reset_index(drop=True)
    articles = articles.sample(frac=1, random_state=20).reset_index(drop=True)
    return raw, tx, articles


def _parquets(raw, tx, articles):
    tx.to_parquet(raw / "transactions_train.parquet", index=False)
    articles.to_parquet(raw / "articles.parquet", index=False)


@pytest.mark.parametrize("date_type", ["string", "timestamp", "date"])
def test_complete_parquet_pair_preferred_and_equivalent_to_csv(raw_data, date_type, monkeypatch):
    raw, tx, articles = raw_data
    monkeypatch.setattr(datasets, "_HM_BATCH_SIZE", 43)  # user/day rows span input batches
    tx.to_csv(raw / "transactions_train.csv", index=False)
    articles.to_csv(raw / "articles.csv", index=False)
    csv = datasets.load_dataset(DATASET, raw, min_focal_items=4)
    parquet_tx = tx.iloc[::-1].copy()
    parquet_tx["article_id"] = parquet_tx["article_id"].astype(np.int64)
    if date_type != "string":
        parquet_tx["t_dat"] = pd.to_datetime(parquet_tx["t_dat"], format="ISO8601")
        if date_type == "date":
            parquet_tx["t_dat"] = parquet_tx["t_dat"].dt.date
    _parquets(raw, parquet_tx, articles.iloc[::-1])
    # Both CSV files still exist and are valid, but neither may supply data
    # when the complete Parquet pair is present.
    tx.assign(price=tx["price"] * 2).to_csv(raw / "transactions_train.csv", index=False)
    articles.assign(prod_name="CSV-only name").to_csv(raw / "articles.csv", index=False)
    parquet = datasets.load_hm_fashion(raw)
    pd.testing.assert_frame_equal(csv.items, parquet.items)
    pd.testing.assert_frame_equal(csv.orders, parquet.orders)


@pytest.mark.parametrize("parquet_stem", ["transactions_train", "articles"])
def test_fallback_requires_a_complete_csv_pair_and_never_mixes_formats(raw_data, parquet_stem):
    raw, tx, articles = raw_data
    tx.to_csv(raw / "transactions_train.csv", index=False)
    articles.to_csv(raw / "articles.csv", index=False)
    csv = datasets.load_hm_fashion(raw)
    pd.DataFrame({"not_selected": [1]}).to_parquet(raw / f"{parquet_stem}.parquet", index=False)
    fallback = datasets.load_hm_fashion(raw)
    pd.testing.assert_frame_equal(csv.items, fallback.items)
    pd.testing.assert_frame_equal(csv.orders, fallback.orders)

    (raw / f"{parquet_stem}.csv").unlink()  # Only opposite-format halves remain.
    with pytest.raises(FileNotFoundError, match="complete same-format pair.*cannot be mixed"):
        datasets.load_hm_fashion(raw)


def test_catalog_eligibility_ordered_dedup_and_holdout_price_isolation(raw_data):
    raw, tx, articles = raw_data
    _parquets(raw, tx, articles)
    dataset = datasets.load_hm_fashion(raw)
    assert DATASET in datasets.SUPPORTED_DATASETS
    assert dataset.name == DATASET and dataset.has_prices and not dataset.has_add_to_cart_order
    items, orders = dataset.items, dataset.orders
    assert items["orig_product_id"].tolist() == ARTICLE_IDS
    assert items["item_idx"].tolist() == list(range(len(ARTICLE_IDS)))
    assert (items[["item_idx", "category_id", "coarse_category_id"]].dtypes == np.int32).all()
    assert items["category_id"].head(3).tolist() == [1, 2, 0]
    assert items["coarse_category_id"].head(3).tolist() == [0, 1, 0]
    text = items.at[0, "product_name"]
    assert text.startswith("Linen shirt | Shirt | Rust red | Airy weave. fabric")
    assert len(text) <= 240 and text.endswith("fabric")
    assert items.at[1, "product_name"] == "H&M article 0000000101"
    assert items["product_name"].str.strip().ne("").all()

    assert orders["order_id"].tolist() == list(range(4 * N_USERS))
    assert orders["user_id"].tolist() == np.repeat(np.arange(N_USERS), 4).tolist()
    assert orders["user_id"].dtype == orders["order_id"].dtype == np.int64
    assert orders["order_seq"].dtype == np.int32
    assert orders["order_seq"].head(4).tolist() == [1, 2, 3, 4]
    assert orders["items"].head(4).tolist() == [[0, 1, 2], [0, 4], [0], [7, 8, 9, 10]]
    assert orders["n_items"].head(4).tolist() == [3, 2, 1, 4]
    assert orders.at[0, "sales_values"] == [4, 2, 3]
    assert orders.at[3, "sales_values"] == [1800, 900, 900, 900]
    split, _ = assign_temporal_splits(orders)
    assert split["split"].head(4).tolist() == ["train", "train", "val", "test"]
    assert items.at[0, "mean_price"] == pytest.approx((1 + 3 + 5) / 3)
    assert items.at[3, "mean_price"] == items.at[7, "mean_price"] == items.iloc[-1]["mean_price"] == 0.0

    held_out = tx["t_dat"].str[:10].ge("2020-09-04")
    changed = tx.assign(price=tx["price"].where(~held_out, tx["price"] * 7))
    changed.to_parquet(raw / "transactions_train.parquet", index=False)
    perturbed = datasets.load_hm_fashion(raw)
    pd.testing.assert_frame_equal(dataset.items, perturbed.items)
    pd.testing.assert_frame_equal(orders.drop(columns="sales_values"), perturbed.orders.drop(columns="sales_values"))
    assert perturbed.orders.at[0, "sales_values"] == orders.at[0, "sales_values"]
    assert perturbed.orders.at[3, "sales_values"] != orders.at[3, "sales_values"]
    assert datasets.load_dataset(DATASET, raw, min_focal_items=5).orders.empty


@pytest.mark.parametrize(("column", "bad", "match"), [
    ("customer_id", "    ", "customer_id"), ("customer_id", None, "customer_id"),
    ("t_dat", "2020-09", "t_dat"), ("t_dat", "2020-02-31", "t_dat"), ("t_dat", None, "t_dat"),
    ("article_id", "1.00", "article_id"), ("article_id", "0000099999", "missing from articles"),
    ("price", -1, "price"), ("price", float("inf"), "price"), ("price", None, "price"),
])
def test_reject_malformed_even_in_ineligible_rows(raw_data, column, bad, match):
    raw, tx, articles = raw_data
    tx["price"] = tx["price"].astype(float)
    idx = tx.index[tx["customer_id"].eq("a-ineligible-one-day")][0]
    tx.loc[idx, column] = bad
    _parquets(raw, tx, articles)
    with pytest.raises(ValueError, match=match):
        datasets.load_hm_fashion(raw)


def test_reject_duplicate_catalog_keys_after_normalizing(raw_data):
    raw, tx, articles = raw_data
    articles.loc[len(articles)] = articles.loc[articles["article_id"].eq("0000000100")].iloc[0]
    articles.at[len(articles) - 1, "article_id"] = "100"
    _parquets(raw, tx, articles)
    with pytest.raises(ValueError, match="duplicate normalized article_id"):
        datasets.load_hm_fashion(raw)


@pytest.mark.parametrize("size", [100, 200, 500])
def test_sparse_cooc_exact_pool_rank_parity(tmp_path, monkeypatch, size):
    module = _script("02_build_candidate_pools", monkeypatch, tmp_path)
    n = 2400
    cols = np.arange(1, n, dtype=np.int32)[::-1]
    matrix = sparse.csr_matrix((np.ones(2 * len(cols), dtype=np.float32), np.tile(cols, 2),
                                [0, len(cols), 2 * len(cols), *[2 * len(cols)] * (n - 2)]), shape=(n, n))
    counts = np.arange(n) % 3
    stats = TrainingStatistics(9, n, counts, counts / 9, counts > 0, matrix)
    popularity = np.argsort(-counts, kind="mergesort").astype(np.int32)
    adapted = replace(stats, cooc_matrix=module._HMSparseCooc(matrix))
    union = adapted.cooc_matrix[[1, 0, 1]].sum(axis=0)
    assert sparse.issparse(union) and union.shape == (1, n)
    np.testing.assert_array_equal(union.indices, np.arange(1, n))
    for history, obs in [({0: 99, 1800: 4, 1300: 2}, [1, 0, 1]), ({2: 4}, [3, 4]), ({}, []), ({}, [0])]:
        expected = build_candidate_pool_for_order(history, obs, stats, popularity, pool_size=size)
        assert module._build_hm_pool_for_order(history, obs, adapted, popularity, size) == expected
    with pytest.raises(ValueError, match="unobserved catalog items"):
        module._build_hm_pool_for_order({}, [1], adapted, popularity, n)


@pytest.fixture
def prepare(raw_data, tmp_path, monkeypatch):
    raw, tx, articles = raw_data
    _parquets(raw, tx, articles)
    config = tmp_path / "configs"
    config.mkdir()
    shutil.copyfile(ROOT / "configs" / "protocol.yaml", config / "protocol.yaml")
    return _script("01_prepare_data", monkeypatch, tmp_path)


def test_embedding_failure_leaves_preprocessed_output_absent(prepare, tmp_path, monkeypatch):
    def encode(*args, **kwargs):
        raise RuntimeError("synthetic encoder failure")

    monkeypatch.setattr(semantic_ids, "encode_item_texts", encode)
    with pytest.raises(RuntimeError, match="synthetic encoder failure"):
        _main(prepare, monkeypatch, "--dataset", DATASET)
    assert not (tmp_path / "data" / "processed" / DATASET).exists()


@pytest.mark.parametrize("defect", ["empty", "null", "duplicate"])
def test_prepare_rejects_invalid_eligible_users(prepare, tmp_path, monkeypatch, defect):
    def invalid_users(*args, **kwargs):
        orders, users = assign_temporal_splits(*args, **kwargs)
        if defect == "empty":
            users = users.iloc[:0]
        elif defect == "null":
            users["user_id"] = users["user_id"].astype("Int64")
            users.loc[0, "user_id"] = pd.NA
        else:
            users.loc[0, "user_id"] = users.loc[1, "user_id"]
        return orders, users

    monkeypatch.setattr(prepare, "assign_temporal_splits", invalid_users)
    with pytest.raises(ValueError, match="H&M users must have nonempty, nonnull, unique user_id"):
        _main(prepare, monkeypatch, "--dataset", DATASET)
    assert not (tmp_path / "data" / "processed" / DATASET).exists()


@pytest.mark.parametrize(("defect", "message"), [
    ("empty", "test keys must be nonempty"),
    ("null", "test keys must be nonempty, nonnull"),
    ("duplicate", "test keys must be nonempty, nonnull and unique"),
    ("missing", "1 missing, 0 extra"),
    ("extra", "1 missing, 1 extra"),
    ("repeated_user", "1 missing, 0 extra, 1 repeated"),
])
def test_prepare_rejects_invalid_named_test_mask(prepare, tmp_path, monkeypatch, defect, message):
    build_masks = prepare.build_masks_table

    def invalid_mask(*args, **kwargs):
        masks = build_masks(*args, **kwargs)
        mask = masks.index[masks["mask_id"].eq("half_basket_extra_3") & masks["split"].eq("test")]
        if defect == "empty":
            return masks.drop(mask)
        if defect == "missing":
            return masks.drop(mask[0])
        if defect == "duplicate":
            return pd.concat([masks, masks.loc[[mask[0]]]], ignore_index=True)
        if defect == "null":
            masks["order_id"] = masks["order_id"].astype("Int64")
            masks.loc[mask[0], "order_id"] = pd.NA
        elif defect == "extra":
            masks.loc[mask[0], "user_id"] = N_USERS
        else:
            masks.loc[mask[0], "user_id"] = masks.loc[mask[1], "user_id"]
        return masks

    monkeypatch.setattr(prepare, "build_masks_table", invalid_mask)
    with pytest.raises(ValueError, match=f"H&M half_basket_extra_3.*{message}"):
        _main(prepare, monkeypatch, "--dataset", DATASET)
    assert not (tmp_path / "data" / "processed" / DATASET).exists()


def test_prepare_and_pool_entrypoints(prepare, raw_data, tmp_path, monkeypatch, capsys):
    raw, tx, articles = raw_data
    calls = []
    vectors = np.arange(len(ARTICLE_IDS) * 4, dtype=np.float32).reshape(-1, 4) + 1

    def encode(names, model_path, batch_size):
        assert list(names) == ["product_name"]
        assert names.at[1, "product_name"] == "H&M article 0000000101"
        assert names.iloc[-1, 0].startswith("Item 619 | ")
        calls.append((model_path, batch_size))
        return vectors

    monkeypatch.setattr(semantic_ids, "encode_item_texts", encode)
    with pytest.raises(SystemExit, match="2"):
        _main(prepare, monkeypatch, "--dataset", DATASET, "--datasets", DATASET)
    _main(prepare, monkeypatch, "--dataset", DATASET)
    assert calls == [(tmp_path / "data/models/bge-base-en-v1.5", 256)]
    proc = tmp_path / "data" / "processed" / DATASET
    np.testing.assert_array_equal(np.load(proc / "item_embeddings.npy"), vectors)
    category_names = pd.read_parquet(proc / "category_names.parquet")
    assert list(category_names) == ["category_id", "category_name"]
    assert list(category_names.itertuples(index=False, name=None)) == [(0, "Top"), (1, "Shirt"), (2, "Trouser")]
    summary = json.loads((proc / "summary.json").read_text())
    assert (summary["n_items"], summary["n_categories"], summary["n_coarse_categories"]) == (520, 3, 2)
    assert (summary["n_train_orders"], summary["n_val_orders"], summary["n_test_orders"]) == (24, 12, 12)
    users = pd.read_parquet(proc / "users.parquet")
    assert users["user_id"].is_unique
    assert users["val_role"].value_counts().to_dict() == {"tuning": 5, "calibration": 4, "selection": 3}
    stats = load_training_statistics(proc)
    assert stats.n_train_orders == 2 * N_USERS
    assert stats.item_order_counts[:11].tolist() == [24, 12, 12, 0, 12, 0, 0, 0, 0, 0, 0]
    assert stats.cooc_matrix[0, 4] == 12 and stats.cooc_matrix[0, 3] == 0
    masks = pd.read_parquet(proc / "masks.parquet")
    assert set(masks["mask_id"]) == MASKS | {f"half_basket_extra_{i}" for i in (1, 2, 3)}
    assert not masks.duplicated(KEYS).any()
    for mask_id in MASKS:
        single = pd.read_parquet(proc / f"masks_{mask_id}.parquet")
        pd.testing.assert_frame_equal(single, masks.loc[masks["mask_id"].eq(mask_id)].reset_index(drop=True))
    _parquets(raw, tx.iloc[::-1], articles.iloc[::-1])
    _main(prepare, monkeypatch, "--datasets", DATASET)
    pd.testing.assert_frame_equal(pd.read_parquet(proc / "masks.parquet"), masks)

    build = _script("02_build_candidate_pools", monkeypatch, tmp_path)
    with pytest.raises(SystemExit, match="0"):
        _main(build, monkeypatch, "--help")
    assert "nobct_N{N}_subset" in capsys.readouterr().out
    monkeypatch.setattr(build, "_HM_POOL_BATCH_SIZE", 13)
    ckpt = tmp_path / "outputs/checkpoints" / DATASET / "bct_seed13.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.touch()  # the default never attempts to load it
    pool_dir = tmp_path / "data" / "pools" / DATASET
    categories = pd.read_parquet(proc / "items.parquet").set_index("item_idx")["category_id"].to_dict()
    for size in (100, 200, 500):
        _main(build, monkeypatch, "--dataset", DATASET, "--pool-size", str(size))
        tag = f"nobct_N{size}"
        path = pool_dir / f"pools_{tag}.parquet"
        pools = pd.read_parquet(path)
        with pq.ParquetFile(path) as parquet:
            assert parquet.metadata.num_row_groups > 1
            assert parquet.schema_arrow.field("candidate_pool").type == pa.list_(pa.int32())
            assert all(parquet.schema_arrow.field(key).type == pa.int64() for key in ("user_id", "order_id"))
        assert set(pools["pool_id"]) == {tag}
        matched = pools.merge(masks, on=KEYS, validate="one_to_one")
        assert len(matched) == len(pools) == len(masks[masks["mask_id"].isin(MASKS)]) == 69
        for row in matched.itertuples(index=False):
            candidates = set(row.candidate_pool)
            assert len(row.candidate_pool) == len(candidates) == size
            assert candidates <= categories.keys() and candidates.isdisjoint(row.observed_items)
            targets = set(row.target_items)
            hits = candidates & targets
            hit_cats = {categories[i] for i in hits}
            assert row.target_in_pool_rate == row.attainable_recall == len(hits) / len(targets)
            assert row.attainable_hits == len(hits)
            assert row.attainable_covered_categories == len(hit_cats)
            assert row.attainable_catcov == len(hit_cats) / len({categories[i] for i in targets})
        ceilings = json.loads((pool_dir / f"ceilings_{tag}.json").read_text())
        assert ceilings.pop("cooc_split") == "train_only"
        assert ceilings.pop("retriever_bct_seed") is None and set(ceilings) == MASKS
        for mask_id, grp in matched[matched["split"].eq("test")].groupby("mask_id"):
            assert ceilings[mask_id]["n_orders"] == len(grp) == N_USERS
            for key, summary_key in build._HM_CEILING_FIELDS.items():
                assert ceilings[mask_id][summary_key] == pytest.approx(grp[key].mean())
    assert not list(pool_dir.glob("*main_N*"))
    with pytest.raises(ValueError, match="exceeds catalog size"):
        _main(build, monkeypatch, "--dataset", DATASET, "--pool-size", "521")
    with pytest.raises(ValueError, match="unobserved catalog items"):
        _main(build, monkeypatch, "--dataset", DATASET, "--pool-size", "520")
    assert not (pool_dir / "pools_nobct_N520.parquet").exists()

    # Inject correctly sized invalid pools to check the guards run before
    # target-based ceilings and prevent publication of a bad Parquet file.
    for overlap, message in [(True, "observed items"), (False, "duplicate items")]:
        def invalid_pool(history, observed, stats, popularity, pool_size):
            pool = build_candidate_pool_for_order(history, observed, stats, popularity, pool_size=pool_size)
            pool[0] = observed[0] if overlap else pool[1]
            return pool

        with monkeypatch.context() as patch:
            patch.setattr(build, "_build_hm_pool_for_order", invalid_pool)
            patch.setattr(build, "compute_pool_ceilings", lambda *_a, **_kw: pytest.fail("ceilings ran on an invalid pool"))
            with pytest.raises(RuntimeError, match=message):
                _main(build, monkeypatch, "--dataset", DATASET, "--pool-size", "101")
    assert not list(pool_dir.glob("*_nobct_N101.*"))

    # Changing labels without changing observations or histories changes only ceilings.
    path = pool_dir / "pools_nobct_N100.parquet"
    original = pd.read_parquet(path)
    masks["target_items"] = [[len(ARTICLE_IDS) - 1]] * len(masks)
    masks.to_parquet(proc / "masks.parquet", index=False)
    _main(build, monkeypatch, "--dataset", DATASET, "--pool-size", "100", "--no-bct", "--seed", "47", "--overwrite")
    assert "Ignoring legacy --seed=47" in capsys.readouterr().out
    relabeled = pd.read_parquet(path)
    pd.testing.assert_frame_equal(original[KEYS + ["candidate_pool"]], relabeled[KEYS + ["candidate_pool"]])
    assert relabeled["target_in_pool_rate"].eq(0).all()


@pytest.fixture
def prepared_pool_inputs(prepare, tmp_path, monkeypatch):
    monkeypatch.setattr(semantic_ids, "encode_item_texts", lambda names, *_a, **_kw: np.ones((len(names), 2)))
    _main(prepare, monkeypatch, "--dataset", DATASET)
    build = _script("02_build_candidate_pools", monkeypatch, tmp_path)
    return build, tmp_path / "data" / "processed" / DATASET, tmp_path / "data" / "pools" / DATASET


@pytest.mark.parametrize(("extra_args", "message"), [
    (("--max-users", "0"), "H&M --max-users must be positive"),
    (("--max-users", "-3"), "H&M --max-users must be positive"),
    (("--masks", "half_basket_extra_1", "typo"), "unknown H&M --masks: typo"),
])
def test_pool_rejects_invalid_cli_without_creating_outputs(prepared_pool_inputs, monkeypatch, capsys, extra_args, message):
    build, _, pool_dir = prepared_pool_inputs
    with pytest.raises(SystemExit, match="2"):
        _main(build, monkeypatch, "--dataset", DATASET, *extra_args)
    assert message in capsys.readouterr().err
    assert not pool_dir.exists()


@pytest.mark.parametrize(("defect", "message"), [
    ("duplicate", "selected masks contain duplicate keys"),
    ("null_user", "requested masks contain null user_id keys"),
    ("null_order", "selected masks contain null keys"),
    ("unrepresented", "requested masks have no rows for the selected users: half_basket_extra_1"),
])
def test_pool_rejects_malformed_source_keys(prepared_pool_inputs, monkeypatch, defect, message):
    build, proc, pool_dir = prepared_pool_inputs
    path = proc / "masks.parquet"
    masks = pd.read_parquet(path)
    aux = masks["mask_id"].eq("half_basket_extra_1")
    first = masks.index[aux][0]
    args = ["--masks", "half_basket_main", "half_basket_extra_1"]
    if defect == "duplicate":
        masks = pd.concat([masks, masks.loc[[first]]], ignore_index=True)
    elif defect.startswith("null_"):
        key = f"{defect[5:]}_id"
        masks[key] = masks[key].astype("Int64")
        masks.loc[first, key] = pd.NA
    else:
        selected = build._select_eval_users(pd.read_parquet(proc / "users.parquet"), 3)
        masks = masks.loc[~(aux & masks["user_id"].isin(selected))]
        assert masks["mask_id"].eq("half_basket_extra_1").any()
        args.extend(["--max-users", "3"])
    masks.to_parquet(path, index=False, row_group_size=13)
    with pytest.raises(ValueError, match=message):
        _main(build, monkeypatch, "--dataset", DATASET, *args)
    assert not pool_dir.exists()


@pytest.mark.parametrize(("defect", "message"), [
    ("duplicate", "staged pool contains duplicate keys"),
    ("null", "staged pool contains null keys"),
    ("unexpected", "staged pool contains unexpected keys"),
    ("missing", "staged pool is missing 1 selected mask keys"),
])
def test_pool_does_not_publish_either_artifact_on_staged_key_mismatch(
    prepared_pool_inputs, monkeypatch, defect, message,
):
    build, _, pool_dir = prepared_pool_inputs
    monkeypatch.setattr(build, "_HM_POOL_BATCH_SIZE", 13)
    write_table = pq.ParquetWriter.write_table
    first = None

    def write_corrupt(self, table, *args, **kwargs):
        nonlocal first
        if first is None:
            first = table.slice(0, 1)
            if defect == "missing":
                table = table.slice(1)
            elif defect in ("null", "unexpected"):
                key = "order_id" if defect == "null" else "split"
                idx = table.schema.get_field_index(key)
                values = table[key].to_pylist()
                values[0] = None if defect == "null" else "train"
                table = table.set_column(idx, key, pa.array(values, type=table.schema.field(idx).type))
        elif defect == "duplicate":
            # Write a key from an earlier group, exercising cross-batch detection.
            table = pa.concat_tables([first, table])
        return write_table(self, table, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetWriter, "write_table", write_corrupt)
    with pytest.raises(ValueError, match=message):
        _main(build, monkeypatch, "--dataset", DATASET)
    assert list(pool_dir.iterdir()) == []


@pytest.mark.parametrize("side", ["pools", "ceilings"])
def test_frozen_pool_refuses_to_overwrite_either_existing_file(prepared_pool_inputs, monkeypatch, side):
    build, _, pool_dir = prepared_pool_inputs
    pool_dir.mkdir(parents=True)
    paths = {"pools": pool_dir / "pools_nobct_N200.parquet", "ceilings": pool_dir / "ceilings_nobct_N200.json"}
    paths[side].write_bytes(b"frozen")
    with pytest.raises(FileExistsError, match="--overwrite"):
        _main(build, monkeypatch, "--dataset", DATASET)
    assert paths[side].read_bytes() == b"frozen"
    assert list(pool_dir.iterdir()) == [paths[side]]


@pytest.mark.parametrize("restriction", ["users", "masks"])
def test_subset_pool_preserves_canonical(prepared_pool_inputs, monkeypatch, restriction):
    build, proc, pool_dir = prepared_pool_inputs
    args = ("--dataset", DATASET)
    _main(build, monkeypatch, *args)

    canonical_path = pool_dir / "pools_nobct_N200.parquet"
    ceilings_path = pool_dir / "ceilings_nobct_N200.json"
    canonical = pd.read_parquet(canonical_path)
    canonical_bytes = canonical_path.read_bytes(), ceilings_path.read_bytes()
    # Per-role rounding at 11 and caps at/above 12 all select the whole cohort.
    for cap in (11, N_USERS, N_USERS + 1):
        _main(build, monkeypatch, *args, "--max-users", str(cap), "--masks", *sorted(MASKS))
        tag = f"nobct_N200_subset{cap}"
        capped = pd.read_parquet(pool_dir / f"pools_{tag}.parquet")
        pd.testing.assert_frame_equal(capped, canonical.assign(pool_id=tag))
        assert (pool_dir / f"ceilings_{tag}.json").read_bytes() == canonical_bytes[1]
        assert (canonical_path.read_bytes(), ceilings_path.read_bytes()) == canonical_bytes

    subset_args = ("--max-users", "3") if restriction == "users" else ("--masks", "leave_one", "half_basket_extra_1")
    _main(build, monkeypatch, *args, *subset_args)
    assert (canonical_path.read_bytes(), ceilings_path.read_bytes()) == canonical_bytes
    subset_tag = "nobct_N200_subset3" if restriction == "users" else "nobct_N200_subset"
    subset = pd.read_parquet(pool_dir / f"pools_{subset_tag}.parquet")
    assert set(subset["pool_id"]) == {subset_tag}
    if restriction == "users":
        user_ids = set(subset["user_id"])
        assert len(user_ids) == 3
        expected = canonical.loc[canonical["user_id"].isin(user_ids)]
        assert len(subset) == 18 - 3 * (0 in user_ids)
        expected_test_counts = dict.fromkeys(MASKS, 3)
    else:
        masks = pd.read_parquet(proc / "masks.parquet", columns=KEYS)
        expected = masks.loc[masks["mask_id"].isin({"leave_one", "half_basket_extra_1"})]
        assert len(subset) == 23 + N_USERS
        expected_test_counts = {"leave_one": N_USERS, "half_basket_extra_1": N_USERS}
    pd.testing.assert_frame_equal(subset[expected.columns], expected.reset_index(drop=True).assign(
        **({"pool_id": subset_tag} if restriction == "users" else {}),
    ))
    ceilings = json.loads((pool_dir / f"ceilings_{subset_tag}.json").read_text())
    assert ceilings.pop("retriever_bct_seed") is None
    assert ceilings.pop("cooc_split") == "train_only"
    assert {mask: row["n_orders"] for mask, row in ceilings.items()} == expected_test_counts
