"""Synthetic data and mock transport only; never download from this suite."""

import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
import gzip
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import pytest
import pyarrow as pa
import pyarrow.parquet as pq


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/23_stage_a_fetch_and_audit_datasets.py"
BATCH = SCRIPT.parent / "slurm" / "23_stage_a2_fetch_audit.sbatch"
SPEC = importlib.util.spec_from_file_location("stage_a2", SCRIPT)
A2 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(A2)


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    def reject(*args, **kwargs):
        pytest.fail("synthetic tests must not use the network")

    monkeypatch.setattr(A2.requests.sessions.Session, "request", reject)


def csv_file(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows([header, *rows])
    return path


def json_lines(path, rows, *, literal=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write((repr(row) if literal else json.dumps(row)) + "\n")
    return path


def test_hm_daily_unique_focal_and_coverage(tmp_path):
    items = [
        ("u", "2020-01-03", "001", "$2.50"), ("u", "2020-01-01", "001", "2"),
        ("u", "2020-01-02", "002", "3"), ("u", "2020-01-03", "002", ""),
        ("u", "2020-01-03", "003", "4"), ("u", "2020-01-03", "004", "5"),
        ("u", "2020-01-03", "004", "5"),
        ("short", "2020-01-01", "001", "2"), ("short", "2020-01-02", "001", "2"),
        ("short", "2020-01-03", "005", "2"),
        ("two", "2020-01-01", "001", "2"),
        *(("two", "2020-01-02", item, "1") for item in ("001", "002", "003", "004")),
    ]
    csv_file(tmp_path / "transactions_train.csv", A2.HM_FILES["transactions_train.csv"], items)
    csv_file(tmp_path / "articles.csv", A2.HM_FILES["articles.csv"], [
        ("001", "1", "2", "Tee", "Cotton"), ("002", "", "2", "", "Silk"),
        ("003", "1", "", "Tee", ""), ("004", "", "", "Boot", ""), ("005", "2", "3", "", ""),
        ("999", "1", "1", "Not purchased", "Does not affect denominator"),
    ])
    csv_file(tmp_path / "customers.csv", ("customer_id",), [("u",), ("short",), ("two",)])
    stats = A2.audit_transactions(tmp_path, rees=False, scratch=tmp_path, chunksize=2)
    assert (stats["n_raw_rows"], stats["n_users"], stats["n_baskets"], stats["n_items"]) == (15, 3, 8, 5)
    assert (stats["n_eligible_users"], stats["n_eligible_baskets"], stats["median_focal_basket_size"]) == (1, 1, 4)
    assert stats["repeat_item_rate_in_focal"] == 0.5
    assert stats["native_category_coverage"] == stats["text_coverage"] == 0.8
    assert stats["price_coverage"] == pytest.approx(14 / 15)
    assert stats["gate_passed"] is False


def hm_parquet_payloads(day_values):
    tables = {
        "transactions_train.parquet": pa.table({
            "customer_id": ["u"] * 7,
            "t_dat": day_values,
            "article_id": [1, 2, 1, 2, 3, 4, 4],
            "price": [1.0, 2.0, 3.0, 2.0, None, 4.0, 4.0],
            "irrelevant_column": ["not projected"] * 7,
        }),
        "articles.parquet": pa.table({
            "article_id": ["001", "002", "003", "004", "999"],
            "product_type_no": [1, None, 3, None, 9],
            "garment_group_no": [None, 2, None, None, 9],
            "prod_name": ["Tee", None, "Jeans", None, "Not purchased"],
            "detail_desc": [None, "Silk", None, None, "Not purchased"],
        }),
        "customers.parquet": pa.table({"customer_id": ["u"]}),
    }
    data = {}
    for name, table in tables.items():
        sink = pa.BufferOutputStream()
        pq.write_table(table, sink, row_group_size=2)
        data[name] = sink.getvalue().to_pybytes()
    return data


@pytest.mark.parametrize("competition_status", [403, 404])
@pytest.mark.parametrize("timestamp", [False, True], ids=["date", "timestamp"])
def test_hm_uses_cookie_free_parquet_fallback_and_streams_projected_batches(
    tmp_path, monkeypatch, competition_status, timestamp,
):
    days = (1, 2, 3, 3, 3, 3, 3)
    day_values = ([datetime(2020, 1, day, hour) for hour, day in enumerate(days)]
                  if timestamp else [date(2020, 1, day) for day in days])
    payloads = hm_parquet_payloads(day_values)
    token_path = tmp_path / "synthetic-token"
    token_path.write_text("fixture-hm-access", encoding="utf-8")
    directory = tmp_path / "hm_fashion"
    seen = []

    def kaggle(self, url, *, headers, **kwargs):
        assert headers["User-Agent"] == "slate-basket-downloader/1.0"
        assert headers["Accept-Encoding"] == "identity"
        assert headers["Authorization"] == "Bearer fixture-hm-access"
        seen.append(url)
        # Simulate Session.get retaining a Set-Cookie from each response,
        # including the failed competition request.
        status = 403 if self.cookies else 200
        self.cookies.set("kaggle_session", "mock-cookie", domain="www.kaggle.com", path="/")
        if "/competitions/" in url:
            return MockResponse(competition_status)
        assert url.startswith(f"{A2.KAGGLE}/datasets/download/{A2.HM_PARQUET_DATASET}/")
        if status == 403:
            return MockResponse(status)
        name = url.rsplit("/", 1)[-1]
        raw = payloads[name]
        if name == "articles.parquet":
            # Kaggle per-file downloads may wrap the asset in a ZIP.
            wrapped = io.BytesIO()
            with zipfile.ZipFile(wrapped, "w") as archive:
                archive.writestr(f"folder/{name}", raw)
            raw = wrapped.getvalue()
        return MockResponse(200, raw, headers={"Content-Length": str(len(raw))})

    monkeypatch.setattr(A2.requests.Session, "get", kaggle)
    with_token = A2.parse_args(["--kaggle-token-path", str(token_path)])
    fetcher = A2.Fetcher(with_token)
    try:
        inputs = A2.fetch_hm(fetcher, directory)
    finally:
        fetcher.close()
    assert [path.name for path in inputs] == list(A2.HM_PARQUET_FILES)
    assert [attempt["http_status"] for attempt in fetcher.attempts] == [competition_status, 200, 200, 200]
    assert [attempt["source"] for attempt in fetcher.attempts] == ["kaggle_competition"] + ["kaggle_hm_parquet"] * 3
    assert len(seen) == 4 and not list(directory.glob("*.part"))
    assert not list(directory.glob("*.csv"))

    actual_iter_batches = pq.ParquetFile.iter_batches
    batch_calls = []

    def spy(self, *, batch_size, columns, use_threads):
        batch_calls.append((batch_size, tuple(columns), use_threads))
        yield from actual_iter_batches(self, batch_size=batch_size, columns=columns, use_threads=use_threads)

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", spy)
    stats = A2.audit_hm(inputs, scratch=tmp_path, chunksize=2)
    assert batch_calls == [(2, A2.HM_FILES[name], False) for name in ("transactions_train.csv", "articles.csv")]
    assert stats["input_format"] == "parquet" and stats["input_files"] == list(A2.HM_PARQUET_FILES)
    assert (stats["n_raw_rows"], stats["n_users"], stats["n_baskets"], stats["n_items"]) == (7, 1, 3, 4)
    assert stats["n_eligible_users"] == 1 and stats["median_focal_basket_size"] == 4
    assert stats["repeat_item_rate_in_focal"] == 0.5
    assert stats["native_category_coverage"] == stats["text_coverage"] == 0.75
    assert stats["price_coverage"] == pytest.approx(6 / 7)

    # An incomplete/invalid CSV set must not shadow the complete local Parquet set.
    (directory / "transactions_train.csv").write_text("wrong_header\nwrong_value\n", encoding="utf-8")
    local = A2.Fetcher(A2.parse_args(["--skip-download"]))
    try:
        assert A2.fetch_hm(local, directory) == inputs
    finally:
        local.close()
    assert len(seen) == 4


def test_rees_streams_chunks_and_merges_same_session_across_months(tmp_path, monkeypatch):
    def row(kind, user, session, day, item, cat="", brand="", price="1"):
        return kind, user, session, f"{day} 12:00:00 UTC", item, cat, brand, price

    paths = [
        csv_file(tmp_path / "2019-Oct.csv", A2.REES_COLS, [
            row("purchase", "1", "z-early", "2019-10-03", "10", "clothes", "b"),
            row("view", "99", "only-viewed", "2019-10-05", "90", "false", "false"),
            row("purchase", "1", "k-middle", "2019-10-25", "20"),
            row("purchase", "1", "a-focal", "2019-10-31", "10"),
            row("cart", "1", "a-focal", "2019-10-31", "50", "false", "false"),
        ]),
        csv_file(tmp_path / "2019-Nov.csv", A2.REES_COLS, [
            row("purchase", "1", "a-focal", "2019-11-01", "10"),
            row("purchase", "1", "a-focal", "2019-11-01", "20", "", "b"),
            row("purchase", "1", "a-focal", "2019-11-01", "30", "clothes", "", ""),
            row("purchase", "1", "a-focal", "2019-11-01", "40", "clothes"),
            row("purchase", "1", "", "2019-11-01", "80", "not-groupable"),
            row("purchase", "1", "invalid-time", "not-a-date", "90", "not-groupable"),
        ]),
    ]
    actual_read = A2.pd.read_csv
    sizes = []

    def spy(*args, **kwargs):
        sizes.append(kwargs["chunksize"])
        return actual_read(*args, **kwargs)

    monkeypatch.setattr(A2.pd, "read_csv", spy)
    stats = A2.audit_transactions(paths, rees=True, scratch=tmp_path, chunksize=2)
    assert A2.CHUNKSIZE == 500_000
    assert sizes == [2, 2]
    assert (stats["n_raw_rows"], stats["n_purchase_rows"], stats["n_users"], stats["n_baskets"]) == (11, 9, 1, 3)
    assert stats["n_purchase_rows_in_baskets"] == 7
    assert stats["n_purchase_rows_missing_basket_key"] == stats["n_purchase_rows_invalid_timestamp"] == 1
    assert (stats["n_items"], stats["n_eligible_users"], stats["median_focal_basket_size"]) == (4, 1, 4)
    assert stats["repeat_item_rate_in_focal"] == 0.5
    assert stats["native_category_coverage"] == 0.75
    assert stats["brand_coverage"] == 0.5
    assert stats["price_coverage"] == pytest.approx(8 / 9)
    assert stats["full_requested_period"] is True


def steam_fixture(directory, n_bundles=2):
    bundles = [
        {"bundle_id": i, "bundle_name": "Set", "items": [
            {"item_id": "1", "genre": "Action, Indie", "discounted_price": "$1"},
            {"item_id": "2", "genre": "Adventure"}, {"item_id": "3"}, {"item_id": "4"},
            {"item_id": "4"},
        ]} for i in range(n_bundles - 1)
    ]
    bundles.append({"bundle_id": n_bundles, "items": [{"item_id": "2"}]})
    json_lines(directory / A2.STEAM_CORE[0], bundles, literal=True)
    json_lines(directory / A2.STEAM_CORE[1], [
        {"id": "1", "genres": ["Action", "indie"], "publisher": "A"},
        {"id": "2", "genres": ["Adventure"], "publisher": "A"},
        {"id": "3", "genres": ["Strategy"], "price": "Free to Play", "publisher": "B"},
    ], literal=True)
    json_lines(directory / A2.STEAM_AUX[0], [{"user_id": "u", "reviews": []}], literal=True)


def test_steam_literal_lines_and_curated_members(tmp_path):
    steam_fixture(tmp_path)
    stats = A2.audit_steam(tmp_path)
    assert stats["role"] == "external_curated_bundle_control"
    assert (stats["n_unique_bundles"], stats["n_unique_bundle_items"], stats["median_bundle_size"]) == (2, 4, 2.5)
    assert stats["pct_bundles_ge_4_items"] == 50
    assert stats["n_items_with_genres"] == 3
    assert stats["multi_label_genre_coverage"] == 0.25
    assert stats["mean_genres_per_item"] == 1
    assert stats["price_coverage"] == 0.5
    assert stats["top_publisher_share_of_known_items"] == pytest.approx(2 / 3)
    assert stats["gate_passed"] is False


def test_steam_observed_blank_member_ids_preserve_the_identified_items(tmp_path):
    blank = {"item_id": "", "item_url": "http://store.steampowered.com/app/", "discounted_price": "$19.99"}
    json_lines(tmp_path / A2.STEAM_CORE[0], [
        {"bundle_id": "166", "items": [
            {"item_id": "0010", "genre": "Indie"}, {"item_id": 10}, blank,
            {"item_id": 20.0}, {"item_id": {"app_id": "30"}}, {"item_id": 20.5},
            {"item_id": {"app_id": "40", "id": "50"}},
        ]},
        {"bundle_id": "1141", "items": [blank, blank]},
        {"bundle_id": "", "items": [{"item_id": "999"}]},
        {"items": [{"item_id": "998"}]},
        {"bundle_id": "297", "items": None},
    ], literal=True)
    json_lines(tmp_path / A2.STEAM_CORE[1], [
        {"id": "", "title": "Unknown", "price": 9.99},
        {"id": 20, "genres": ["Adventure"], "price": 4.99},
        {"id": "30", "genres": ["Action"]},  # A valid item with no price.
    ], literal=True)
    stats = A2.audit_steam(tmp_path)
    assert stats["n_bundle_rows"] == 5
    assert stats["n_bundle_rows_missing_id"] == 2
    assert stats["n_bundle_rows_invalid_items"] == 1
    assert stats["n_bundle_member_rows"] == 9
    assert stats["n_bundle_members_missing_item_id"] == 5
    assert (stats["n_unique_bundles"], stats["n_empty_bundles"], stats["n_unique_bundle_items"]) == (1, 2, 3)
    assert stats["median_bundle_size"] == stats["n_items_with_genres"] == 3
    assert stats["price_coverage"] == pytest.approx(1 / 3)
    assert stats["n_game_rows_missing_id"] == 1


def test_steam_duplicate_member_sets_ignore_order_and_bundle_id(tmp_path):
    json_lines(tmp_path / A2.STEAM_CORE[0], [
        {"bundle_id": str(bundle), "items": [{"item_id": member} for member in members]}
        for bundle, members in [(1, [10, 20, 20]), (2, [20, 10]), (3, [10, 30]), (4, [])]
    ], literal=True)
    json_lines(tmp_path / A2.STEAM_CORE[1], [{"id": "10"}], literal=True)
    stats = A2.audit_steam(tmp_path)
    assert stats["n_unique_bundles"] == 3
    assert stats["n_unique_member_sets"] == 2
    assert stats["n_empty_bundles"] == 1
    assert "member set: 1." in stats["publisher_or_series_concentration_note"]
    assert "Stage E splits" in stats["publisher_or_series_concentration_note"]


PRODUCTS = ["B00000000" + suffix for suffix in "ABCDEFG"]
A, B, C, D, E, CHILD, AUDIO = PRODUCTS


def amazon_fixture(directory, year, *, mixed=True, cat="Electronics"):
    def item(asin, leaf, title, spec=None, **extras):
        row = {"title": title, "price": "$3.00", **extras}
        path = (["Electronics", "Audio"] if asin == AUDIO else
                ["Electronics", "Camera &amp; Photo", leaf])
        if year == 2018:
            row.update(asin=asin, category=path)
            if spec:
                row["tech1"] = f"<table><tr><th>Lens Mount</th><td>{spec}</td></tr></table>"
        else:
            row.update(parent_asin=asin, categories=path)
            if spec:
                row["details"] = {"Lens Mount": spec}
        return row

    edges = ({"also_view": [B, B, A], "also_buy": [C, E]} if year == 2018
             else {"bought_together": [{"asin": C}, {"url": f"https://www.amazon.com/dp/{C}"}, E]})
    rows = [
        item(A, "Bodies", "Canon RF mount camera", "Canon RF", **edges),
        item(B, "Bodies", "Canon RF mount body", "Canon RF"),
        item(C, "Lenses", "Zoom lens", "Canon RF"),
        item(D, "Lenses", "Nikon Z mount", "Nikon Z"),
        item(E, "Lenses", "Cap"),
        item(AUDIO, "Audio", "Outside of Camera & Photo"),
    ]
    if mixed:
        if year == 2018:
            rows += [item(CHILD, "Lenses", "Sony E mount", "Sony E", parent_asin=D)]
        else:
            rows[3]["details"]["Lens Mount"] = ["Nikon Z", "Sony E"]
    events = [
        ("complement", C, 20), ("complement", A, 10),
        ("substitute", A, 10), ("substitute", B, 20),
        ("no_spec", A, 10), ("no_spec", E, 20),
        ("skip_last_outside", A, 10), ("skip_last_outside", C, 20), ("skip_last_outside", AUDIO, 30),
        ("no_bridging", A, 10), ("no_bridging", AUDIO, 20), ("no_bridging", C, 30),
        ("ties", A, 10), ("ties", C, 10),
        ("singleton", A, 10),
    ]
    if year == 2018:
        meta = json_lines(directory / f"meta_{cat}.json.gz", rows)
        reviews = json_lines(directory / f"{cat}_5.json.gz",
                             [{"reviewerID": u, "asin": i, "unixReviewTime": t} for u, i, t in events])
    else:
        meta = json_lines(directory / f"meta_{cat}.jsonl", rows)
        reviews = csv_file(directory / f"{cat}.csv.gz", ("user_id", "parent_asin", "rating", "timestamp"),
                           [(u, i, 4, t) for u, i, t in events])
    return meta, reviews


@pytest.mark.parametrize("year", [2018, 2023])
@pytest.mark.parametrize("mixed", [True, False])
def test_amazon_camera_graph_specs_and_last_holdout(tmp_path, year, mixed):
    stats = A2.audit_amazon(amazon_fixture(tmp_path, year, mixed=mixed), year, "Electronics", tmp_path)
    assert (stats["n_items"], stats["n_leaf_categories"]) == (5, 2)
    assert stats["structured_spec_coverage"] == 0.8
    assert stats["n_leaves_spec_coverage_ge_40pct"] == 2
    assert stats["mixed_parent_rate"] == (0.2 if mixed else 0)
    assert stats["share_leaves_mixed_parents_gt_30pct"] == (0.5 if mixed else 0)
    assert stats["n_leaves_passing_both_spec_and_mixed_gates"] == 0
    assert stats["eligible_leaf_gate_passed"] is None
    assert stats["mixed_rate_among_parents_with_interface_evidence"] == (0.25 if mixed else 0)
    assert stats["mixed_parent_gate_passed"] is (True if year == 2018 and mixed else None)
    assert (stats["n_test_events"], stats["complement_events"], stats["substitute_events"]) == (
        5, 1, 1 if year == 2018 else None
    )
    assert stats["relation_signal_available"] is True
    assert stats["other_events"] == 4 - int(year == 2018)
    assert stats["n_tied_latest_timestamp_events"] == 1
    assert stats["n_holdouts_out_of_scope_or_missing_metadata"] == 1
    assert stats["complement_gate_passed"] is stats["gate_passed"] is False
    probe = stats["text_spec_consistency"]
    assert probe["n_sampled"] == 4
    assert probe["n_with_text_extraction"] == 3
    assert probe["agreement_rate"] == (0.5 if mixed and year == 2023 else 0.75)
    if year == 2018:
        assert (stats["n_items_with_also_view"], stats["n_also_view_edges"]) == (1, 1)
        assert (stats["n_items_with_also_buy"], stats["n_also_buy_edges"]) == (1, 2)
        assert stats["n_parents_with_explicit_child_ids_in_metadata"] == int(mixed)
    else:
        assert stats["n_items_with_bought_together"] == 1
        assert stats["n_bought_together_edges"] == 2
        assert stats["substitute_signal"] == "not_available_in_export"


@pytest.mark.parametrize("year", [2018, 2023])
def test_structured_interfaces_exclude_availability_and_generic_mounts(year):
    fields = {
        "Batteries Required?": ["No", "Yes", "2 AA batteries required"],
        "Batteries Included?": ["Yes", "No", "AA batteries included"],
        "Battery Type": ["yes", "NO", "true", "false", "included", "not included", "required", "not required"],
        "Connector Type": [True, False, "Yes; not included", "No/Yes"],
        "Mounting Type": ["Wall/Deck/Tabletop/Floor", "Ceiling"],
        "Mount Type": ["Clamp", "Pedestal", "Wall mount"],
        "Lens Mount": ["Wall", "Wall mount", "Ceiling", "Deck", "Tabletop", "Door", "Floor",
                       "Freestanding", "Surface", "Flush", "Recessed", "Under cabinet", "Countertop",
                       "Pedestal", "Clamp", "Clip", "Adhesive", "Magnetic", "Wall/Deck/Tabletop/Floor"],
    }
    if year == 2018:
        cells = "".join(f"<tr><th>{name}</th><td>{value}</td></tr>"
                        for name, contents in fields.items() for value in contents)
        record = {"tech1": f"<table>{cells}</table>"}
    else:
        record = {"details": fields}
    assert A2.structured_interfaces(record, year) == ({}, False)


def test_structured_interfaces_keep_real_battery_and_mount_standards():
    assert A2.structured_interfaces({"details": {
        "Battery Model": "LP-E6", "Mounting Type": "Sony E Mount",
        "Lens Mount": ["Wall", "Canon EF", "not included", "M4/3"],
    }}, 2023) == ({"battery": {"lpe6"}, "mount": {"sonye", "ef", "m4/3"}}, False)


def worker_with_forbidden_http(args, *worker_args):
    # Install the transport stub inside the fresh interpreter.
    token = Path(args.kaggle_token_path).read_text(encoding="utf-8")

    def forbidden(self, url, **kwargs):
        assert self.trust_env is False
        assert kwargs["headers"]["Authorization"] == f"Bearer {token}"
        response = A2.requests.Response()
        response.status_code = 403
        message = f"{token} {os.environ['HTTPS_PROXY']} {os.environ['HF_TOKEN']} Authorization"
        raise A2.requests.HTTPError(message, response=response)

    A2.requests.Session.get = forbidden
    A2.source_worker(args, *worker_args)


@pytest.mark.parametrize("strict", [False, True])
def test_fault_isolation_never_serializes_exception_credentials(tmp_path, monkeypatch, capfd, strict):
    raw, output = tmp_path / "raw", tmp_path / "reports"
    steam_fixture(raw / "steam_bundle", n_bundles=300)
    token = "fixture-kaggle-bearer-only"
    secret_proxy = "http://fixture-proxy-user:fixture-proxy-password@example.invalid"
    secret_hf = "fixture-hf-bearer-only"
    token_path = tmp_path / "fixture_kaggle_access"
    token_path.write_text(token, encoding="utf-8")
    monkeypatch.setenv("HTTPS_PROXY", secret_proxy)
    monkeypatch.setenv("HF_TOKEN", secret_hf)
    monkeypatch.setattr(A2, "source_worker", worker_with_forbidden_http)
    code = A2.main(["--only", "hm_fashion,steam_bundle", "--raw-dir", str(raw),
                    "--output-dir", str(output), "--kaggle-token-path", str(token_path),
                    *(["--strict"] if strict else [])])
    json_text = (output / "dataset_audit_20261201.json").read_text()
    csv_path = output / "stage_a" / "dataset_audit_summary.csv"
    captured = capfd.readouterr()
    for secret in (token, secret_proxy, secret_hf, str(token_path), "Authorization"):
        assert all(secret not in artifact for artifact in (json_text, csv_path.read_text(),
                                                            captured.out, captured.err))
    hm, steam = json.loads(json_text)["datasets"]
    assert code == int(strict)
    assert hm["status"] == hm["download_status"] == "download_failed"
    assert hm["http_status"] == 403
    assert hm["recommended_action"] == A2.HM_ACTION
    assert steam["status"] == "ok" and steam["gate_passed"] is True
    with csv_path.open() as stream:
        assert [row["status"] for row in csv.DictReader(stream)] == ["download_failed", "ok"]
    assert not list(raw.rglob("*.part"))


def test_rees_archive_extraction_is_targeted_and_local(tmp_path):
    directory = tmp_path / "rees46"
    directory.mkdir()
    with zipfile.ZipFile(directory / "rees46.zip", "w") as archive:
        header = ",".join(A2.REES_COLS)
        for name in A2.REES_FILES:
            archive.writestr(f"subdir/{name}", f"{header}\npurchase,u,s,2019-10-01 13:00:00 UTC,1,,,1\n")
        archive.writestr("../unrelated.txt", "not extracted")
    fetcher = A2.Fetcher(A2.parse_args(["--skip-download"]))
    try:
        local = A2.fetch_rees(fetcher, directory)
    finally:
        fetcher.close()
    assert [path.name for path in local] == list(A2.REES_FILES)
    assert not (tmp_path / "unrelated.txt").exists()
    assert not list(directory.glob("*.part"))


class MockResponse:
    def __init__(self, status, *blocks, headers=None):
        self.status_code = status
        self.headers = headers or {}
        self.blocks = blocks

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def iter_content(self, _):
        yield from self.blocks


def test_download_retries_with_backoff_and_reuses_valid_file(tmp_path, monkeypatch):
    delays, calls = [], []
    monkeypatch.setattr(A2.time, "sleep", delays.append)
    dest = tmp_path / "sample.csv"

    def timeout_then_success(self, url, **kwargs):
        assert kwargs["timeout"] == 2
        assert kwargs["headers"]["User-Agent"] == "slate-basket-downloader/1.0"
        calls.append(url)
        assert not dest.exists()
        if len(calls) <= 3:
            raise A2.requests.Timeout("raw network details should not be saved")
        return MockResponse(200, b"x\n", b"1\n", headers={"Content-Length": "4"})

    monkeypatch.setattr(A2.requests.Session, "get", timeout_then_success)
    fetcher = A2.Fetcher(A2.parse_args(["--timeout", "2"]))
    candidate = (dest, "csv", "test_origin", "https://example.invalid/sample.csv", None)
    try:
        assert fetcher.choose([candidate], ("x",)) == dest
        assert fetcher.choose([candidate], ("x",)) == dest
    finally:
        fetcher.close()
    assert dest.read_bytes() == b"x\n1\n"
    assert len(calls) == 4 and delays == [1, 2, 4]
    assert [record["status"] for record in fetcher.attempts] == ["failed"] * 3 + ["downloaded", "reused"]
    assert {record["error_code"] for record in fetcher.attempts[:3]} == {"timeout"}
    assert not list(tmp_path.glob("*.part"))


@pytest.mark.parametrize("content_length", [None, "33"])
def test_download_cap_before_or_during_stream(tmp_path, monkeypatch, content_length):
    iterated = []

    class SizedResponse(MockResponse):
        def iter_content(self, chunk_size):
            iterated.append(True)
            yield from super().iter_content(chunk_size)

    monkeypatch.setattr(A2.requests.Session, "get",
                        lambda *a, **k: SizedResponse(200, b"x" * 15, b"x" * 18,
                                                      headers={"Content-Length": content_length or ""}))
    fetcher = A2.Fetcher(A2.parse_args(["--max-gb-per-file", "0.000000032"]))
    dest = tmp_path / "sample.csv"
    try:
        with pytest.raises(A2.AuditError) as exc:
            fetcher.download(dest, "csv", "test_origin", "https://example.invalid/sample.csv")
        assert exc.value.code == "oversized"
    finally:
        fetcher.close()
    assert bool(iterated) is (content_length is None)
    assert list(tmp_path.iterdir()) == []


def test_hf_fallback_keeps_token_off_mirror_and_uses_publisher_gzip(tmp_path, monkeypatch):
    token = "synthetic-hf-only"
    monkeypatch.setenv("HF_TOKEN", token)
    seen = []

    def request(self, url, *, headers, **kwargs):
        seen.append(url)
        if url.startswith(A2.HF + "/"):
            assert headers["Authorization"] == f"Bearer {token}"
            if url.endswith("meta_Electronics.jsonl"):
                return MockResponse(200, b'{"parent_asin":"B00000000A"}\n')
        else:
            assert "Authorization" not in headers
            if url.startswith(A2.UCSD + "/"):
                return MockResponse(200, gzip.compress(b"user_id,parent_asin,timestamp\nu,B00000000A,1\n"))
        return MockResponse(404)

    monkeypatch.setattr(A2.requests.Session, "get", request)
    fetcher = A2.Fetcher(A2.parse_args([]))
    try:
        meta, review = A2.fetch_amazon(fetcher, tmp_path, 2023, "Electronics")
    finally:
        fetcher.close()
    assert meta.name == "meta_Electronics.jsonl" and review.name == "Electronics.csv.gz"
    assert seen[0].startswith("https://hf-mirror.com/") and seen[1].startswith(A2.HF + "/")
    assert seen[-1].startswith(A2.UCSD + "/")
    assert [a["http_status"] for a in fetcher.attempts] == [404, 200, 404, 404, 200]


def test_gzip_with_truncated_trailer_is_not_published(tmp_path, monkeypatch):
    bad = gzip.compress(b'{"asin":"B00000000A"}\n')[:-4]
    monkeypatch.setattr(A2.time, "sleep", lambda _: None)
    monkeypatch.setattr(A2.requests.Session, "get", lambda *a, **k: MockResponse(200, bad))
    dest = tmp_path / "broken.json.gz"
    fetcher = A2.Fetcher(A2.parse_args([]))
    try:
        with pytest.raises(A2.AuditError) as exc:
            fetcher.download(dest, "json.gz", "test_origin", "https://example.invalid/broken.json.gz")
        assert exc.value.code == "invalid_file"
        assert len(fetcher.attempts) == 4
    finally:
        fetcher.close()
    assert list(tmp_path.iterdir()) == []


def test_amazon_proposal_threshold_boundaries_are_inclusive(tmp_path):
    passing = A2.leaf_metrics({"items": 10, "spec": 4, "mixed": 3, "observable": 5, "labeled_children": 1})
    assert passing["spec_gate_passed"] and passing["mixed_parent_gate_passed"]
    failing = A2.leaf_metrics({"items": 10, "spec": 3, "mixed": 4, "observable": 5, "labeled_children": 1})
    assert not failing["spec_gate_passed"] and not failing["mixed_parent_gate_passed"]
    no_child = A2.leaf_metrics({"items": 10, "spec": 4, "mixed": 3, "observable": 5})
    assert no_child["mixed_parent_rate"] == 0.30
    assert no_child["mixed_rate_among_parents_with_interface_evidence"] == 0.60
    assert no_child["mixed_parent_gate_passed"] is None
    no_interfaces = A2.leaf_metrics({"items": 10, "spec": 0, "mixed": 0, "observable": 0, "labeled_children": 1})
    assert no_interfaces["mixed_parent_gate_passed"] is None
    assert no_interfaces["mixed_rate_among_parents_with_interface_evidence"] is None
    rows = [
        {"parent_asin": A, "asin": A, "categories": ["Electronics", "Camera", "Bodies"],
         "details": {"Lens Mount": "Nikon Z"}, "bought_together": [C]},
        {"parent_asin": C, "categories": ["Electronics", "Camera", "Lenses"],
         "details": {"Lens Mount": "Nikon Z"}},
    ]
    meta = json_lines(tmp_path / "meta.jsonl", rows)
    reviews = csv_file(tmp_path / "ratings.csv", ("user_id", "parent_asin", "timestamp"),
                       [(f"user{i}", product, stamp) for i in range(2_000)
                        for product, stamp in [(A, 1), (C, 2)]])
    stats = A2.audit_amazon((meta, reviews), 2023, "Electronics", tmp_path)
    assert stats["complement_events"] == 2_000
    assert stats["complement_gate_passed"] is True
    assert stats["n_parents_with_explicit_child_ids_in_metadata"] == 0
    assert stats["mixed_parent_gate_passed"] is stats["gate_passed"] is None
    assert all(row["mixed_parent_gate_passed"] is None for row in stats["leaf_categories"])
    json_lines(meta, [*rows, {**rows[0], "asin": CHILD}])
    stats = A2.audit_amazon((meta, reviews), 2023, "Electronics", tmp_path)
    assert stats["n_parents_with_explicit_child_ids_in_metadata"] == 1
    assert stats["n_leaves_passing_both_spec_and_mixed_gates"] == 1
    assert stats["n_leaves_with_indeterminate_joint_gate"] == 1
    assert stats["complement_gate_passed"] is stats["mixed_parent_gate_passed"] is stats["gate_passed"] is True

    json_lines(meta, [*rows, {**rows[0], "asin": CHILD, "details": {"Lens Mount": "Sony E"}}])
    stats = A2.audit_amazon((meta, reviews), 2023, "Electronics", tmp_path)
    assert stats["eligible_leaf_gate_passed"] is None
    assert stats["complement_gate_passed"] is True
    assert stats["mixed_parent_gate_passed"] is stats["gate_passed"] is False


def checkpoint_rows(output):
    with (output / "stage_a/dataset_audit_summary.csv").open(encoding="utf-8") as stream:
        csv_rows = list(csv.DictReader(stream))
    report = json.loads((output / A2.REPORT_JSON).read_text(encoding="utf-8"))
    rows = report["datasets"]
    assert [(r["dataset"], r["department"] or "", r["status"]) for r in rows] == [
        (r["dataset"], r["department"], r["status"]) for r in csv_rows
    ]
    return rows


def blocking_worker(args, *worker_args):
    blocked_phase = os.environ["A2_TEST_BLOCKED_PHASE"]

    def block():
        # This runs while the overall CLI is still active, proving both
        # checkpoints were visible before the slow source had finished.
        rows = checkpoint_rows(args.output_dir)
        assert [r["dataset"] for r in rows] == ["amazon_2018", "steam_bundle"]
        (args.output_dir / "slow_phase_reached").touch()
        time.sleep(30)
        pytest.fail("worker must be stopped before the blocking operation ends")

    def hm_fetch(fetcher, directory):
        if blocked_phase == "download":
            with A2.partial_path(directory / "transactions_train.csv", fetcher.staging) as part:
                part.write_text("incomplete test download")
                block()
        return directory

    def audit(inputs, *, rees, scratch, chunksize=A2.CHUNKSIZE):
        if rees:
            return {"gate_passed": False}
        (scratch / "unfinished.sqlite").touch()
        block()

    A2.fetch_hm = hm_fetch
    A2.fetch_rees = lambda fetcher, directory: []
    A2.audit_transactions = audit
    A2.source_worker(args, *worker_args)


@pytest.mark.parametrize("blocked_phase", ["download", "audit"])
def test_timeout_continues_and_checkpoints_each_source(tmp_path, monkeypatch, blocked_phase):
    raw, output, scratch = (tmp_path / name for name in ("raw", "reports", "scratch"))
    scratch.mkdir()
    steam_fixture(raw / "steam_bundle")
    prior = {"dataset": "amazon_2018", "department": "Camera & Photo", "status": "ok",
             "complement_events": 123}
    A2.checkpoint(output, prior)
    monkeypatch.setenv("A2_TEST_BLOCKED_PHASE", blocked_phase)
    monkeypatch.setattr(A2, "source_worker", blocking_worker)
    assert A2.parse_args([]).per_source_timeout_sec == 2700
    code = A2.main(["--only", "steam_bundle,hm_fashion,rees46", "--skip-download", "--raw-dir", str(raw),
                    "--output-dir", str(output), "--scratch-dir", str(scratch),
                    "--per-source-timeout-sec", "4"])
    assert code == 0
    assert (output / "slow_phase_reached").is_file()
    saved_prior, steam, hm, rees = checkpoint_rows(output)
    assert saved_prior == prior
    assert steam["status"] == rees["status"] == "ok"
    assert hm["status"] == f"{blocked_phase}_failed"
    assert hm["error_code"] == "source_timeout"
    assert hm["download_status"] == ("download_failed" if blocked_phase == "download" else "skipped")
    assert list(scratch.iterdir()) == []
    assert not list(raw.rglob("*.part")) and not list(raw.rglob(".a2-source-*-parts"))


def test_only_merge_upserts_and_uses_current_sources_for_exit_code(tmp_path):
    raw, output = tmp_path / "raw", tmp_path / "reports"
    args = ["--skip-download", "--raw-dir", str(raw), "--output-dir", str(output)]

    def run_cli(*selection):
        # Exercise the real CLI and its production spawn target; no network.
        return subprocess.run([sys.executable, "-B", str(SCRIPT), *args, *selection],
                              capture_output=True, text=True, timeout=30).returncode

    steam_fixture(raw / "steam_bundle")
    assert run_cli("--only", "steam_bundle") == 0
    assert run_cli("--only", "hm_fashion") == 1  # No current success; prior Steam does not count.
    steam_fixture(raw / "steam_bundle", n_bundles=3)
    assert run_cli("--only", "steam_bundle", "--strict") == 0
    steam, hm = checkpoint_rows(output)
    assert steam["n_unique_bundles"] == 3
    assert hm["status"] == "download_failed"


def test_departments_names_and_keys_filter_only_amazon_units():
    default = A2.parse_args(["--only", "amazon_2018"])
    assert list(A2.source_units(default)) == [("amazon_2018", key) for key in A2.DEPARTMENTS]
    selected = A2.parse_args(["--only", "amazon_2018,steam_bundle,amazon_2023", "--departments",
                              " Camera & Photo , home_and_kitchen, Electronics "])
    assert list(A2.source_units(selected)) == [
        ("amazon_2018", "Electronics"), ("amazon_2018", "Home_and_Kitchen"), ("steam_bundle", None),
        ("amazon_2023", "Electronics"), ("amazon_2023", "Home_and_Kitchen"),
    ]
    for invalid in ("", "Camera & Photo,typo"):
        with pytest.raises(SystemExit) as exc:
            A2.parse_args(["--departments", invalid])
        assert exc.value.code == 2


def test_departments_parallel_cli_merge_preserves_unselected_rows(tmp_path):
    raw, output = tmp_path / "raw", tmp_path / "reports"
    amazon = raw / "amazon_2023"
    for key in ("Electronics", "Home_and_Kitchen"):
        amazon_fixture(amazon, 2023, cat=key)
    prior = {"dataset": "steam_bundle", "department": None, "status": "ok", "n_unique_bundles": 50}
    A2.checkpoint(output, prior)
    other = {"dataset": "amazon_2023", "department": "Tools & Home Improvement", "status": "ok",
             "complement_events": 321}
    A2.checkpoint(output, other)
    prev_camera = {"dataset": "amazon_2023", "department": "Camera & Photo", "status": "ok", "n_items": 99}
    A2.checkpoint(output, prev_camera)

    def run_cli(department):
        return subprocess.run(
            [sys.executable, "-B", str(SCRIPT), "--only", "amazon_2023", "--departments", department,
             "--strict", "--skip-download", "--raw-dir", str(raw), "--output-dir", str(output)],
            text=True, capture_output=True, timeout=45,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run_cli, ("Camera & Photo", "Home_and_Kitchen")))
    assert all(result.returncode == 0 and "1/1" in result.stdout for result in results)
    rows = {(row["dataset"], row["department"]): row for row in checkpoint_rows(output)}
    assert len(rows) == 4
    assert rows["steam_bundle", None] == prior
    assert rows["amazon_2023", "Tools & Home Improvement"] == other
    assert rows["amazon_2023", "Camera & Photo"]["n_items"] == 5
    assert rows["amazon_2023", "Home & Kitchen"]["status"] == "ok"
    report = json.loads((output / A2.REPORT_JSON).read_text())
    assert report["pooled_amazon"]["amazon_2023"]["complete"] is False


@pytest.mark.parametrize("year", [2018, 2023])
def test_missing_amazon_relation_edges_are_null_not_zero(tmp_path, year):
    meta, reviews = amazon_fixture(tmp_path, year)
    rows = list(A2.records(meta))
    for row in rows:
        row.pop("also_buy", None)
        row["also_view"] = ["unparseable item link"]
        row["bought_together"] = None
    rows[1]["bought_together"] = []
    json_lines(meta, rows)
    reviews.unlink()  # Unmeasurable relation events must not force a review sort.
    stats = A2.audit_amazon((meta, reviews), year, "Electronics", tmp_path)
    assert stats["relation_signal_available"] is False
    assert stats["n_test_events"] is None
    for metric in ("complement_events", "substitute_events", "other_events", "complement_gate_passed", "gate_passed"):
        assert stats[metric] is None
    assert stats["n_items"] == 5 and stats["structured_spec_coverage"] == 0.8
    assert stats["mixed_parent_rate"] == 0.2
    dataset = f"amazon_{year}"
    output = tmp_path / "reports"
    for department in A2.DEPARTMENTS.values():
        A2.checkpoint(output, {"dataset": dataset, "department": department,
                               "status": "ok", "download_status": "skipped", **stats})
    report = json.loads((output / A2.REPORT_JSON).read_text())
    pooled = report["pooled_amazon"][dataset]
    assert pooled["complete"] is True
    assert pooled["complement_signal_complete"] is False
    assert pooled["complement_events"] is pooled["complement_gate_passed"] is None
    with (output / "stage_a/dataset_audit_summary.csv").open() as stream:
        for row in csv.DictReader(stream):
            assert row["relation_signal_available"] == "False"
            assert row["complement_events"] == row["substitute_events"] == row["complement_gate_passed"] == ""


def test_parseable_relation_with_no_matching_holdout_is_measured_zero(tmp_path):
    meta, _ = amazon_fixture(tmp_path, 2023)
    reviews = csv_file(tmp_path / "unmatched.csv", ("user_id", "parent_asin", "timestamp"),
                       [("u", A, 1), ("u", E, 2)])
    stats = A2.audit_amazon((meta, reviews), 2023, "Electronics", tmp_path)
    assert stats["relation_signal_available"] and stats["complement_signal_available"]
    assert stats["complement_events"] == 0 and stats["complement_gate_passed"] is False
    assert stats["substitute_events"] is None


@pytest.mark.parametrize("free_bytes", [None, "unknown", 60 * 1024**3 - 1, 60 * 1024**3])
def test_sbatch_scratch_uses_node_local_only_above_floor(tmp_path, free_bytes):
    repo = tmp_path / "repo"
    scripts = repo / "scripts"
    scripts.mkdir(parents=True)
    (scripts / SCRIPT.name).touch()
    bin_path = repo / ".venv/bin"
    bin_path.mkdir(parents=True)
    python_stub = bin_path / "python"
    python_stub.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$SQLITE_TMPDIR" "$@"\n')
    python_stub.chmod(0o700)
    df_stub = bin_path / "df"
    df_stub.write_text('#!/usr/bin/env bash\n'
                       'if [[ -z "$A2_TEST_FREE_BYTES" ]]; then exit 1; fi\n'
                       'printf "Filesystem 1-blocks Used Available Capacity Mounted on\\n"\n'
                       'printf "fixture 100 1 %s 1%% /fixture\\n" "$A2_TEST_FREE_BYTES"\n')
    df_stub.chmod(0o700)
    node = tmp_path / "node scratch"
    node.mkdir()
    env = {**os.environ, "SLURM_JOB_ID": "synthetic", "SLURM_SUBMIT_DIR": str(repo),
           "SLURM_TMPDIR": str(node), "A2_TEST_FREE_BYTES": "" if free_bytes is None else str(free_bytes),
           "PATH": f"{bin_path}:{os.environ['PATH']}"}
    response = subprocess.run(["bash", str(BATCH)], env=env, capture_output=True, text=True, check=True)
    args = response.stdout.splitlines()
    expected = node if free_bytes == 60 * 1024**3 else repo / "data/raw/_audit_scratch"
    assert expected.is_dir()
    assert args[0] == args[args.index("--scratch-dir") + 1] == str(expected)
