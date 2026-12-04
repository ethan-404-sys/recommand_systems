#!/usr/bin/env python3
"""Stage A2: fetch and audit candidate domains; run real inputs on Slurm only."""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
import fcntl
from functools import lru_cache
import gzip
from html import unescape
from html.parser import HTMLParser
from itertools import groupby, islice
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import re
import shutil
import sqlite3
from statistics import median
import tempfile
import time
from urllib.parse import quote, urlsplit
import zipfile
import zlib

import pandas as pd
import pyarrow.parquet as pq
import requests


ROOT = Path(__file__).resolve().parents[1]
CHUNKSIZE = 500_000
BLOCK = 1024 * 1024
DATASETS = ("hm_fashion", "rees46", "steam_bundle", "amazon_2018", "amazon_2023")
DEPARTMENTS = {
    "Electronics": "Camera & Photo",
    "Cell_Phones_and_Accessories": "Cell Phones & Accessories",
    "Tools_and_Home_Improvement": "Tools & Home Improvement",
    "Home_and_Kitchen": "Home & Kitchen",
}
KAGGLE = "https://www.kaggle.com/api/v1"
HM = "h-and-m-personalized-fashion-recommendations"
HM_PARQUET_DATASET = "derrickmwiti/hm-personalized-fashion-recommendations"
REE = "mkechinov/ecommerce-behavior-data-from-multi-category-store"
UCSD = "https://mcauleylab.ucsd.edu/public_datasets/data"
HF = "https://huggingface.co"
HF_REPO = "/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/"
HM_ACTION = "Accept H&M competition rules on Kaggle website or place CSVs in data/raw/hm_fashion/"
HM_FILES = {
    "transactions_train.csv": ("customer_id", "t_dat", "article_id", "price"),
    "articles.csv": ("article_id", "product_type_no", "garment_group_no", "prod_name", "detail_desc"),
    "customers.csv": ("customer_id",),
}
HM_PARQUET_FILES = {name.replace(".csv", ".parquet"): columns for name, columns in HM_FILES.items()}
REES_FILES = ("2019-Oct.csv", "2019-Nov.csv")
REES_COLS = ("event_type", "user_id", "user_session", "event_time", "product_id",
             "category_code", "brand", "price")
STEAM_CORE = ("bundle_data.json.gz", "steam_games.json.gz")
STEAM_AUX = ("australian_user_reviews.json.gz", "australian_users_items.json.gz")
MISSING = {"", "none", "null", "nan", "n/a", "na", "unknown", "-", "not applicable"}
SPEC_MIN, MIX_MAX, COMPLEMENT_MIN = 0.40, 0.30, 2_000
REPORT_JSON = "dataset_audit_20261201.json"


# Errors cross the reporting boundary as allowlisted codes, never remote text,
# exception messages, headers, URLs, credential paths, or response bodies.
ERRORS = {
    "http_error": "HTTP request failed",
    "timeout": "HTTP request timed out",
    "source_timeout": "Source exceeded its total download and audit wall-clock budget",
    "connection_error": "HTTP transport failed",
    "truncated": "Response length did not match Content-Length",
    "oversized": "File exceeds the configured size cap",
    "invalid_file": "File is empty, corrupt, or does not match the expected schema",
    "missing_file": "Required local input is missing",
    "missing_token": "Kaggle Bearer token unavailable",
    "invalid_token": "Configured credential file or value is unreadable or invalid",
    "archive_member": "Archive does not contain exactly one copy of the requested file",
    "io_error": "Local file or storage operation failed",
    "malformed_record": "Input contains a malformed data record",
    "empty_domain": "No usable records in the requested domain",
    "audit_error": "Unexpected audit failure; exception text withheld",
    "download_error": "Unexpected download failure; exception text withheld",
}


class AuditError(Exception):
    def __init__(self, code, http_status=None, *, line=None):
        super().__init__(ERRORS[code])
        self.code = code
        self.http_status = http_status if type(http_status) is int and 100 <= http_status <= 599 else None
        self.line = line

    def fields(self):
        return {"error_code": self.code, "error_summary": ERRORS[self.code],
                "http_status": self.http_status, **({"line": self.line} if self.line else {})}


def safe_error(exc, stage):
    if isinstance(exc, AuditError):
        return exc
    if isinstance(exc, requests.HTTPError):
        return AuditError("http_error", getattr(exc.response, "status_code", None))
    if isinstance(exc, requests.Timeout):
        return AuditError("timeout")
    if isinstance(exc, requests.RequestException):
        return AuditError("connection_error")
    if isinstance(exc, (EOFError, gzip.BadGzipFile, zlib.error, zipfile.BadZipFile)):
        return AuditError("invalid_file")
    if isinstance(exc, (UnicodeError, csv.Error, ValueError, pd.errors.ParserError)):
        return AuditError("malformed_record")
    if isinstance(exc, (OSError, sqlite3.Error)):
        return AuditError("io_error")
    return AuditError("download_error" if stage == "download" else "audit_error")


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def values(value):
    if isinstance(value, (list, tuple)):
        for entry in value:
            yield from values(entry)
    elif isinstance(value, (str, int, float)) and not isinstance(value, bool):
        cleaned = unescape(str(value)).strip()
        if cleaned.casefold() not in MISSING:
            yield cleaned


def present(*fields):
    return any(next(values(field), None) is not None for field in fields)


def price_present(value):
    price = next(values(value), "").casefold()
    if price in {"free", "free to play", "free to use"}:
        return True
    price = price.removeprefix("$").replace(",", "").strip()
    try:
        return math.isfinite(float(price)) and float(price) >= 0
    except ValueError:
        return bool(re.fullmatch(r"\d+(?:\.\d+)?\s*[-–]\s*\$?\d+(?:\.\d+)?", price))


def identifier(value):
    if not isinstance(value, (str, int)) or isinstance(value, bool):
        return ""
    return next(values(value), "")


def decode_record(line, literal=False):
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        if not literal:
            raise
        record = ast.literal_eval(line)
    if not isinstance(record, dict):
        raise ValueError("expected an object")
    return record


def open_text(path, compressed=None):
    if compressed is None:
        compressed = path.name.endswith(".gz")
    if compressed:
        return gzip.open(path, "rt", encoding="utf-8-sig", newline="")
    return path.open(encoding="utf-8-sig", newline="")


def records(path, *, literal=False):
    with open_text(path) as stream:
        for line_no, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield decode_record(line, literal)
                except (ValueError, SyntaxError, RecursionError):
                    raise AuditError("malformed_record", line=line_no) from None


def validate(path, kind, cap, columns=(), *, literal=False, complete=True):
    """Check format and, for gzip, checksum/EOF before reuse or publication."""
    size = path.stat().st_size
    if size > cap:
        raise AuditError("oversized")
    if not size:
        raise AuditError("invalid_file")
    if kind == "zip":
        with zipfile.ZipFile(path) as archive:
            if not archive.infolist():
                raise AuditError("invalid_file")
        return
    if kind == "parquet":
        with pq.ParquetFile(path) as parquet:
            if not parquet.metadata.num_rows or not set(columns).issubset(parquet.schema_arrow.names):
                raise AuditError("invalid_file")
        return
    compressed = kind.endswith(".gz")
    with open_text(path, compressed) as stream:
        if kind.startswith("csv"):
            header = next(csv.reader(stream), [])
            if not set(columns).issubset(header) or not next(csv.reader(stream), []):
                raise AuditError("invalid_file")
        else:
            line = next((line for line in stream if line.strip()), "")
            decode_record(line, literal)
    if compressed and complete:
        with gzip.open(path, "rb") as stream:
            while stream.read(BLOCK):
                pass


@contextmanager
def partial_path(dest, staging=None):
    staging = dest.parent if staging is None else staging
    staging.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=staging, prefix=f".{dest.name}.",
                                     suffix=".part", delete=False) as stream:
        part = Path(stream.name)
    try:
        yield part
    finally:
        part.unlink(missing_ok=True)


def copy_capped(blocks, path, cap):
    total = 0
    with path.open("wb") as stream:
        for block in blocks:
            total += len(block)
            if total > cap:
                raise AuditError("oversized")
            stream.write(block)
    return total


BAD_FORMAT = (ValueError, SyntaxError, EOFError, csv.Error, zipfile.BadZipFile, zlib.error,
              gzip.BadGzipFile, RecursionError)


class Fetcher:
    """Owns attempt receipts; third-party mirrors never receive Bearer tokens."""

    def __init__(self, args, staging=None):
        self.args = args
        self.staging = staging
        self.cap = int(args.max_gb_per_file * 1_000_000_000)
        self.attempts = []
        self.session = requests.Session()
        self.session.trust_env = False

    def close(self):
        self.session.close()

    def token(self, provider):
        path = getattr(self.args, f"{provider}_token_path")
        env_names = ("KAGGLE_API_TOKEN", "KAGGLE_TOKEN") if provider == "kaggle" else ("HF_TOKEN",)
        if path:
            try:
                token = Path(path).read_text(encoding="utf-8").strip()
            except (OSError, UnicodeError):
                if provider == "hf" and not Path(path).exists():
                    return None  # Public Hugging Face assets do not require credentials.
                raise AuditError("invalid_token") from None
        else:
            token = next((os.environ[key].strip() for key in env_names if os.environ.get(key)), "")
        if token and not re.fullmatch(r"[!-~]+", token):
            raise AuditError("invalid_token")
        if not token and provider == "kaggle":
            raise AuditError("missing_token")
        return token or None

    def local(self, dest, kind, columns=(), *, literal=False):
        if not dest.is_file():
            if self.args.skip_download:
                self.attempts.append({"file": dest.name, "source": "local", "status": "missing",
                                      **AuditError("missing_file").fields()})
            return False
        try:
            validate(dest, kind, self.cap, columns, literal=literal,
                     complete=not self.args.skip_download)
        except (AuditError, *BAD_FORMAT) as exc:
            err = exc if isinstance(exc, AuditError) else AuditError("invalid_file")
            self.attempts.append({"file": dest.name, "source": "local", "status": "invalid",
                                  **err.fields()})
            if self.args.skip_download:
                raise err from None
            return False
        self.attempts.append({"file": dest.name, "source": "local", "status": "reused"})
        return True

    def download(self, dest, kind, source, url, columns=(), *, provider=None,
                 literal=False, allow_zip=False):
        """Four attempts total (initial + three retries), transient errors only."""
        for attempt in range(1, 5):
            try:
                token = self.token(provider) if provider else None
                headers = {"Accept-Encoding": "identity", "User-Agent": "slate-basket-downloader/1.0"}
                if token:
                    headers["Authorization"] = f"Bearer {token}"
                with partial_path(dest, self.staging) as part:
                    # Reuse connections, not cookies from earlier attempts or sources.
                    cookies = getattr(self.session, "cookies", None)
                    if cookies is not None and hasattr(cookies, "clear"):
                        cookies.clear()
                    with self.session.get(url, headers=headers, stream=True,
                                          timeout=self.args.timeout) as response:
                        if response.status_code != 200:
                            raise AuditError("http_error", response.status_code)
                        length = response.headers.get("Content-Length", "")
                        expected = int(length) if length.isascii() and length.isdecimal() else None
                        if expected is not None and expected > self.cap:
                            raise AuditError("oversized")
                        total = copy_capped(response.iter_content(BLOCK), part, self.cap)
                        if (expected is not None and not response.headers.get("Content-Encoding")
                                and total != expected):
                            raise AuditError("truncated")
                    if allow_zip and zipfile.is_zipfile(part):
                        extract_archive_member(part, dest, self.cap, kind, columns, staging=self.staging)
                    else:
                        validate(part, kind, self.cap, columns, literal=literal)
                        part.replace(dest)
                self.attempts.append({"file": dest.name, "source": source, "status": "downloaded",
                                      "http_status": 200, "attempt": attempt})
                return dest
            except Exception as exc:
                error = AuditError("invalid_file") if isinstance(exc, BAD_FORMAT) else safe_error(exc, "download")
            self.attempts.append({"file": dest.name, "source": source, "status": "failed",
                                  "attempt": attempt, **error.fields()})
            transient = (
                error.code in {"timeout", "connection_error", "truncated", "invalid_file"}
                or error.http_status in {408, 425, 429}
                or (error.http_status is not None and 500 <= error.http_status <= 599)
            )
            if attempt == 4 or not transient:
                raise error from None
            time.sleep(2 ** (attempt - 1))

    def choose(self, candidates, columns=(), *, literal=False):
        checked, local_error = set(), None
        for dest, kind, _, _, _ in candidates:
            if dest in checked:
                continue
            checked.add(dest)
            try:
                if self.local(dest, kind, columns, literal=literal):
                    return dest
            except AuditError as exc:
                local_error = exc
        if self.args.skip_download:
            raise (local_error or AuditError("missing_file")) from None
        for dest, kind, source, url, provider in candidates:
            try:
                return self.download(dest, kind, source, url, columns, provider=provider, literal=literal)
            except AuditError as exc:
                error = exc
        raise error from None


def extract_archive_member(archive_path, dest, cap, kind, columns, *, staging=None):
    """Read only the requested member, never write paths from a zip file."""
    with zipfile.ZipFile(archive_path) as archive:
        members = [entry for entry in archive.infolist()
                   if not entry.is_dir() and entry.filename.rsplit("/", 1)[-1] == dest.name]
        if len(members) != 1:
            raise AuditError("archive_member")
        if members[0].file_size > cap:
            raise AuditError("oversized")
        with partial_path(dest, staging) as part, archive.open(members[0]) as member:
            copy_capped(iter(lambda: member.read(BLOCK), b""), part, cap)
            validate(part, kind, cap, columns)
            part.replace(dest)


def fetch_hm(fetcher, directory):
    local_error = None

    def local_files(files, kind):
        nonlocal local_error
        found = set()
        for name, columns in files.items():
            try:
                if fetcher.local(directory / name, kind, columns):
                    found.add(name)
            except AuditError as exc:
                local_error = exc
        return found

    def complete(files, kind, found, source, base):
        return tuple(directory / name if name in found else
                     fetcher.download(directory / name, kind, source, f"{base}/{quote(name)}",
                                      columns, provider="kaggle", allow_zip=True)
                     for name, columns in files.items())

    csv_found = local_files(HM_FILES, "csv")
    if len(csv_found) == len(HM_FILES):
        return tuple(directory / name for name in HM_FILES)
    parquet_found = local_files(HM_PARQUET_FILES, "parquet")
    if len(parquet_found) == len(HM_PARQUET_FILES):
        return tuple(directory / name for name in HM_PARQUET_FILES)
    if fetcher.args.skip_download:
        raise (local_error or AuditError("missing_file")) from None
    try:
        return complete(HM_FILES, "csv", csv_found, "kaggle_competition",
                        f"{KAGGLE}/competitions/data/download/{HM}")
    except AuditError as exc:
        if exc.http_status not in {403, 404, 410}:
            raise
    # Use a complete set from one source/format, never join a partial mix.
    # Keep the competition failure and the public dataset provenance in receipts.
    return complete(HM_PARQUET_FILES, "parquet", parquet_found, "kaggle_hm_parquet",
                    f"{KAGGLE}/datasets/download/{HM_PARQUET_DATASET}")


def fetch_rees(fetcher, directory):
    months = [directory / name for name in REES_FILES]
    resolved = [path for path in months if fetcher.local(path, "csv", REES_COLS)]
    if len(resolved) == len(months):
        return resolved
    archive = directory / "rees46.zip"
    has_archive = fetcher.local(archive, "zip")
    errors = []
    for path in months:
        if path in resolved:
            continue
        if not has_archive and not fetcher.args.skip_download:
            try:
                fetcher.download(path, "csv", "kaggle_dataset", f"{KAGGLE}/datasets/download/{REE}/{path.name}",
                                 REES_COLS, provider="kaggle", allow_zip=True)
                resolved.append(path)
                continue
            except AuditError as exc:
                if exc.code in {"missing_token", "invalid_token"} or exc.http_status in {401, 403}:
                    raise
        if not has_archive and not fetcher.args.skip_download:
            fetcher.download(archive, "zip", "kaggle_dataset_archive",
                             f"{KAGGLE}/datasets/download/{REE}", provider="kaggle")
            has_archive = True
        if has_archive:
            try:
                extract_archive_member(archive, path, fetcher.cap, "csv", REES_COLS, staging=fetcher.staging)
            except (AuditError, *BAD_FORMAT) as exc:
                err = exc if isinstance(exc, AuditError) else AuditError("invalid_file")
                fetcher.attempts.append({"file": path.name, "source": "archive", "status": "failed",
                                         **err.fields()})
                errors.append(err)
            else:
                fetcher.attempts.append({"file": path.name, "source": "archive", "status": "extracted"})
                resolved.append(path)
    if errors:
        raise errors[-1]
    if not resolved:
        raise AuditError("missing_file")
    return [path for path in months if path in resolved]


def fetch_steam(fetcher, directory):
    def candidate(name):
        return directory / name, "json.gz", "ucsd_steam", f"{UCSD}/steam/{name}", None

    for name in STEAM_CORE:
        fetcher.choose([candidate(name)], literal=True)
    if not fetcher.args.skip_download or any((directory / name).exists() for name in STEAM_AUX):
        fetcher.choose([candidate(name) for name in STEAM_AUX], literal=True)
    return directory


def fetch_amazon(fetcher, directory, year, cat):
    if year == 2018:
        base = f"{UCSD}/amazon_v2"
        meta_name, review_name = f"meta_{cat}.json.gz", f"{cat}_5.json.gz"
        return (
            fetcher.choose([(directory / meta_name, "json.gz", "ucsd_amazon_2018",
                             f"{base}/metaFiles2/{meta_name}", None)]),
            fetcher.choose([(directory / review_name, "json.gz", "ucsd_amazon_2018",
                             f"{base}/categoryFilesSmall/{review_name}", None)]),
        )

    def candidates(folder, compressed, kind):
        plain = compressed.removesuffix(".gz")
        mirror = fetcher.args.hf_endpoint
        official = (HF, "huggingface", "hf")
        endpoints = [(mirror, "hf_mirror", None), official] if mirror != HF else [official]
        plain_candidates = [(directory / plain, kind, label,
                             f"{endpoint}{HF_REPO}{folder}/{plain}", provider)
                            for endpoint, label, provider in endpoints]
        if kind == "json":
            yield from plain_candidates
        for endpoint, label, provider in endpoints:
            yield (directory / compressed, kind + ".gz", label,
                   f"{endpoint}{HF_REPO}{folder}/{compressed}", provider)
        yield (directory / compressed, kind + ".gz", "ucsd_amazon_2023",
               f"{UCSD}/amazon_2023/{folder}/{compressed}", None)
        if kind == "csv":
            yield from plain_candidates

    return (
        fetcher.choose(list(candidates("raw/meta_categories", f"meta_{cat}.jsonl.gz", "json"))),
        fetcher.choose(list(candidates("benchmark/5core/rating_only", f"{cat}.csv.gz", "csv")),
                       ("user_id", "parent_asin", "timestamp")),
    )


@contextmanager
def disk_index(scratch=None):
    """Disposable on-disk staging/sorting; no dataset-sized Python row lists."""
    with tempfile.TemporaryDirectory(prefix="stage-a2-", dir=scratch) as work:
        db = sqlite3.connect(Path(work) / "audit.sqlite")
        try:
            db.executescript("""
                PRAGMA journal_mode = OFF;
                PRAGMA synchronous = OFF;
                PRAGMA temp_store = FILE;
                PRAGMA cache_size = -65536;
            """)
            yield db
        finally:
            db.close()


def chunks(path, columns, chunksize):
    if path.suffix == ".parquet":
        with pq.ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(batch_size=chunksize, columns=list(columns), use_threads=False):
                yield batch.to_pandas(types_mapper=pd.ArrowDtype)
    else:
        yield from pd.read_csv(path, usecols=list(columns), dtype=str, keep_default_na=False,
                               chunksize=chunksize)


def hm_local_inputs(directory):
    for files in (HM_FILES, HM_PARQUET_FILES):
        paths = tuple(directory / name for name in files)
        if all(path.is_file() for path in paths):
            return paths
    raise AuditError("missing_file")


def hm_article_id(value):
    # Parquet conversion may drop the leading zero or store an integral
    # numeric ID. Normalize both transaction and article IDs before joining.
    if isinstance(value, float) and math.isfinite(value) and value.is_integer() and 0 <= value < 2**53:
        value = int(value)
    item = identifier(value)
    return (item.lstrip("0") or "0") if item.isascii() and item.isdecimal() else item


def audit_hm(inputs, *, scratch=None, chunksize=CHUNKSIZE):
    return audit_transactions(inputs, rees=False, scratch=scratch, chunksize=chunksize)


def basket_stats(db):
    sizes = Counter()
    n_users = n_baskets = repeats = focal_items = 0
    sorted_purchases = db.execute("""
        SELECT uid, basket, item, max(stamp) FROM purchase
        GROUP BY uid, basket, item ORDER BY uid, basket, item
    """)
    for _, history in groupby(sorted_purchases, key=lambda row: row[0]):
        n_users += 1
        n_user_baskets = 0
        focal_order, focal = ("", ""), set()
        prior_items = set()
        for session, rows in groupby(history, key=lambda row: row[1]):
            n_user_baskets += 1
            items, end = set(), ""
            for _, _, item, stamp in rows:
                items.add(item)
                end = max(end, stamp)
            if (end, session) > focal_order:
                prior_items.update(focal)
                focal_order, focal = (end, session), items
            else:
                prior_items.update(items)
        n_baskets += n_user_baskets
        if n_user_baskets >= 3 and len(focal) >= 4:
            size = len(focal)
            sizes[size] += 1
            focal_items += size
            repeats += len(focal & prior_items)
    eligible = sum(sizes.values())
    central = sorted({(eligible - 1) // 2, eligible // 2})
    middle = []
    cumulative = 0
    for size, count in sorted(sizes.items()):
        middle.extend(size for rank in central if cumulative <= rank < cumulative + count)
        cumulative += count
    return {
        "n_users": n_users, "n_baskets": n_baskets, "n_eligible_users": eligible,
        "n_eligible_baskets": eligible, "median_focal_basket_size": median(middle) if middle else None,
        "repeat_item_rate_in_focal": ratio(repeats, focal_items),
        "n_focal_items": focal_items, "n_repeat_focal_items": repeats,
        "focal_definition": "One last basket per user with >=3 baskets and >=4 unique final items; "
                            "session ties use lexical session ID; repeat denominator is focal items.",
    }


def audit_transactions(inputs, *, rees, scratch=None, chunksize=CHUNKSIZE):
    if not rees and isinstance(inputs, Path):
        inputs = hm_local_inputs(inputs)
    paths = inputs if rees else inputs[:1]
    n_raw = n_purchase = n_price = 0
    n_missing_basket_key = n_bad_time = n_grouped = 0
    catalog = set()
    category_items, brand_items, text_items = set(), set(), set()
    with disk_index(scratch) as db:
        db.execute("CREATE TABLE purchase(uid TEXT, basket TEXT, item TEXT, stamp TEXT)")
        for path in paths:
            columns = REES_COLS if rees else HM_FILES["transactions_train.csv"]
            for frame in chunks(path, columns, chunksize):
                n_raw += len(frame)
                if rees:
                    frame = frame.loc[frame["event_type"].eq("purchase")]
                    keep = ["user_id", "user_session", "product_id", "event_time",
                            "category_code", "brand", "price"]
                    stamp_column = "event_time"
                else:
                    keep = ["customer_id", "basket_date", "article_id", "t_dat", "price"]
                    stamp_column = "t_dat"
                stamp = frame[stamp_column]
                fmt = "%Y-%m-%d %H:%M:%S UTC" if rees else "%Y-%m-%d"
                check = pd.to_datetime(stamp, format=fmt, errors="coerce", utc=True)
                bad = check.isna()
                if bad.any():
                    if not rees:
                        raise AuditError("malformed_record")
                    # Keep missing/invalid purchase rows in the raw denominators,
                    # but never invent a session or timestamp for their baskets.
                    check.loc[bad] = pd.to_datetime(stamp[bad], format="mixed", errors="coerce", utc=True)
                # Normalized strings sort chronologically, including across CSVs/chunks.
                frame = frame.assign(**{stamp_column: check.dt.strftime("%Y-%m-%d %H:%M:%S.%f").fillna("")})
                if not rees:
                    frame = frame.assign(basket_date=check.dt.strftime("%Y-%m-%d"))

                def purchases():
                    nonlocal n_price, n_purchase, n_grouped, n_missing_basket_key, n_bad_time
                    for uid, basket, item, stamp, *meta, price in frame[keep].itertuples(index=False, name=None):
                        n_purchase += 1
                        n_price += price_present(price)
                        if rees:
                            usable = identifier(uid) and identifier(basket) and identifier(item)
                        else:
                            uid, basket, item = identifier(uid), identifier(basket), hm_article_id(item)
                            usable = uid and basket and item
                        if not usable:
                            if not rees:
                                raise AuditError("malformed_record")
                            n_missing_basket_key += 1
                            continue
                        if not stamp:
                            n_bad_time += 1
                            continue
                        n_grouped += 1
                        catalog.add(item)
                        if rees:
                            category, brand = meta
                            if present(category):
                                category_items.add(item)
                            if present(brand):
                                brand_items.add(item)
                        yield uid, basket, item, stamp

                db.executemany("INSERT INTO purchase VALUES (?,?,?,?)", purchases())
            db.commit()
        if not n_grouped:
            raise AuditError("empty_domain")
        summary = basket_stats(db)
    if not rees:
        columns = HM_FILES["articles.csv"]
        for frame in chunks(inputs[1], columns, chunksize):
            for article, product_type, garment_group, name, description in frame[list(columns)].itertuples(
                    index=False, name=None):
                item = hm_article_id(article)
                if item in catalog:
                    if present(product_type, garment_group):
                        category_items.add(item)
                    if present(name, description):
                        text_items.add(item)
    n_items = len(catalog)
    category = ratio(len(category_items), n_items)
    text = ratio(len(text_items), n_items)
    summary.update(
        n_raw_rows=n_raw, n_items=n_items, native_category_coverage=category,
        price_coverage=ratio(n_price, n_purchase), input_files=[path.name for path in paths],
        coverage_denominator="Distinct basket-linked purchased items for item metadata; purchase rows for price.",
        gate_passed=(summary["n_eligible_users"] >= 5000 and category >= 0.50) if rees else
                    (summary["n_eligible_users"] >= 10000 and category >= 0.95 and text >= 0.95),
    )
    if rees:
        summary.update(n_purchase_rows=n_purchase, brand_coverage=ratio(len(brand_items), n_items),
                       n_purchase_rows_in_baskets=n_grouped,
                       n_purchase_rows_missing_basket_key=n_missing_basket_key,
                       n_purchase_rows_invalid_timestamp=n_bad_time,
                       n_months=len(paths), full_requested_period=len(paths) == len(REES_FILES))
    else:
        summary.update(text_coverage=text, input_files=[path.name for path in inputs],
                       input_format=paths[0].suffix.removeprefix("."))
    return summary


def genres(*fields):
    return {genre.strip().casefold() for field in fields for entry in values(field)
            for genre in entry.split(",") if genre.strip().casefold() not in MISSING}


def steam_id(value):
    if isinstance(value, dict):
        # Only recognized ID fields are useful; disagreeing IDs are ambiguous.
        candidates = {steam_id(value[key]) for key in ("id", "item_id", "app_id", "bundle_id")
                      if key in value and not isinstance(value[key], dict)} - {""}
        return next(iter(candidates)) if len(candidates) == 1 else ""
    if isinstance(value, float) and 0 <= value < 2**53 and value.is_integer():
        value = int(value)
    raw = identifier(value)
    return (raw.lstrip("0") or "0") if re.fullmatch(r"[0-9]+", raw) else ""


def audit_steam(directory):
    bundles = defaultdict(set)
    bundle_names = {}
    item_genres = defaultdict(set)
    priced, publishers = set(), {}
    detail = Counter(n_bundle_rows=0, n_bundle_rows_missing_id=0, n_bundle_rows_invalid_items=0,
                     n_bundle_member_rows=0, n_bundle_members_missing_item_id=0,
                     n_game_rows_missing_id=0)
    for row in records(directory / STEAM_CORE[0], literal=True):
        detail["n_bundle_rows"] += 1
        bundle = steam_id(row.get("bundle_id"))
        if not bundle:
            detail["n_bundle_rows_missing_id"] += 1
            continue
        bundle_names[bundle] = identifier(row.get("bundle_name"))
        members = row.get("items")
        if not isinstance(members, list):
            detail["n_bundle_rows_invalid_items"] += 1
            continue
        for member in members:
            detail["n_bundle_member_rows"] += 1
            if not isinstance(member, dict) or not (item := steam_id(member.get("item_id"))):
                # Real UCSD records can have both a blank ID and a bare /app/
                # URL. Do not invent identities from names, prices, or genres.
                detail["n_bundle_members_missing_item_id"] += 1
                continue
            bundles[bundle].add(item)
            item_genres[item].update(genres(member.get("genre"), member.get("genres")))
            if price_present(member.get("discounted_price")) or price_present(member.get("price")):
                priced.add(item)
    catalog = set(item_genres)
    for row in records(directory / STEAM_CORE[1], literal=True):
        item = steam_id(row.get("id")) or steam_id(row.get("item_id"))
        if not item:
            detail["n_game_rows_missing_id"] += 1
            continue
        if item in catalog:
            item_genres[item].update(genres(row.get("genres"), row.get("genre")))
            if price_present(row.get("price")):
                priced.add(item)
            # developer is not a proxy for publisher.
            if publisher := identifier(row.get("publisher")):
                publishers[item] = publisher.casefold()
    if not bundles:
        raise AuditError("empty_domain")
    sizes = [len(items) for items in bundles.values()]
    n_member_sets = len({frozenset(items) for items in bundles.values()})
    n_with_genres = sum(bool(labels) for labels in item_genres.values())
    top_count = max(Counter(publishers.values()).values(), default=0)
    named_bundles = Counter(name.casefold() for key, name in bundle_names.items()
                            if key in bundles and name)
    return {
        "role": "external_curated_bundle_control", **detail, "n_unique_bundles": len(sizes),
        "n_unique_member_sets": n_member_sets,
        "n_unique_bundle_items": len(catalog), "median_bundle_size": median(sizes),
        "pct_bundles_ge_4_items": 100 * ratio(sum(size >= 4 for size in sizes), len(sizes)),
        "n_empty_bundles": len(bundle_names) - len(bundles),
        "n_items_with_genres": n_with_genres, "genre_coverage": ratio(n_with_genres, len(catalog)),
        "multi_label_genre_coverage": ratio(sum(len(labels) >= 2 for labels in item_genres.values()), len(catalog)),
        "mean_genres_per_item": ratio(sum(map(len, item_genres.values())), len(catalog)),
        "price_coverage": ratio(len(priced), len(catalog)),
        "publisher_coverage": ratio(len(publishers), len(catalog)),
        "top_publisher_share_of_known_items": ratio(top_count, len(publishers)),
        "top_exact_bundle_name_count": max(named_bundles.values(), default=0),
        "publisher_or_series_concentration_note": "Publisher shares use only explicit publisher labels "
        "for unique bundle products. Exact repeated names are descriptive, not inferred series; "
        "Duplicate bundle IDs beyond the first occurrence of each nonempty identified member set: "
        f"{len(sizes) - n_member_sets}. Keep identical member sets together in Stage E splits. "
        "Bundles are curated, not sequential checkout baskets.",
        "gate_passed": len(sizes) >= 300,
    }


# Dimensions are shared by two independent input paths. The text extractor
# receives only title/bullets/description, never structured keys or labels.
INTERFACE_RULES = {
    "device": (r"compatib.*(?:devices?|models?|phones?)|(?:device|phone) models?|supported models?",
               r"\b(?:iphone\s*(?:se|x[rs]?|\d{1,2})(?:\s*(?:pro\s*max|pro|plus|mini|max))?"
               r"|galaxy\s*(?:[san]\s*\d{1,2}|note\s*\d{1,2}|z\s*(?:fold|flip)\s*\d)"
               r"(?:\s*(?:ultra|plus|fe))?|pixel\s*\d{1,2}(?:\s*(?:pro|a|xl))?)\b"),
    "mount": (r"(?:lens|camera) mount(?: type)?|mount(?:ing)? type",
              r"\b(?:canon\s*(?:ef[\s-]*s|ef[\s-]*m|ef|rf[\s-]*s|rf)|nikon\s*[fz]"
              r"|sony\s*[ea]|fuji(?:film)?\s*[xg]|leica\s*[lm]|micro\s*four\s*thirds)"
              r"(?:[ -]+mount)?\b|\b(?:ef[\s-]*[sm]|ef|rf[\s-]*s|rf|[efzxl])[- ]+mount\b"),
    "filter": (r"(?:lens )?filter (?:thread(?: size| diameter)?|size|diameter)",
               r"\b(?:\d{2,3}\s*mm(?=\s+(?:lens\s+)?(?:filter|thread))"
               r"|(?:filter(?: thread)?|thread size)[: ]+\d{2,3}\s*mm)\b"),
    "battery": (r"batter(?:y|ies)(?: (?:type|model|size|number|platform))?"
                r"|battery model number|battery cell composition",
                r"\b(?:lp[- ]?e\d{1,2}[a-z]?|np[- ]?f[a-z]?\d{2,4}|en[- ]?el\d{1,2}[a-z]?"
                r"|cr\d{3,4}|18650|21700|aaa|aa)\b"),
    "platform": (r"(?:battery|power tool|tool) platform",
                 r"\b(?:m12|m18|one\+|flexvolt|powerstack|lxt|xgt|power x.change)(?!\w)"),
    "connector": (r"(?:connector|connection|port)(?: type)?|hardware interface|"
                  r"connectivity(?: technology)?|(?:wireless|usb) standard",
                  r"\b(?:usb[ -]*(?:type[ -]*)?[ac]|micro[ -]*usb|mini[ -]*usb|lightning|"
                  r"micro[ -]*hdmi|mini[ -]*hdmi|hdmi|wi[ -]*fi\s*[4567](?:e)?"
                  r"|bluetooth(?:\s*\d(?:\.\d)?)?)\b"),
    "voltage": (r"(?:rated |input |output |battery )?voltage", r"\b\d{1,3}(?:\.\d+)?\s*(?:v|volts?)\b"),
    "shank": (r"(?:drill bit |bit )?shank(?: (?:type|size|diameter))?",
              r"\b(?:sds[ -]*(?:plus|max)|hex shank|round shank|\d+/\d+(?=[ -]+(?:in(?:ch)?[ -]+)?shank))\b"),
    "blade": (r"(?:saw )?blade (?:size|diameter|arbor(?: size)?)",
              r'\b\d+(?:[- ]\d+/\d+|\.\d+)?(?=[ -]*(?:["″]|in(?:ch)?\b)[ -]+(?:saw[ -]+)?blade)'),
    "memory": (r"(?:memory|storage|flash memory) (?:card(?: type)?|type|format)",
               r"\b(?:micro[ -]*sd(?:hc|xc)?|sdhc|sdxc|compactflash|cfexpress(?:\s+type\s+[ab])?|xqd)\b"),
    "product_model": (r"(?:item |product )?model(?: number| name)?", r"(?!)"),
}
KEYS = [(name, re.compile(key, re.I)) for name, (key, _) in INTERFACE_RULES.items()]
TEXT_PATTERNS = {name: re.compile(pattern, re.I) for name, (_, pattern) in INTERFACE_RULES.items()
                 if name != "product_model"}
STRUCTURED_PATTERNS = {
    **TEXT_PATTERNS,
    "filter": re.compile(r"\b\d{2,3}\s*mm\b", re.I),
}
NON_INTERFACE_VALUES = {"yes", "no", "true", "false", "included", "not included", "required", "not required"}
GENERIC_MOUNT_VALUES = {
    "wall", "wall mount", "ceiling", "deck", "tabletop", "door", "floor", "freestanding", "surface",
    "flush", "recessed", "under cabinet", "countertop", "pedestal", "clamp", "clip", "adhesive", "magnetic",
}


class SpecTable(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.cells = None
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.cells = []
            self.cell = None
        elif tag in {"td", "th"} and self.cells is not None:
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data.strip())

    def handle_endtag(self, tag):
        if tag in {"td", "th"} and self.cell is not None:
            self.cells.append(" ".join(filter(None, self.cell)))
            self.cell = None
        elif tag == "tr" and self.cells is not None:
            if len(self.cells) >= 2:
                self.rows.append((self.cells[0], self.cells[1:]))
            self.cells = None
            self.cell = None


def structured_pairs(field):
    if isinstance(field, dict):
        yield from field.items()
    elif isinstance(field, str) and field.strip():
        if field.lstrip().startswith("{"):
            try:
                obj = decode_record(field, literal=True)
            except (ValueError, SyntaxError, RecursionError):
                return
            yield from obj.items()
        elif "<tr" in field.lower():
            table = SpecTable()
            table.feed(field)
            yield from table.rows


def normalize_interface(dim, value):
    key = value.casefold().strip()
    if dim == "mount":
        key = re.sub(r"[- ]+mount$", "", key)
        key = re.sub(r"^(?:canon|nikon|sony|fuji(?:film)?|leica)\s+(?=(?:ef|rf))", "", key)
        key = {"e": "sony e", "f": "nikon f", "z": "nikon z", "x": "fujifilm x",
               "fuji x": "fujifilm x", "l": "leica l"}.get(key, key)
    elif dim == "filter":
        key = re.search(r"\d{2,3}\s*mm", key)[0] if re.search(r"\d{2,3}\s*mm", key) else key
    elif dim == "voltage":
        key = re.sub(r"volts?$", "v", key)
    elif dim == "connector":
        key = re.sub(r"usb[ -]*type", "usb", key)
    elif dim == "shank":
        key = re.sub(r"[ -]+shank$", "", key)
    return re.sub(r"[^a-z0-9.+/]", "", key)


def extract_text_interfaces(text):
    return {dim: {normalize_interface(dim, match.group()) for match in matches}
            for dim, pattern in TEXT_PATTERNS.items()
            if (matches := list(pattern.finditer(text)))}


def structured_value_key(value):
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


def non_interface_value(value):
    return all(structured_value_key(part) in NON_INTERFACE_VALUES for part in value.split("/"))


def generic_mount_value(value):
    return re.sub(r" (?:mount|mounted|mounting)$", "", structured_value_key(value)) in GENERIC_MOUNT_VALUES


def structured_interfaces(row, year):
    labels = defaultdict(set)
    model, brand = False, False
    for field in ("details",) if year == 2023 else ("details", "tech1", "tech2"):
        for key, value in structured_pairs(row.get(field)):
            key = re.sub(r"[^a-z0-9]+", " ", str(key).casefold()).strip()
            if key == "brand":
                brand |= present(value)
            for dim, match in KEYS:
                if not match.fullmatch(key):
                    continue
                if dim == "product_model":
                    model |= present(value)
                    break
                for entry in values(value):
                    if non_interface_value(entry):
                        continue
                    rules = (STRUCTURED_PATTERNS[dim],)
                    if dim == "battery":
                        rules += (STRUCTURED_PATTERNS["platform"],)
                    found = [m.group() for pattern in rules for m in pattern.finditer(entry)]
                    if not found:
                        if dim == "mount":
                            # A generic mounting key needs a recognized interface;
                            # only explicit lens/camera keys allow unrecognized codes.
                            if not key.startswith(("lens ", "camera ")):
                                continue
                        found = re.split(r"[,;|]|\s+(?:and|or|/)\s+", entry, flags=re.I)
                    for token in found:
                        parts = token.split("/") if dim == "mount" and "/" in token else [token]
                        if len(parts) > 1 and not any(generic_mount_value(part) for part in parts):
                            parts = [token]  # Preserve real codes such as M4/3.
                        for part in parts:
                            if part.strip().casefold() in MISSING or non_interface_value(part):
                                continue
                            if dim == "mount" and generic_mount_value(part):
                                continue
                            if normalized := normalize_interface(dim, part):
                                labels[dim].add(normalized)
                break
    return labels, brand or model


def option_text(value):
    if isinstance(value, dict):
        for key, val in value.items():
            if str(key).casefold() in {"asin", "parent_asin", "id", "url", "image", "price"}:
                continue
            yield from option_text(val)
    elif isinstance(value, (list, tuple)):
        for entry in value:
            yield from option_text(entry)
    else:
        yield from values(value)


def image_variant_names(images):
    if isinstance(images, (list, tuple)):
        for image in images:
            if isinstance(image, dict):
                yield from values(image.get("variant"))


def leaf_path(row, cat):
    raw = row.get("categories") or row.get("category")
    if not isinstance(raw, (list, tuple)):
        return "", cat != "Electronics"
    trees = raw if any(isinstance(entry, (list, tuple)) for entry in raw) else [raw]
    paths = []
    for tree in trees:
        path = [value for value in values(tree) if value.casefold() not in {"see more", "show more"}]
        key = [re.sub(r"[^a-z]+", " ", node.casefold()).strip() for node in path]
        if cat == "Electronics" and not {"camera photo", "camera"}.intersection(key):
            continue
        if path:
            paths.append(path)
    if not paths:
        return "", cat != "Electronics"
    best = min(paths, key=lambda path: (-len(path), [name.casefold() for name in path], path))
    return " > ".join(best), True


ASIN = re.compile(r"[A-Z0-9]{10}", re.I)
ASIN_URL = re.compile(r"/(?:dp|gp/product)/([a-z0-9]{10})(?:[/?#]|$)", re.I)


def related_ids(value):
    if isinstance(value, dict):
        for key, val in value.items():
            if str(key).casefold() in {"asin", "parent_asin", "asins", "items", "item_id",
                                      "products", "product", "url", "link", "id"} or ASIN.fullmatch(str(key)):
                yield from related_ids(val)
                if ASIN.fullmatch(str(key)):
                    yield str(key).upper()
    elif isinstance(value, (list, tuple)):
        for entry in value:
            yield from related_ids(entry)
    elif isinstance(value, str):
        value = value.strip()
        if ASIN.fullmatch(value):
            yield value.upper()
        elif match := ASIN_URL.search(value):
            yield match[1].upper()
        elif value.startswith(("[", "{")):
            try:
                parsed = json.loads(value)
            except ValueError:
                return
            yield from related_ids(parsed)


def meta_rows(path, year, cat, diagnostics):
    for row in records(path):
        diagnostics["n_raw_metadata_rows"] += 1
        leaf, in_scope = leaf_path(row, cat)
        if not in_scope:
            continue
        child = identifier(row.get("asin")).upper()
        parent = identifier(row.get("parent_asin")).upper() or child
        if not parent:
            diagnostics["n_metadata_rows_missing_id"] += 1
            continue
        text = " ".join(values([row.get("title"), row.get("feature"), row.get("features"),
                                row.get("bullet_points"), row.get("description")]))
        struct, brand_model = structured_interfaces(row, year)
        inferred = extract_text_interfaces(text) if struct and text else {}
        compared = bool(struct and text)
        agree = compared and all(inferred.get(dim) == labels for dim, labels in struct.items())
        title_variants = " ".join(values(row.get("title"))) + " " + " ".join(option_text([
            row.get("variants"), row.get("variant_titles"), row.get("variant_options"),
            row.get("variations"), row.get("options"),
        ])) + " " + " ".join(image_variant_names(row.get("images")))
        option_signals = extract_text_interfaces(title_variants)
        # A single conflicting title/spec pair is a consistency miss, not
        # evidence of two variants. Look for multiplicity within each source.
        signals = {f"{source}:{dim}": labels for source, interfaces in
                   (("options", option_signals), ("spec", struct)) for dim, labels in interfaces.items()}
        related = row.get("related") if isinstance(row.get("related"), dict) else {}
        view = set(related_ids([row.get("also_view"), row.get("also_viewed"), related.get("also_view"),
                                related.get("also_viewed")]))
        buy = set(related_ids([row.get("also_buy"), row.get("also_bought"), related.get("also_buy"),
                               related.get("also_bought")]))
        together = set(related_ids(row.get("bought_together")))
        diagnostics["n_metadata_rows_with_also_view_field"] += (
            any(key in row or key in related for key in ("also_view", "also_viewed"))
        )
        if year == 2023:
            diagnostics["n_metadata_rows_with_bought_together_field"] += "bought_together" in row
            diagnostics["n_metadata_rows_with_unresolved_bought_together"] += bool(row.get("bought_together")) and not together
        yield (parent, child, leaf, price_present(row.get("price")), bool(text), bool(struct),
               brand_model, int(bool(inferred)), int(agree) if compared else None,
               json.dumps({dim: sorted(labels) for dim, labels in signals.items()}),
               " ".join(sorted(view)), " ".join(sorted(buy)), " ".join(sorted(together)))


def leaf_metrics(totals):
    n = totals["items"]
    spec = ratio(totals["spec"], n)
    mix = ratio(totals["mixed"], n)
    n_child_evidence = totals.get("labeled_children", 0)
    return {
        "n_items": n, "n_items_with_structured_specs": totals["spec"],
        "structured_spec_coverage": spec, "n_parents_with_interface_evidence": totals["observable"],
        "n_parents_without_interface_evidence": n - totals["observable"],
        "n_parents_with_explicit_child_ids_in_metadata": n_child_evidence,
        "n_observed_mixed_parents": totals["mixed"], "mixed_parent_rate": mix,
        "mixed_rate_among_parents_with_interface_evidence": ratio(totals["mixed"], totals["observable"]),
        "spec_gate_passed": spec is not None and spec >= SPEC_MIN,
        "mixed_parent_gate_passed": (mix <= MIX_MAX) if n_child_evidence and totals["observable"] else None,
    }


def all_gates(*gates):
    """A measured failure overrides unknown; unknown cannot pass."""
    if any(gate is False for gate in gates):
        return False
    return None if any(gate is None for gate in gates) else True


def catalog_index(db, path, year, cat):
    db.executescript("""
        CREATE TABLE metadata(parent TEXT, child TEXT, leaf TEXT, price INTEGER, text INTEGER,
          spec INTEGER, brand_model INTEGER, extracted INTEGER, agree INTEGER,
          signals TEXT, view_ids TEXT, buy_ids TEXT, together_ids TEXT);
        CREATE TABLE catalog(parent TEXT PRIMARY KEY, leaf TEXT, spec INTEGER, aliases TEXT,
          view_ids TEXT, buy_ids TEXT, together_ids TEXT) WITHOUT ROWID;
        CREATE TABLE aliases(child TEXT PRIMARY KEY, parent TEXT) WITHOUT ROWID;
    """)
    diagnostics = Counter()
    db.executemany("INSERT INTO metadata VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   meta_rows(path, year, cat, diagnostics))
    db.commit()
    # Ambiguous aliases are not silently assigned to one of several parents.
    db.execute("""
        INSERT INTO aliases
        SELECT child, min(parent) FROM metadata WHERE child <> '' AND child <> parent
        GROUP BY child HAVING min(parent) = max(parent)
    """)
    totals, leaves = Counter(), defaultdict(Counter)
    sample, n_sample_candidates = [], 0
    randomizer = random.Random(23)

    def parents():
        nonlocal n_sample_candidates
        source = db.execute("SELECT * FROM metadata ORDER BY parent, child, rowid")
        for parent, rows in groupby(source, key=lambda row: row[0]):
            counts, categories = Counter(), Counter()
            interfaces = defaultdict(set)
            aliases, view, buy, together = set(), set(), set(), set()
            probe = None
            for _, child, leaf, price, text, spec, brand, extracted, agree, labels, av, ab, bt in rows:
                if child and child != parent:
                    aliases.add(child)
                if leaf:
                    categories[leaf] += 1
                counts["price"] |= price
                counts["text"] |= text
                counts["spec"] |= spec
                counts["brand_model"] |= brand
                for dim, signals in json.loads(labels).items():
                    interfaces[dim].update(signals)
                if probe is None and agree is not None:
                    probe = (extracted, agree)
                view.update(av.split())
                buy.update(ab.split())
                together.update(bt.split())
            self_ids = aliases | {parent}
            for links in (view, buy, together):
                links.difference_update(self_ids)
            if probe is not None:
                n_sample_candidates += 1
                if len(sample) < 500:
                    sample.append(probe)
                elif (slot := randomizer.randrange(n_sample_candidates)) < 500:
                    sample[slot] = probe
            leaf = min(categories, key=lambda key: (-categories[key], key.casefold(), key), default="")
            counts.update(items=1, observable=int(bool(interfaces)),
                          mixed=int(any(len(labels) > 1 for labels in interfaces.values())),
                          labeled_children=int(bool(aliases)), conflicting_leaf=int(len(categories) > 1),
                          view=int(bool(view)), buy=int(bool(buy)), together=int(bool(together)),
                          view_edges=len(view), buy_edges=len(buy), together_edges=len(together))
            totals.update(counts)
            if leaf:
                leaves[leaf].update(counts)
            yield (parent, leaf, counts["spec"], " ".join(sorted(aliases)),
                   " ".join(sorted(view)), " ".join(sorted(buy)), " ".join(sorted(together)))

    db.executemany("INSERT INTO catalog VALUES (?,?,?,?,?,?,?)", parents())
    db.execute("DROP TABLE metadata")
    db.commit()
    n = totals["items"]
    if not n:
        raise AuditError("empty_domain")
    leaf_rows = [{"leaf_category": leaf, **leaf_metrics(counts)} for leaf, counts in
                 sorted(leaves.items(), key=lambda p: (-p[1]["items"], p[0]))]
    n_leaves = len(leaf_rows)
    n_spec = sum(row["spec_gate_passed"] for row in leaf_rows)
    n_mix = sum(row["mixed_parent_rate"] > MIX_MAX for row in leaf_rows)
    joint_gates = [all_gates(row["spec_gate_passed"], row["mixed_parent_gate_passed"]) for row in leaf_rows]
    n_joint = sum(gate is True for gate in joint_gates)
    n_joint_unknown = sum(gate is None for gate in joint_gates)
    n_probe = len(sample)
    return {
        **diagnostics, **leaf_metrics(totals),
        "n_items_without_leaf_category": n - sum(counts["items"] for counts in leaves.values()),
        "n_parents_with_conflicting_leaf_paths": totals["conflicting_leaf"],
        "n_leaf_categories": n_leaves, "n_eligible_leaf_categories": n_leaves,
        "n_leaves_spec_coverage_ge_40pct": n_spec,
        "share_leaves_spec_coverage_ge_40pct": ratio(n_spec, n_leaves),
        "n_leaves_mixed_parents_gt_30pct": n_mix,
        "share_leaves_mixed_parents_gt_30pct": ratio(n_mix, n_leaves),
        "n_leaves_passing_both_spec_and_mixed_gates": n_joint,
        "n_leaves_with_indeterminate_joint_gate": n_joint_unknown,
        "eligible_leaf_gate_passed": True if n_joint else (None if n_joint_unknown else False),
        "price_coverage": ratio(totals["price"], n), "text_coverage": ratio(totals["text"], n),
        "structured_brand_or_model_coverage": ratio(totals["brand_model"], n),
        "n_items_with_also_view": totals["view"], "n_also_view_edges": totals["view_edges"],
        **({"n_items_with_also_buy": totals["buy"], "n_also_buy_edges": totals["buy_edges"]}
           if year == 2018 else {"n_items_with_bought_together": totals["together"],
                                 "n_bought_together_edges": totals["together_edges"]}),
        "top_leaf_categories": leaf_rows[:20], "leaf_categories": leaf_rows,
        "text_spec_consistency": {
            "n_eligible_parents": n_sample_candidates, "n_sampled": n_probe,
            "n_with_text_extraction": sum(extracted for extracted, _ in sample),
            "n_agree": sum(agree for _, agree in sample),
            "agreement_rate": ratio(sum(agree for _, agree in sample), n_probe),
            "definition": "Seed-23 parent reservoir, up to 500 paired records. Title/bullets/description "
                          "only at extraction. All provided structured dimensions must match exactly; "
                          "missing extractions count as disagreement.",
        },
        "leaf_definition": "Deepest available taxonomy path (Camera & Photo / Camera branch for "
                           "Electronics); most frequent path per parent, lexical tie break. All "
                           "observed leaves are eligible for coverage denominators; no invented size floor.",
        "spec_definition": "Compatibility interface keys in details/tech tables only. Generic "
                           "brand or model without an interface is reported separately and not a compatible label.",
        "mixed_variant_definition": "Multiple detected values in one interface dimension, within "
                                    "titles/option names or structured values. This proxy can miss variants "
                                    "or flag a single multi-compatible item. Parent-only exports cannot match child "
                                    "ASINs to interface values; the audit is not a child-level census. "
                                    "The formal mixed-parent gate requires explicit child IDs and interface evidence "
                                    "in the same reported department or leaf.",
        "edge_count_definition": "Unique directed, non-self destination IDs per in-scope source parent; "
                                 "includes destinations outside the catalog. Test classification requires both endpoints.",
    }


def review_rows(path, year):
    def unpack(row, line_no):
        if year == 2018:
            user, item, stamp = row.get("reviewerID"), row.get("asin"), row.get("unixReviewTime")
        else:
            user, item, stamp = row.get("user_id"), row.get("parent_asin"), row.get("timestamp")
        user, item = identifier(user), identifier(item).upper()
        if not (user and item and re.fullmatch(r"\d{1,18}", str(stamp))):
            raise AuditError("malformed_record", line=line_no)
        return user, int(stamp), item

    if year == 2018:
        for row in records(path):
            yield unpack(row, None)
    else:
        with open_text(path) as stream:
            reader = csv.DictReader(stream)
            for row in reader:
                yield unpack(row, reader.line_num)


def relational_events(db, path, year, cat, *, has_also_view, has_complement):
    fields = ("n_review_rows", "n_review_users", "n_users_without_predecessor",
              "n_holdouts_out_of_scope_or_missing_metadata", "n_test_events",
              "n_tied_latest_timestamp_events", "n_test_events_missing_pair_taxonomy")
    signals = {
        "relation_signal_available": has_also_view or has_complement,
        "substitute_signal_available": has_also_view, "complement_signal_available": has_complement,
        "substitute_signal": "also_view" if has_also_view else "not_available_in_export",
        "complement_signal": "also_buy" if year == 2018 else "bought_together",
    }
    if not signals["relation_signal_available"]:
        return {
            **dict.fromkeys((*fields, "substitute_events", "complement_events", "other_events",
                             "complement_gate_passed")),
            **signals,
            "test_event_definition": "Holdouts not evaluated: no parseable relation edges in the catalog.",
        }
    db.execute("CREATE TABLE review(uid TEXT, stamp INTEGER, item TEXT)")
    db.executemany("INSERT INTO review VALUES (?,?,?)", review_rows(path, year))
    n_reviews = db.execute("SELECT count(*) FROM review").fetchone()[0]
    if not n_reviews:
        raise AuditError("empty_domain")
    db.commit()

    @lru_cache(maxsize=32_768)
    def item_info(item):
        row = db.execute("SELECT * FROM catalog WHERE parent = ?", (item,)).fetchone()
        if row is None:
            row = db.execute("""
                SELECT c.* FROM aliases a JOIN catalog c USING (parent) WHERE a.child = ?
            """, (item,)).fetchone()
        return row

    def links(left, right, field):
        # Keep graph payloads as compact text in the cache. Expand only the
        # two adjacency lists needed to test a pair.
        return bool(set(left[field].split()) & ({right[0]} | set(right[3].split())))

    counts = Counter()
    ordered = db.execute("SELECT uid, stamp, item FROM review ORDER BY uid, stamp DESC, rowid DESC")
    for _, history in groupby(ordered, key=lambda row: row[0]):
        counts["n_review_users"] += 1
        latest = list(islice(history, 2))
        if len(latest) < 2:
            counts["n_users_without_predecessor"] += 1
            continue
        (_, ts, target), (_, prev_ts, prev) = latest
        focal = item_info(target)
        if focal is None and cat == "Electronics":
            counts["n_holdouts_out_of_scope_or_missing_metadata"] += 1
            continue
        counts["n_test_events"] += 1
        if ts == prev_ts:
            counts["n_tied_latest_timestamp_events"] += 1
            counts["other_events"] += 1
            continue
        reference = item_info(prev)
        if focal is None or reference is None or not (focal[1] and reference[1]):
            counts["n_test_events_missing_pair_taxonomy"] += 1
        elif focal[0] != reference[0]:
            same_leaf = focal[1] == reference[1]
            if has_also_view and same_leaf and (links(reference, focal, 4) or links(focal, reference, 4)):
                counts["substitute_events"] += 1
                continue
            relation = 5 if year == 2018 else 6
            if (has_complement and not same_leaf and focal[2] and reference[2]
                    and (links(reference, focal, relation) or links(focal, reference, relation))):
                counts["complement_events"] += 1
                continue
        counts["other_events"] += 1
    item_info.cache_clear()
    return {
        "n_review_rows": n_reviews, **{field: counts[field] for field in fields[1:]}, **signals,
        "substitute_events": counts["substitute_events"] if has_also_view else None,
        "complement_events": counts["complement_events"] if has_complement else None,
        "other_events": counts["other_events"],
        "complement_gate_passed": (counts["complement_events"] >= COMPLEMENT_MIN) if has_complement else None,
        "test_event_definition": "One last-item holdout per user with a predecessor, selected before "
                                 "taxonomy filtering. Relation in either direction to the immediately "
                                 "preceding review; complement needs different leaves and specs on both. "
                                 "Latest timestamp ties count as other; CSV parent IDs do not expose child variants.",
    }


def audit_amazon(inputs, year, cat, scratch=None):
    with disk_index(scratch) as db:
        catalog = catalog_index(db, inputs[0], year, cat)
        events = relational_events(db, inputs[1], year, cat,
                                   has_also_view=bool(catalog["n_also_view_edges"]),
                                   has_complement=bool(catalog["n_also_buy_edges" if year == 2018
                                                               else "n_bought_together_edges"]))
    return {
        "input_files": [path.name for path in inputs], **catalog, **events,
        "gate_passed": all_gates(catalog["eligible_leaf_gate_passed"], catalog["mixed_parent_gate_passed"],
                                events["complement_gate_passed"]),
    }


def failure_action(dataset, stage, error):
    if error.code == "source_timeout":
        return "Retry the selected source with --only and review --per-source-timeout-sec and available scratch space."
    if stage == "audit":
        return "Inspect the selected local input schema and available scratch space before re-auditing."
    if dataset == "hm_fashion" and (error.http_status in {403, 404, 410} or error.code == "missing_file"):
        return HM_ACTION
    if error.code in {"invalid_token", "missing_token"} or error.http_status in {401, 403}:
        return "Verify source access and the configured credential, or place authorized files locally."
    if error.code == "oversized":
        return "Provide the compact source or raise --max-gb-per-file after checking available disk space."
    return "Inspect the source attempt codes, restore the required files locally, or retry on a compute node."


def run_source(dataset, department, fetcher, download, audit, on_downloaded):
    start = len(fetcher.attempts)
    result = {"dataset": dataset, "department": department}
    try:
        inputs = download()
    except Exception as exc:
        error = safe_error(exc, "download")
        result.update(status="download_failed", download_status="download_failed", gate_passed=None,
                      **error.fields(), recommended_action=failure_action(dataset, "download", error))
    else:
        attempts = fetcher.attempts[start:]
        result["download_status"] = ("skipped" if fetcher.args.skip_download else
                                     "downloaded" if any(a["status"] == "downloaded" for a in attempts) else
                                     "reused")
        on_downloaded({**result, "source_attempts": attempts})
        try:
            result.update(status="ok", **audit(inputs))
        except Exception as exc:
            error = safe_error(exc, "audit")
            result.update(status="audit_failed", gate_passed=None, **error.fields(),
                          recommended_action=failure_action(dataset, "audit", error))
    result["source_attempts"] = fetcher.attempts[start:]
    return result


def source_worker(args, dataset, cat, work, staging):
    """Run one source in a process the parent can stop even inside native I/O."""
    os.environ["SQLITE_TMPDIR"] = str(work)
    directory = args.raw_dir / dataset
    department = DEPARTMENTS.get(cat)
    fetcher = Fetcher(args, staging)
    try:
        if cat is not None:
            year = int(dataset[-4:])
            download = lambda: fetch_amazon(fetcher, directory, year, cat)
            audit = lambda files: audit_amazon(files, year, cat, work)
        elif dataset == "steam_bundle":
            download, audit = lambda: fetch_steam(fetcher, directory), audit_steam
        elif dataset == "hm_fashion":
            download = lambda: fetch_hm(fetcher, directory)
            audit = lambda files: audit_hm(files, scratch=work)
        else:
            download = lambda: fetch_rees(fetcher, directory)
            audit = lambda files: audit_transactions(files, rees=True, scratch=work)
        status = lambda row: write_worker_status(work / "downloaded.json", row)
        row = run_source(dataset, department, fetcher, download, audit, status)
        write_worker_status(work / "result.json", row)
    except Exception:
        # Never emit a multiprocessing traceback with network or local details.
        return
    finally:
        fetcher.close()


def write_worker_status(path, row):
    with partial_path(path) as part:
        with part.open("w", encoding="utf-8") as stream:
            json.dump(row, stream, allow_nan=False)
        part.replace(path)


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def run_timed_source(args, dataset, cat):
    # A fresh interpreter avoids inheriting thread/SQLite/library locks.
    context = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="a2-source-", dir=args.scratch_dir) as scratch:
        work = Path(scratch)
        # Renames must be on the target filesystem. Own a private directory
        # there so the parent can clean up even after killing the worker.
        staging = args.raw_dir / dataset / f".{work.name}-parts"
        worker = context.Process(target=source_worker, args=(args, dataset, cat, work, staging))
        started = time.monotonic()
        timed_out = False
        try:
            worker.start()
            worker.join(max(0, args.per_source_timeout_sec - (time.monotonic() - started)))
            timed_out = worker.is_alive()
        finally:
            if worker.pid is not None:
                if worker.is_alive():
                    worker.kill()
                worker.join()
                worker.close()
            if staging.is_dir():
                shutil.rmtree(staging)
        receipt = work / "result.json"
        if not timed_out and receipt.is_file():
            return read_json(receipt)
        progress = work / "downloaded.json"
        stage = "audit" if progress.is_file() else "download"
        row = read_json(progress) if stage == "audit" else {
            "dataset": dataset, "department": DEPARTMENTS.get(cat), "source_attempts": [],
            "download_status": "download_failed",
        }
        error = AuditError("source_timeout" if timed_out else f"{stage}_error")
        return {**row, "status": f"{stage}_failed", "gate_passed": None, **error.fields(),
                "recommended_action": failure_action(dataset, stage, error)}


def source_units(args):
    for dataset in args.only:
        if dataset.startswith("amazon_"):
            for cat in args.departments:
                yield dataset, cat
        else:
            yield dataset, None


def make_report(rows):
    datasets = list(dict.fromkeys(row["dataset"] for row in rows))
    pooled = {}
    for dataset in (name for name in datasets if name.startswith("amazon_")):
        audited = [row for row in rows if row["dataset"] == dataset and row["status"] == "ok"]
        measured = [row for row in audited if row.get("complement_events") is not None]
        n = sum(row["complement_events"] for row in measured)
        all_measured = len(measured) == len(DEPARTMENTS)
        pooled[dataset] = {
            "audited_departments": [row["department"] for row in audited],
            "complete": len(audited) == len(DEPARTMENTS),
            "departments_with_complement_signal": [row["department"] for row in measured],
            "complement_signal_complete": all_measured,
            "complement_events": n if measured else None,
            "complement_gate_passed": (n >= COMPLEMENT_MIN) if all_measured else None,
            "definition": "Sum over departments with measurable complement signals, not unique users. "
                          "No pooling across releases; the pooled gate requires all department signals.",
        }
    return {"schema_version": 2, "selected_datasets": datasets,
            "thresholds": {"structured_specs": SPEC_MIN, "mixed_parents": MIX_MAX,
                           "complement_test_events": COMPLEMENT_MIN},
            "datasets": rows, "pooled_amazon": pooled}


def scalar_columns(row, prefix=""):
    for key, value in row.items():
        name = prefix + key
        if isinstance(value, dict):
            yield from scalar_columns(value, name + "_")
        elif not isinstance(value, list):
            yield name, value


def write_reports(report, output):
    json_path = output / REPORT_JSON
    csv_path = output / "stage_a" / "dataset_audit_summary.csv"
    rows = [dict(scalar_columns(row)) for row in report["datasets"]]
    columns = ["dataset", "department", "status", "download_status", "gate_passed"]
    columns += sorted(set().union(*(row.keys() for row in rows)) - set(columns))
    with partial_path(json_path) as json_part, partial_path(csv_path) as csv_part:
        with json_part.open("w", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        with csv_part.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        json_part.replace(json_path)
        csv_part.replace(csv_path)


def checkpoint(output, row):
    """Upsert one terminal source; serialize read/merge/publish across runs."""
    lock = (ROOT / "outputs/logs/stage-a2-reports.lock" if output.resolve() == ROOT / "outputs/tables"
            else output / ".stage-a2-reports.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        path = output / REPORT_JSON
        prior = read_json(path)["datasets"] if path.exists() else []
        rows = {(entry["dataset"], entry["department"]): entry for entry in prior}
        rows[row["dataset"], row["department"]] = row
        # JSON is authoritative; each file is atomically replaced. The next
        # checkpoint regenerates CSV from JSON if interrupted between renames.
        write_reports(make_report(list(rows.values())), output)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default=",".join(DATASETS), help="Comma-separated dataset families.")
    parser.add_argument("--departments", help="Comma-separated Amazon department names or keys (default: all four). "
                                              "Does not change non-Amazon selections.")
    parser.add_argument("--skip-download", action="store_true", help="Audit local inputs only.")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/tables")
    parser.add_argument("--scratch-dir", type=Path, default=None, help="Existing directory for disk-backed audit state.")
    parser.add_argument("--kaggle-token-path", default=os.environ.get("KAGGLE_TOKEN_PATH"))
    parser.add_argument("--hf-token-path", default=os.environ.get("HF_TOKEN_PATH"))
    parser.add_argument("--hf-endpoint", default="https://hf-mirror.com")
    parser.add_argument("--max-gb-per-file", type=float, default=12.0, help="Decimal GB per stored file.")
    parser.add_argument("--timeout", type=float, default=60, help="Per-request connect/read timeout in seconds.")
    parser.add_argument("--per-source-timeout-sec", type=float, default=2700,
                        help="Combined download and audit wall-clock budget per source/department (default: 2700).")
    parser.add_argument("--strict", action="store_true", help="Exit nonzero if any source in this run failed.")
    args = parser.parse_args(argv)
    args.only = tuple(dict.fromkeys(part.strip() for part in args.only.split(",") if part.strip()))
    if not args.only or any(name not in DATASETS for name in args.only):
        parser.error("--only must name one or more known dataset families")
    if args.departments is None:
        args.departments = tuple(DEPARTMENTS)
    else:
        department_keys = {alias.casefold(): key for key, name in DEPARTMENTS.items() for alias in (name, key)}
        aliases = [part.strip().casefold() for part in args.departments.split(",") if part.strip()]
        if not aliases or any(alias not in department_keys for alias in aliases):
            parser.error("--departments must name one or more known Amazon departments or keys")
        args.departments = tuple(dict.fromkeys(department_keys[alias] for alias in aliases))
    if not (math.isfinite(args.max_gb_per_file) and 1e-9 <= args.max_gb_per_file <= 1e6
            and math.isfinite(args.timeout) and args.timeout > 0
            and math.isfinite(args.per_source_timeout_sec) and args.per_source_timeout_sec > 0):
        parser.error("file cap and timeout must be finite and positive")
    args.hf_endpoint = args.hf_endpoint.rstrip("/")
    try:
        endpoint = urlsplit(args.hf_endpoint)
        valid = (endpoint.scheme == "https" and not endpoint.path and not endpoint.query
                 and not endpoint.fragment and not endpoint.username and not endpoint.password
                 and re.fullmatch(r"[a-zA-Z0-9.-]+(?::\d+)?", endpoint.netloc))
    except ValueError:
        valid = False
    if not valid:
        parser.error("--hf-endpoint must be a bare HTTPS origin without credentials")
    return args


def main(argv=None):
    args = parse_args(argv)
    rows = []
    for dataset, cat in source_units(args):
        try:
            row = run_timed_source(args, dataset, cat)
            checkpoint(args.output_dir, row)
        except Exception:
            print("Stage A2 could not run or checkpoint the source; check scratch space, output permissions "
                  "and the existing JSON report.")
            return 1
        rows.append(row)
    n_ok = sum(row["status"] == "ok" for row in rows)
    print(f"Stage A2: {n_ok}/{len(rows)} audits completed; see the JSON and CSV for gates and source attempts.")
    return int(not n_ok or (args.strict and n_ok != len(rows)))


if __name__ == "__main__":
    raise SystemExit(main())
