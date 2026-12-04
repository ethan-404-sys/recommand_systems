"""Dataset loaders and cleaners for the shared temporal basket pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.types as pa_types
import pyarrow.parquet as pq

from slate_basket.data.registry import list_datasets

SUPPORTED_DATASETS = list_datasets()
_DEFAULT_BGE_MODEL_DIR = Path(__file__).resolve().parents[3] / "data" / "models" / "bge-base-en-v1.5"


@dataclass
class PreparedDataset:
    """Standardized in-memory tables ready for temporal splitting and masking."""

    name: str
    items: pd.DataFrame          # item_idx, orig_product_id, product_name, category_id, coarse_category_id, mean_price
    orders: pd.DataFrame         # user_id, order_id, order_seq, items (list[int]), has_cart_order, sales_values (optional)
    has_add_to_cart_order: bool
    has_prices: bool


def _group_sorted_items(order_ids: np.ndarray, item_idxs: np.ndarray) -> tuple[np.ndarray, list[list[int]]]:
    """Fast vectorized grouping of sorted order_ids into distinct item lists preserving first occurrence."""
    if len(order_ids) == 0:
        return np.array([], dtype=np.int64), []
    change = np.flatnonzero(order_ids[1:] != order_ids[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(order_ids)]))
    unique_orders = order_ids[starts]
    item_lists: list[list[int]] = []
    for s, e in zip(starts, ends):
        slice_items = item_idxs[s:e]
        # Preserve add-to-cart order while deduplicating within an order
        if len(slice_items) == 1:
            item_lists.append([int(slice_items[0])])
        else:
            seen: set[int] = set()
            dedup: list[int] = []
            for x in slice_items:
                xi = int(x)
                if xi not in seen:
                    seen.add(xi)
                    dedup.append(xi)
            item_lists.append(dedup)
    return unique_orders, item_lists


def load_instacart(raw_dir: Path, min_focal_items: int = 4) -> PreparedDataset:
    """Load and clean Instacart Online Grocery 2017 per Section 4.1.

    Official test orders carry no labels, so we retain users whose final labeled order
    comes from eval_set == 'train' and contains at least `min_focal_items` distinct products,
    with at least 2 prior labeled orders (so validation + training are both non-empty).
    """
    orders_raw = pd.read_csv(
        raw_dir / "orders.csv",
        usecols=["order_id", "user_id", "eval_set", "order_number"],
        dtype={"order_id": np.int64, "user_id": np.int64, "order_number": np.int32},
    )
    # Exclude unlabeled official test orders
    orders_labeled = orders_raw[orders_raw["eval_set"].isin(["prior", "train"])].copy()

    # Keep only users who actually have a labeled 'train' order (which is their focal order B)
    train_users = set(orders_labeled.loc[orders_labeled["eval_set"] == "train", "user_id"].to_numpy())
    orders_labeled = orders_labeled[orders_labeled["user_id"].isin(train_users)].copy()

    # Load products & taxonomy
    products = pd.read_csv(
        raw_dir / "products.csv",
        dtype={"product_id": np.int64, "aisle_id": np.int32, "department_id": np.int32},
    ).sort_values("product_id").reset_index(drop=True)
    products["item_idx"] = np.arange(len(products), dtype=np.int32)
    prod_to_idx = dict(zip(products["product_id"].to_numpy(), products["item_idx"].to_numpy()))

    items_df = pd.DataFrame(
        {
            "item_idx": products["item_idx"].astype(np.int32),
            "orig_product_id": products["product_id"].astype(np.int64),
            "product_name": products["product_name"].astype(str),
            "category_id": products["aisle_id"].astype(np.int32),
            "coarse_category_id": products["department_id"].astype(np.int32),
            "mean_price": np.nan,
        }
    )

    valid_order_ids = set(orders_labeled["order_id"].to_numpy())

    # Load prior + train order products
    prior_op = pd.read_csv(
        raw_dir / "order_products__prior.csv",
        usecols=["order_id", "product_id", "add_to_cart_order"],
        dtype={"order_id": np.int64, "product_id": np.int64, "add_to_cart_order": np.int32},
    )
    prior_op = prior_op[prior_op["order_id"].isin(valid_order_ids)]

    train_op = pd.read_csv(
        raw_dir / "order_products__train.csv",
        usecols=["order_id", "product_id", "add_to_cart_order"],
        dtype={"order_id": np.int64, "product_id": np.int64, "add_to_cart_order": np.int32},
    )
    train_op = train_op[train_op["order_id"].isin(valid_order_ids)]

    all_op = pd.concat([prior_op, train_op], ignore_index=True)
    all_op["item_idx"] = all_op["product_id"].map(prod_to_idx).astype(np.int32)
    all_op.sort_values(["order_id", "add_to_cart_order"], inplace=True, kind="mergesort")

    u_oids, item_lists = _group_sorted_items(
        all_op["order_id"].to_numpy(), all_op["item_idx"].to_numpy()
    )
    order_items_df = pd.DataFrame({"order_id": u_oids, "items": item_lists})
    order_items_df["n_items"] = order_items_df["items"].map(len).astype(np.int32)

    orders_merged = orders_labeled.merge(order_items_df, on="order_id", how="inner")
    orders_merged.sort_values(["user_id", "order_number"], inplace=True)

    # Filter eligible users:
    # 1) focal ('train') order has >= min_focal_items distinct items
    # 2) user has at least 3 labeled orders total (train >= 1, val = 1, test = 1)
    focal_rows = orders_merged[orders_merged["eval_set"] == "train"]
    eligible_focal_users = set(
        focal_rows.loc[focal_rows["n_items"] >= min_focal_items, "user_id"].to_numpy()
    )
    user_order_counts = orders_merged.groupby("user_id")["order_id"].count()
    eligible_hist_users = set(user_order_counts[user_order_counts >= 3].index.to_numpy())
    eligible_users = eligible_focal_users & eligible_hist_users

    orders_final = orders_merged[orders_merged["user_id"].isin(eligible_users)].copy()
    orders_final.sort_values(["user_id", "order_number"], inplace=True)
    orders_final["order_seq"] = orders_final.groupby("user_id").cumcount().astype(np.int32) + 1
    orders_final["user_id"] = orders_final["user_id"].astype(str)
    orders_final["order_id"] = orders_final["order_id"].astype(str)

    orders_out = orders_final[["user_id", "order_id", "order_seq", "items", "n_items"]].reset_index(drop=True)
    return PreparedDataset(
        name="instacart",
        items=items_df,
        orders=orders_out,
        has_add_to_cart_order=True,
        has_prices=False,
    )


def load_complete_journey(raw_dir: Path, min_focal_items: int = 4) -> PreparedDataset:
    """Load and clean The Complete Journey (84.51°) full transaction table (Section 4.1)."""
    tx = pd.read_csv(
        raw_dir / "transaction_data.csv",
        usecols=["household_key", "BASKET_ID", "DAY", "TRANS_TIME", "PRODUCT_ID", "QUANTITY", "SALES_VALUE"],
        dtype={
            "household_key": np.int64,
            "BASKET_ID": np.int64,
            "DAY": np.int32,
            "TRANS_TIME": np.int32,
            "PRODUCT_ID": np.int64,
            "QUANTITY": np.float64,
            "SALES_VALUE": np.float64,
        },
    )
    # Keep actual purchased product lines (positive quantity & non-negative sales value)
    tx = tx[(tx["QUANTITY"] > 0) & (tx["SALES_VALUE"] >= 0)].copy()

    prod = pd.read_csv(raw_dir / "product.csv")
    prod = prod.drop_duplicates(subset=["PRODUCT_ID"]).sort_values("PRODUCT_ID").reset_index(drop=True)

    # Keep only products present in transactions so item vocabulary is compact & contiguous
    active_prods = set(tx["PRODUCT_ID"].unique())
    prod = prod[prod["PRODUCT_ID"].isin(active_prods)].reset_index(drop=True)
    prod["item_idx"] = np.arange(len(prod), dtype=np.int32)
    prod_to_idx = dict(zip(prod["PRODUCT_ID"].to_numpy(), prod["item_idx"].to_numpy()))

    # Encode COMMODITY_DESC (primary product category, ~308) and DEPARTMENT (coarse category, ~44)
    cat_codes, _ = pd.factorize(prod["COMMODITY_DESC"].fillna("UNKNOWN").astype(str), sort=True)
    dept_codes, _ = pd.factorize(prod["DEPARTMENT"].fillna("UNKNOWN").astype(str), sort=True)

    # Compute mean unit/line price per product across all positive sales lines
    tx["item_idx"] = tx["PRODUCT_ID"].map(prod_to_idx)
    tx = tx.dropna(subset=["item_idx"]).copy()
    tx["item_idx"] = tx["item_idx"].astype(np.int32)

    mean_prices = tx.groupby("item_idx")["SALES_VALUE"].mean()

    items_df = pd.DataFrame(
        {
            "item_idx": prod["item_idx"].astype(np.int32),
            "orig_product_id": prod["PRODUCT_ID"].astype(np.int64),
            "product_name": (
                prod["COMMODITY_DESC"].fillna("").astype(str)
                + " - "
                + prod["SUB_COMMODITY_DESC"].fillna("").astype(str)
            ).str.strip(" -"),
            "category_id": cat_codes.astype(np.int32),
            "coarse_category_id": dept_codes.astype(np.int32),
            "mean_price": prod["item_idx"].map(mean_prices).fillna(0.0).astype(np.float32),
        }
    )

    # Aggregate sales value per (BASKET_ID, item_idx)
    basket_item = (
        tx.groupby(["household_key", "BASKET_ID", "item_idx"], as_index=False)
        .agg(sales_value=("SALES_VALUE", "sum"), day=("DAY", "min"), trans_time=("TRANS_TIME", "min"))
    )

    # Basket-level chronological metadata
    basket_meta = (
        basket_item.groupby(["household_key", "BASKET_ID"], as_index=False)
        .agg(day=("day", "min"), trans_time=("trans_time", "min"))
        .sort_values(["household_key", "day", "trans_time", "BASKET_ID"])
        .reset_index(drop=True)
    )

    basket_item.sort_values(["BASKET_ID", "item_idx"], inplace=True, kind="mergesort")
    u_bids, item_lists = _group_sorted_items(
        basket_item["BASKET_ID"].to_numpy(), basket_item["item_idx"].to_numpy()
    )

    # Also store per-item sales values aligned with `items` list
    bids_arr = basket_item["BASKET_ID"].to_numpy()
    sv_arr = basket_item["sales_value"].to_numpy(dtype=np.float32)
    change = np.flatnonzero(bids_arr[1:] != bids_arr[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(bids_arr)]))
    sv_lists = [sv_arr[s:e].tolist() for s, e in zip(starts, ends)]

    b_items_df = pd.DataFrame({"BASKET_ID": u_bids, "items": item_lists, "sales_values": sv_lists})
    b_items_df["n_items"] = b_items_df["items"].map(len).astype(np.int32)

    orders_merged = basket_meta.merge(b_items_df, on="BASKET_ID", how="inner")
    orders_merged.sort_values(["household_key", "day", "trans_time", "BASKET_ID"], inplace=True)
    orders_merged["order_seq"] = orders_merged.groupby("household_key").cumcount().astype(np.int32) + 1
    max_seq = orders_merged.groupby("household_key")["order_seq"].transform("max")

    # Eligible households: final basket has >= min_focal_items distinct items and >= 3 total baskets
    final_baskets = orders_merged[orders_merged["order_seq"] == max_seq]
    eligible_hh = set(
        final_baskets.loc[
            (final_baskets["n_items"] >= min_focal_items) & (final_baskets["order_seq"] >= 3),
            "household_key",
        ].to_numpy()
    )

    orders_final = orders_merged[orders_merged["household_key"].isin(eligible_hh)].copy()
    orders_final["user_id"] = orders_final["household_key"].astype(str)
    orders_final["order_id"] = orders_final["BASKET_ID"].astype(str)

    orders_out = orders_final[
        ["user_id", "order_id", "order_seq", "items", "n_items", "sales_values"]
    ].reset_index(drop=True)
    return PreparedDataset(
        name="complete_journey",
        items=items_df,
        orders=orders_out,
        has_add_to_cart_order=False,
        has_prices=True,
    )


def load_online_retail_ii(
    raw_dir: Path,
    min_focal_items: int = 4,
    *,
    drop_non_product_lines: bool = True,
    item_embeddings: np.ndarray | None = None,
    embedding_model_dir: Path | None = None,
    n_pseudo_categories: int = 100,
    n_coarse_categories: int = 20,
    cluster_seed: int = 42,
) -> PreparedDataset:
    """Load paid UCI Online Retail II invoices and derive a text-only taxonomy.

    By default only stripped codes fully matching `[0-9]{5}[A-Za-z]*` are
    retained, preserving suffix case and leading zeros. All other codes are
    excluded, including postage/fees, tests, gift vouchers, and the irregular
    codes PADS, SP1002 and DCGS*. There is no native product catalog: names are
    canonicalized from cleaned descriptions and only one name per code is sent
    to the encoder. Clustering sees no invoice, user, price, or basket features.
    Mean unit prices are descriptive catalog metadata, not training statistics.

    Injected embeddings must be in sorted StockCode order (one row per item).
    """
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.preprocessing import normalize
    from threadpoolctl import threadpool_limits

    if min(min_focal_items, n_pseudo_categories, n_coarse_categories) < 1:
        raise ValueError("Minimum focal size and both category counts must be positive")
    text_columns = ["Invoice", "StockCode", "Description", "Customer ID"]
    tx = pd.read_csv(
        raw_dir / "online_retail_II.csv",
        usecols=[*text_columns, "Quantity", "InvoiceDate", "Price"],
        dtype=dict.fromkeys(text_columns, str),
        keep_default_na=False,
    )
    for col in text_columns:
        tx[col] = tx[col].str.strip()
    # The CSV serializes integral customer IDs as e.g. '13085.0'. Avoid a float round-trip.
    tx["Customer ID"] = tx["Customer ID"].str.replace(r"^([0-9]+)\.0+$", r"\1", regex=True)
    for col in ("Quantity", "Price"):
        tx[col] = pd.to_numeric(tx[col], errors="coerce")
    keep = (
        tx["Invoice"].ne("") & ~tx["Invoice"].str.upper().str.startswith("C")
        & tx["Customer ID"].ne("") & tx["StockCode"].ne("")
        & tx["Quantity"].gt(0) & np.isfinite(tx["Quantity"])
        & tx["Price"].gt(0) & np.isfinite(tx["Price"])
    )
    if drop_non_product_lines:
        keep &= tx["StockCode"].str.fullmatch(r"[0-9]{5}[A-Za-z]*")
    tx = tx.loc[keep].copy()
    if tx.empty:
        raise ValueError("Online Retail II has no cleaned purchase lines")
    tx["invoice_dt"] = pd.to_datetime(tx["InvoiceDate"], errors="raise")
    if tx["invoice_dt"].isna().any():
        raise ValueError("Online Retail II has missing dates on cleaned purchase lines")

    codes = sorted(tx["StockCode"].unique())
    item_ids = np.arange(len(codes), dtype=np.int32)
    tx["item_idx"] = tx["StockCode"].map(dict(zip(codes, item_ids))).astype(np.int32)
    descriptions = (
        tx.loc[tx["Description"].ne("")]
        .groupby(["StockCode", "Description"]).size().rename("count").reset_index()
        .sort_values(["StockCode", "count", "Description"], ascending=[True, False, True])
        .drop_duplicates("StockCode").set_index("StockCode")["Description"]
    )
    items = pd.DataFrame({"item_idx": item_ids, "orig_product_id": codes})
    items["product_name"] = items["orig_product_id"].map(descriptions).fillna(items["orig_product_id"])

    if item_embeddings is None:
        from slate_basket.models.l5_llm.semantic_ids import encode_item_texts

        item_embeddings = encode_item_texts(
            items[["product_name"]], embedding_model_dir or _DEFAULT_BGE_MODEL_DIR,
        )
    vectors = np.asarray(item_embeddings, dtype=np.float32)
    if (
        vectors.ndim != 2 or vectors.shape[0] != len(items) or vectors.shape[1] == 0
        or not np.isfinite(vectors).all() or not np.any(vectors, axis=1).all()
    ):
        raise ValueError("Expected one finite nonzero embedding per sorted StockCode")
    vectors = normalize(vectors, norm="l2")
    with threadpool_limits(limits=1):
        for col, n_clusters in (("category_id", n_pseudo_categories), ("coarse_category_id", n_coarse_categories)):
            labels = MiniBatchKMeans(
                n_clusters=min(n_clusters, len(items)), random_state=cluster_seed, n_init=10,
            ).fit_predict(vectors)
            # Identical catalog texts can leave unused cluster labels.
            items[col] = np.unique(labels, return_inverse=True)[1].astype(np.int32)
    items["mean_price"] = items["item_idx"].map(tx.groupby("item_idx")["Price"].mean()).astype(np.float32)

    tx["sales_value"] = tx["Quantity"] * tx["Price"]
    invoice_keys = ["Customer ID", "Invoice"]
    invoice_items = (
        tx.groupby([*invoice_keys, "item_idx"], as_index=False, sort=True)
        .agg(sales_value=("sales_value", "sum"), invoice_dt=("invoice_dt", "min"))
    )
    invoice_items["sales_value"] = invoice_items["sales_value"].astype(np.float32)
    invoices = (
        invoice_items.groupby(invoice_keys, as_index=False, sort=False)
        .agg(items=("item_idx", list), sales_values=("sales_value", list), invoice_dt=("invoice_dt", "min"))
        .sort_values(["Customer ID", "invoice_dt", "Invoice"])
        .rename(columns={"Customer ID": "user_id", "Invoice": "order_id"})
    )
    invoices["order_seq"] = invoices.groupby("user_id").cumcount().astype(np.int32) + 1
    invoices["n_items"] = invoices["items"].map(len).astype(np.int32)
    final = invoices.drop_duplicates("user_id", keep="last")
    eligible = final.loc[final["order_seq"].ge(3) & final["n_items"].ge(min_focal_items), "user_id"]
    orders = invoices.loc[
        invoices["user_id"].isin(eligible),
        ["user_id", "order_id", "order_seq", "items", "n_items", "sales_values"],
    ].reset_index(drop=True)
    return PreparedDataset("online_retail_ii", items, orders, has_add_to_cart_order=False, has_prices=True)


_HM_BATCH_SIZE = 1 << 18
_HM_NAME_FIELDS = ("prod_name", "product_type_name", "colour_group_name", "detail_desc")


def _hm_input_pair(raw_dir: Path) -> tuple[Path, Path]:
    stems = ("transactions_train", "articles")
    for suffix in ("parquet", "csv"):
        transactions, articles = (raw_dir / f"{stem}.{suffix}" for stem in stems)
        if transactions.is_file() and articles.is_file():
            return transactions, articles
    raise FileNotFoundError(
        f"H&M requires a complete same-format pair in {raw_dir}: transactions_train.parquet and articles.parquet, "
        "or transactions_train.csv and articles.csv. Parquet and CSV inputs cannot be mixed."
    )


def _hm_projected_batches(path: Path, columns: list[str]):
    if path.suffix == ".parquet":
        with pq.ParquetFile(path) as parquet:
            missing = set(columns) - set(parquet.schema_arrow.names)
            if missing:
                raise ValueError(f"H&M {path.name} missing columns: {sorted(missing)}")
            for batch in parquet.iter_batches(batch_size=_HM_BATCH_SIZE, columns=columns):
                yield batch.to_pandas(types_mapper=pd.ArrowDtype)
    else:
        yield from pd.read_csv(
            path, usecols=columns, dtype="string[pyarrow]",
            keep_default_na=False, chunksize=_HM_BATCH_SIZE,
        )


def _hm_integer_ids(values: pd.Series, *, signed: bool = False) -> np.ndarray:
    """Canonicalize integral IDs without a float round-trip for padded CSV IDs."""
    message = f"Malformed H&M {values.name}: expected non-null integer IDs"
    if values.isna().any() or pd.api.types.is_bool_dtype(values.dtype):
        raise ValueError(message)
    try:
        if pd.api.types.is_string_dtype(values.dtype):
            values = values.astype("string[pyarrow]").str.strip()
            if not values.str.fullmatch(r"-?[0-9]+" if signed else r"[0-9]+").all():
                raise ValueError(message)
        elif pd.api.types.is_float_dtype(values.dtype):
            nums = values.to_numpy(dtype=np.float64)
            if np.any(~np.isfinite(nums) | (np.abs(nums) >= 2**53) | (nums != np.trunc(nums))):
                raise ValueError(message)
        elif not pd.api.types.is_integer_dtype(values.dtype):
            raise ValueError(message)
        ids = values.astype("int64[pyarrow]").to_numpy(dtype=np.int64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not signed and np.any(ids < 0):
        raise ValueError(message)
    return ids


def _hm_days(values: pd.Series) -> np.ndarray:
    """Parse each distinct date in a batch once and retain compact UTC day keys."""
    codes, unique = pd.factorize(values)
    message = "Malformed H&M t_dat: expected non-null dates or ISO timestamps"
    if np.any(codes < 0):
        raise ValueError(message)
    fmt = None
    if pd.api.types.is_string_dtype(unique.dtype):
        strings = pd.Index(unique, dtype="string[pyarrow]").str.strip()
        if not strings.str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}(?:[T ][0-9]{2}:[0-9]{2}.*)?").all():
            raise ValueError(message)
        unique, fmt = strings, "ISO8601"
    elif not (pd.api.types.is_datetime64_any_dtype(unique.dtype) or (
        isinstance(unique.dtype, pd.ArrowDtype)
        and (pa_types.is_date(unique.dtype.pyarrow_dtype) or pa_types.is_timestamp(unique.dtype.pyarrow_dtype))
    )):
        raise ValueError(message)
    try:
        dt = pd.to_datetime(unique.to_numpy(), format=fmt, errors="raise", utc=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if dt.isna().any():
        raise ValueError(message)
    return dt.tz_convert(None).to_numpy(dtype="datetime64[D]").astype(np.int32)[codes]


def _hm_product_name(article_id: int, *fields) -> str:
    parts = [" ".join(str(field).split()) for field in fields if pd.notna(field)]
    words = " | ".join(dict.fromkeys(part for part in parts if part)).split()
    length = 0
    for stop, word in enumerate(words):
        length += len(word) + bool(stop)
        if length > 240:
            words = words[:stop]
            break
    return " ".join(words).rstrip(" |") or f"H&M article {article_id:010d}"


def load_hm_fashion(raw_dir: Path, min_focal_items: int = 4) -> PreparedDataset:
    """Load Stage A2 customer/day baskets from the H&M transaction and article tables.

    Prefer a complete Parquet pair, otherwise a complete CSV pair. No customer
    metadata is needed.

    The vocabulary is all transacted articles, including ineligible customers'
    purchases, but excluding articles with no transaction. An article without an
    eligible training purchase has the catalog cold-start price sentinel 0.0.
    Per-basket sales_values are realized line sums, not training-price inputs.
    """
    if min_focal_items < 1:
        raise ValueError("Minimum focal size must be positive")
    transactions_path, articles_path = _hm_input_pair(raw_dir)
    columns = ["article_id", "product_type_no", "garment_group_no", *_HM_NAME_FIELDS]
    articles = pd.concat(_hm_projected_batches(articles_path, columns), ignore_index=True)
    articles["article_id"] = _hm_integer_ids(articles["article_id"])
    for column in ("product_type_no", "garment_group_no"):
        articles[column] = _hm_integer_ids(articles[column], signed=True)
    articles = articles.sort_values("article_id", kind="stable", ignore_index=True)
    catalog = pd.Index(articles["article_id"])
    if not catalog.is_unique:
        raise ValueError("H&M articles contains duplicate normalized article_id values")

    # Stream text columns; retain only compact numerical transaction keys and
    # prices for the cross-batch sort. Assign stable customer order below.
    customer_codes: dict[str, int] = {}
    blocks = []
    active = np.zeros(len(catalog), dtype=bool)
    for frame in _hm_projected_batches(transactions_path, ["customer_id", "t_dat", "article_id", "price"]):
        customer = frame["customer_id"]
        if not pd.api.types.is_string_dtype(customer.dtype):
            raise ValueError("Malformed H&M customer_id: expected nonempty text")
        codes, names = pd.factorize(customer.astype("string[pyarrow]").str.strip())
        if np.any(codes < 0) or "" in names:
            raise ValueError("Malformed H&M customer_id: expected nonempty text")
        local_to_global = np.fromiter(
            (customer_codes.setdefault(name, len(customer_codes)) for name in names),
            dtype=np.int32, count=len(names),
        )
        day = _hm_days(frame["t_dat"])
        item = catalog.get_indexer(_hm_integer_ids(frame["article_id"]))
        if np.any(item < 0):
            raise ValueError("H&M transaction article_id missing from articles metadata")
        active[item] = True
        try:
            price = pd.to_numeric(frame["price"], errors="raise").to_numpy(dtype=np.float64, na_value=np.nan)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Malformed H&M price: expected finite nonnegative line prices") from exc
        if np.any(~np.isfinite(price) | (price < 0)) or pd.api.types.is_bool_dtype(frame["price"].dtype):
            raise ValueError("Malformed H&M price: expected finite nonnegative line prices")
        blocks.append((local_to_global[codes], day, item.astype(np.int32), price))
    if not active.any():
        raise ValueError("H&M has no purchase lines")
    user, day, item, price = (np.concatenate(col) for col in zip(*blocks))
    del blocks, frame
    articles = articles.loc[active].reset_index(drop=True)
    item = (np.cumsum(active, dtype=np.int32) - 1)[item]
    # Sorted customer keys keep IDs stable across file formats and input order.
    user_rank = np.empty(len(customer_codes), dtype=np.int32)
    names = np.fromiter(customer_codes, dtype=object, count=len(customer_codes))
    user_rank[np.argsort(names, kind="stable")] = np.arange(len(customer_codes), dtype=np.int32)
    user = user_rank[user]
    del customer_codes, user_rank, names
    # Price only breaks ties between duplicate lines, making floating point
    # summation order repeatable; it never determines order eligibility.
    perm = np.lexsort((price, item, day, user))
    user, day, item, price = user[perm], day[perm], item[perm], price[perm]
    del perm
    new_basket = np.r_[True, (user[1:] != user[:-1]) | (day[1:] != day[:-1])]
    new_item = new_basket | np.r_[True, item[1:] != item[:-1]]
    basket_starts = np.flatnonzero(new_basket)
    basket_users = user[basket_starts]
    user_ends = np.r_[np.flatnonzero(basket_users[1:] != basket_users[:-1]) + 1, len(basket_users)]
    days_per_user = np.diff(user_ends, prepend=0)
    unique_per_basket = np.add.reduceat(new_item, basket_starts, dtype=np.int32)
    eligible = (days_per_user >= 3) & (unique_per_basket[user_ends - 1] >= min_focal_items)
    keep_basket = np.repeat(eligible, days_per_user)
    basket_line_counts = np.diff(basket_starts, append=len(item))
    keep_line = np.repeat(keep_basket, basket_line_counts)
    item, price, new_item = item[keep_line], price[keep_line], new_item[keep_line]
    del user, day, keep_line, new_basket, basket_starts, basket_users

    n_orders = int(keep_basket.sum())
    days = days_per_user[eligible]
    order_ids = np.arange(n_orders, dtype=np.int64)
    user_ids = np.repeat(np.arange(len(days), dtype=np.int64), days)
    seq = (order_ids - np.repeat(np.cumsum(days) - days, days) + 1).astype(np.int32)
    line_order_ids = np.repeat(order_ids, basket_line_counts[keep_basket])
    train_line = (seq <= np.repeat(days - 2, days))[line_order_ids]
    # Each training transaction line contributes, even if its article is
    # repeated in the same day basket. Neither validation nor test prices do.
    train_items = item[train_line]
    counts = np.bincount(train_items, minlength=len(articles))
    sums = np.bincount(train_items, weights=price[train_line], minlength=len(articles))
    means = np.divide(sums, counts, out=np.zeros(len(articles)), where=counts > 0)
    first = np.flatnonzero(new_item)
    _, baskets = _group_sorted_items(line_order_ids[first], item[first])
    sales = np.add.reduceat(price, first).astype(np.float32)
    n_items = unique_per_basket[keep_basket]
    sales_ends = np.cumsum(n_items)
    orders = pd.DataFrame({
        "user_id": user_ids, "order_id": order_ids, "order_seq": seq, "items": baskets,
        "n_items": n_items, "sales_values": [sales[e - n:e].tolist() for e, n in zip(sales_ends, n_items)],
    })
    items = pd.DataFrame({
        "item_idx": np.arange(len(articles), dtype=np.int32),
        "orig_product_id": articles["article_id"],
        "product_name": [_hm_product_name(*row) for row in articles[["article_id", *_HM_NAME_FIELDS]]
                         .itertuples(index=False, name=None)],
        "category_id": pd.factorize(articles["product_type_no"], sort=True)[0].astype(np.int32),
        "coarse_category_id": pd.factorize(articles["garment_group_no"], sort=True)[0].astype(np.int32),
        "mean_price": means.astype(np.float32),
    })
    return PreparedDataset("hm_fashion", items, orders, has_add_to_cart_order=False, has_prices=True)


def load_dataset(dataset_name: str, raw_dir: Path, **loader_kwargs) -> PreparedDataset:
    """Dispatch to a supported dataset loader, forwarding loader-specific options."""
    loaders = {
        "instacart": load_instacart, "complete_journey": load_complete_journey,
        "online_retail_ii": load_online_retail_ii, "hm_fashion": load_hm_fashion,
    }
    if dataset_name not in loaders:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    return loaders[dataset_name](raw_dir, **loader_kwargs)
