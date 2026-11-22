"""Dataset loaders & cleaners for Instacart and The Complete Journey (Section 4.1)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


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
