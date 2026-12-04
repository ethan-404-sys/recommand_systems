"""Step 3: Train BCT, SASRec, Type-then-Item and optionally AR-Gen on train orders."""

from __future__ import annotations

import argparse
import pickle
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from slate_basket.data.datasets import SUPPORTED_DATASETS
from slate_basket.data.statistics import build_user_item_history
from slate_basket.models.l1_independent.bct import BCTConfig, BCTRecommender
from slate_basket.models.l1_independent.sasrec import SASRecConfig, SASRecRecommender
from slate_basket.models.l3_rerank.type_then_item import TypeThenItemScorer
from slate_basket.models.l4_generative.ar_gen import ARGenConfig, ARGenRecommender

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _build_incremental_train_examples(
    train_orders: pd.DataFrame,
    max_seq_tail: int = 48,
) -> tuple[list[tuple[dict[int, int], list[int]]], list[tuple[list[int], list[int]]]]:
    """Build strictly chronological (prior_history, basket) pairs within split == 'train' only.

    For each user's training orders o_1, o_2, ..., o_T:
      - BCT receives (prior_freq_dict_before_t, basket_t)
      - SASRec receives (prior_item_sequence_tail_before_t, basket_t)
    Only baskets with >= 2 items are used for masked basket completion training.
    """
    bct_examples: list[tuple[dict[int, int], list[int]]] = []
    sas_examples: list[tuple[list[int], list[int]]] = []

    train_sorted = train_orders.sort_values(["user_id", "order_seq"])
    for _, grp in train_sorted.groupby("user_id", sort=False):
        running_freq: dict[int, int] = {}
        running_seq: list[int] = []
        for items in grp["items"]:
            item_list = [int(x) for x in items]
            if len(item_list) >= 2 and running_freq:
                # Snapshot prior history strictly before this order
                bct_examples.append((dict(running_freq), item_list))
                sas_examples.append((running_seq[-max_seq_tail:], item_list))
            for it in item_list:
                running_freq[it] = running_freq.get(it, 0) + 1
            running_seq.extend(item_list)
            if len(running_seq) > max_seq_tail * 2:
                running_seq = running_seq[-max_seq_tail:]

    return bct_examples, sas_examples


def _build_user_sequences(orders_df: pd.DataFrame, max_tail: int = 48) -> dict[str, list[int]]:
    sub = orders_df[orders_df["split"] == "train"].sort_values(["user_id", "order_seq"])
    seqs: dict[str, list[int]] = {}
    for uid, grp in sub.groupby("user_id", sort=False):
        flat: list[int] = []
        for items in grp["items"]:
            flat.extend(int(x) for x in items)
        seqs[str(uid)] = flat[-max_tail:]
    return seqs


def _build_val_tuning_data(
    orders_df: pd.DataFrame,
    users_df: pd.DataFrame,
    masks_df: pd.DataFrame,
    max_val_users: int = 4000,
) -> tuple[
    tuple[list[dict[int, int]], list[list[int]], list[set[int]]],
    tuple[list[list[int]], list[list[int]], list[set[int]]],
]:
    """Build disjoint val_role == 'tuning' validation inputs strictly for early stopping (zero leakage)."""
    tuning_users = sorted(users_df.loc[users_df["val_role"] == "tuning", "user_id"].astype(str).tolist())
    if len(tuning_users) > max_val_users:
        rng = np.random.default_rng(202604)
        tuning_users = rng.choice(tuning_users, size=max_val_users, replace=False).tolist()
    tuning_set = set(tuning_users)

    val_sub = masks_df[
        (masks_df["split"] == "val")
        & (masks_df["mask_id"] == "half_basket_main")
        & (masks_df["user_id"].astype(str).isin(tuning_set))
    ].reset_index(drop=True)

    # Histories are keyed by the native orders IDs; normalize only the lookup keys.
    val_hist = {str(uid): hist for uid, hist in build_user_item_history(orders_df, include_val=False).items()}
    val_seqs = _build_user_sequences(orders_df)

    bct_h: list[dict[int, int]] = []
    bct_o: list[list[int]] = []
    bct_t: list[set[int]] = []
    sas_s: list[list[int]] = []
    sas_o: list[list[int]] = []
    sas_t: list[set[int]] = []

    for r in val_sub.itertuples(index=False):
        uid = str(r.user_id)
        obs = [int(x) for x in r.observed_items]
        tgt = {int(x) for x in r.target_items}
        bct_h.append(val_hist.get(uid, {}))
        bct_o.append(obs)
        bct_t.append(tgt)
        sas_s.append(val_seqs.get(uid, []) + obs)
        sas_o.append(obs)
        sas_t.append(tgt)

    return (bct_h, bct_o, bct_t), (sas_s, sas_o, sas_t)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train basket completion models on chronological training baskets.")
    parser.add_argument("--dataset", required=True, choices=SUPPORTED_DATASETS)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--bct-layers", type=int, default=4)
    parser.add_argument("--sasrec-layers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--include-ar-gen", action="store_true")
    parser.add_argument("--hist-res-dropout", type=float, default=0.35)
    parser.add_argument("--hist-weight-decay", type=float, default=0.01)
    parser.add_argument(
        "--max-samples-per-epoch",
        type=int,
        default=0,
        help="0 = use all chronological training baskets each epoch (recommended on GPU).",
    )
    args = parser.parse_args()

    proc_dir = PROJECT_ROOT / "data" / "processed" / args.dataset
    ckpt_dir = PROJECT_ROOT / "outputs" / "checkpoints" / args.dataset
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    items_df = pd.read_parquet(proc_dir / "items.parquet")
    orders_df = pd.read_parquet(proc_dir / "orders.parquet")
    users_df = pd.read_parquet(proc_dir / "users.parquet")
    masks_df = pd.read_parquet(proc_dir / "masks.parquet")
    train_orders = orders_df[orders_df["split"] == "train"].copy()
    n_items = len(items_df)

    print(
        f"=== Training models on {args.dataset} "
        f"(train_orders={len(train_orders):,}, n_items={n_items:,}, seed={args.seed}, "
        f"d_model={args.d_model}, bct_layers={args.bct_layers}, sasrec_layers={args.sasrec_layers}) ===",
        flush=True,
    )

    bct_examples, sas_examples = _build_incremental_train_examples(train_orders)
    bct_val, sas_val = _build_val_tuning_data(orders_df, users_df, masks_df)
    print(
        f"Built {len(bct_examples):,} chronological training baskets; "
        f"val_tuning early-stop set: {len(bct_val[0]):,} users.",
        flush=True,
    )

    # 1. Train BCT (L1 focal independent scorer + backbone for pool / L2 / L3)
    bct_cfg = BCTConfig(
        d_model=args.d_model,
        n_layers=args.bct_layers,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        hist_res_dropout=args.hist_res_dropout,
        hist_weight_decay=args.hist_weight_decay,
        max_train_samples_per_epoch=args.max_samples_per_epoch,
    )
    seed_everything(args.seed)
    bct = BCTRecommender(n_items=n_items, config=bct_cfg)
    bct.fit(bct_examples, val_data=bct_val, seed=args.seed)
    bct_path = ckpt_dir / f"bct_seed{args.seed}.pt"
    bct.save(bct_path)
    print(f"Saved BCT checkpoint -> {bct_path}", flush=True)

    # 2. Train SASRec (L1 sequential scorer)
    sas_cfg = SASRecConfig(
        d_model=args.d_model,
        n_layers=args.sasrec_layers,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        max_train_samples_per_epoch=args.max_samples_per_epoch,
    )
    seed_everything(args.seed)
    sas = SASRecRecommender(n_items=n_items, config=sas_cfg)
    sas.fit(sas_examples, val_data=sas_val, seed=args.seed)
    sas_path = ckpt_dir / f"sasrec_seed{args.seed}.pt"
    sas.save(sas_path)
    print(f"Saved SASRec checkpoint -> {sas_path}", flush=True)
    del bct, sas

    # 3. Fit Type-then-Item category co-occurrence transitions (L3, training-only)
    item_to_cat = dict(zip(items_df["item_idx"].to_numpy(), items_df["category_id"].to_numpy()))
    tti = TypeThenItemScorer(n_categories=int(items_df["category_id"].nunique()))
    tti.fit(train_orders, item_to_cat)
    tti_path = ckpt_dir / "type_then_item.pkl"
    with tti_path.open("wb") as f:
        pickle.dump(tti, f)
    print(f"Saved Type-then-Item transitions -> {tti_path}", flush=True)

    if args.include_ar_gen:
        del sas_examples, sas_val
        ar_cfg = ARGenConfig(
            d_model=args.d_model,
            n_layers=args.bct_layers,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            hist_res_dropout=args.hist_res_dropout,
            hist_weight_decay=args.hist_weight_decay,
            max_train_samples_per_epoch=args.max_samples_per_epoch,
        )
        seed_everything(args.seed)
        ar_gen = ARGenRecommender(n_items=n_items, config=ar_cfg)
        ar_gen.fit(bct_examples, val_data=bct_val, seed=args.seed, val_role="tuning")
        ar_path = ckpt_dir / f"ar_gen_seed{args.seed}.pt"
        ar_gen.save(ar_path)
        print(f"Saved AR-Gen checkpoint -> {ar_path}", flush=True)


if __name__ == "__main__":
    main()
