"""Step 3 (Phase 1): Train L1 (BCT, SASRec) and L3 (Type-then-Item) models strictly on train orders."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
import pandas as pd

from slate_basket.models.l1_independent.bct import BCTConfig, BCTRecommender
from slate_basket.models.l1_independent.sasrec import SASRecConfig, SASRecRecommender
from slate_basket.models.l3_rerank.type_then_item import TypeThenItemScorer

PROJECT_ROOT = Path(__file__).resolve().parent.parent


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 1 models (BCT, SASRec, Type-then-Item).")
    parser.add_argument("--dataset", required=True, choices=["instacart", "complete_journey"])
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--max-samples-per-epoch", type=int, default=40_000)
    args = parser.parse_args()

    proc_dir = PROJECT_ROOT / "data" / "processed" / args.dataset
    ckpt_dir = PROJECT_ROOT / "outputs" / "checkpoints" / args.dataset
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    items_df = pd.read_parquet(proc_dir / "items.parquet")
    orders_df = pd.read_parquet(proc_dir / "orders.parquet")
    train_orders = orders_df[orders_df["split"] == "train"].copy()
    n_items = len(items_df)

    print(
        f"=== Training Phase 1 models on {args.dataset} "
        f"(train_orders={len(train_orders):,}, n_items={n_items:,}, seed={args.seed}) ===",
        flush=True,
    )

    bct_examples, sas_examples = _build_incremental_train_examples(train_orders)
    print(f"Built {len(bct_examples):,} chronological training baskets.", flush=True)

    # 1. Train BCT (L1 focal independent scorer + backbone for pool / L2 / L3)
    bct_cfg = BCTConfig(
        d_model=args.d_model,
        epochs=args.epochs,
        max_train_samples_per_epoch=args.max_samples_per_epoch,
    )
    bct = BCTRecommender(n_items=n_items, config=bct_cfg)
    bct.fit(bct_examples, seed=args.seed)
    bct_path = ckpt_dir / f"bct_seed{args.seed}.pt"
    bct.save(bct_path)
    print(f"Saved BCT checkpoint -> {bct_path}", flush=True)

    # 2. Train SASRec (L1 sequential scorer)
    sas_cfg = SASRecConfig(
        d_model=args.d_model,
        epochs=args.epochs,
        max_train_samples_per_epoch=args.max_samples_per_epoch,
    )
    sas = SASRecRecommender(n_items=n_items, config=sas_cfg)
    sas.fit(sas_examples, seed=args.seed)
    sas_path = ckpt_dir / f"sasrec_seed{args.seed}.pt"
    sas.save(sas_path)
    print(f"Saved SASRec checkpoint -> {sas_path}", flush=True)

    # 3. Fit Type-then-Item category co-occurrence transitions (L3, training-only)
    item_to_cat = dict(zip(items_df["item_idx"].to_numpy(), items_df["category_id"].to_numpy()))
    tti = TypeThenItemScorer(n_categories=int(items_df["category_id"].nunique()))
    tti.fit(train_orders, item_to_cat)
    tti_path = ckpt_dir / "type_then_item.pkl"
    with tti_path.open("wb") as f:
        pickle.dump(tti, f)
    print(f"Saved Type-then-Item transitions -> {tti_path}", flush=True)


if __name__ == "__main__":
    main()
