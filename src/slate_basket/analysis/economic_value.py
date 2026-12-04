"""Section 8 on Complete Journey: revenue coverage and promotional slots."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from slate_basket.evaluation.inference import paired_user_bootstrap_ci
from slate_basket.evaluation.metrics import catcov_at_k, revcov_at_k
from slate_basket.methods.registry import METHOD_REGISTRY
from slate_basket.models.l3_rerank.coverage_greedy import coverage_greedy_select

if TYPE_CHECKING:
    from slate_basket.models.l1_independent.bct import BCTRecommender
    from slate_basket.models.l4_generative.ar_gen import ARGenRecommender

DATASET = "complete_journey"
MAIN_MASK = "half_basket_main"
PROMOTIONAL_SLOTS = (0, 1, 2, 3)
CONVERSION_RATES = (0.05, 0.10, 0.20, 0.30)
FOCAL_METHODS = {name: METHOD_REGISTRY[name].level for name in
                 ("GP-TopFreq", "BCT", "DPP", "Coverage-Greedy", "Pairwise-Greedy", "AR-Gen")}
ORDER_KEYS = ["user_id", "order_id"]
ARCallback = Callable[[str, Sequence[int], Sequence[int], int], Sequence[int]]


def _test_main(frame: pd.DataFrame) -> pd.DataFrame:
    keep = frame["split"].eq("test") & frame["mask_id"].eq(MAIN_MASK)
    if "dataset" in frame:
        keep &= frame["dataset"].eq(DATASET)
    return frame.loc[keep]


def _order_index(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    if frame[ORDER_KEYS].isna().any().any() or frame.duplicated(ORDER_KEYS).any():
        raise ValueError(f"{label} requires one row per (user_id, order_id), with no missing keys")
    return frame.set_index(ORDER_KEYS).sort_index()


def _paired_ci(a: pd.Series, b: pd.Series, n_bootstrap: int, bootstrap_seed: int) -> dict:
    # Inputs have already been paired on order. Users (not orders) are the resampling units.
    if not a.index.equals(b.index):
        raise ValueError("Bootstrap inputs must align on the same orders")
    users = pd.DataFrame({"a": a, "b": b}).groupby(level="user_id").mean()
    return paired_user_bootstrap_ci(
        users["a"].to_numpy(), users["b"].to_numpy(),
        n_resamples=n_bootstrap, seed=bootstrap_seed,
    )


def compute_revcov_summary(
    per_order_df: pd.DataFrame, *, k: int = 10, n_bootstrap: int = 2000,
    bootstrap_seed: int = 202602,
) -> pd.DataFrame:
    """Summarize pre-scored test slates for one pool/seed (scored at k).

    The paired contrasts against BCT are on Recall, RevCov and the within-method
    RevCov - Recall gap. Means are per order; CIs resample household means
    (the Complete Journey protocol has one focal test order per household).
    """
    test = _test_main(per_order_df)
    if "k" in test:
        test = test.loc[test["k"].eq(k)]
    if test["method"].isna().any():
        raise ValueError("Section 8 scored rows require method labels")
    methods = {
        method: _order_index(frame, method) for method, frame in test.groupby("method", sort=False)
    }
    if "BCT" not in methods:
        raise ValueError("Section 8 requires scored BCT test slates at the requested k")
    baseline = methods["BCT"]
    rows = []
    method_order = [method for method in FOCAL_METHODS if method in methods]
    for method in method_order + sorted(methods.keys() - FOCAL_METHODS.keys()):
        scores = methods[method]
        if not scores.index.equals(baseline.index):
            raise ValueError(f"{method} and BCT must have the same test orders for paired inference")
        metrics = scores[["recall", "revcov"]].to_numpy(dtype=float)
        if not np.isfinite(metrics).all() or ((metrics < -1e-12) | (metrics > 1.0 + 1e-12)).any():
            raise ValueError(f"{method} requires finite Recall and RevCov in [0, 1]")
        recall = scores["recall"].clip(0.0, 1.0)
        revcov = scores["revcov"].clip(0.0, 1.0)
        gap = revcov - recall
        row = {
            "method": method, "level": FOCAL_METHODS.get(method, "Other"), "k": k,
            "n_orders": len(scores), "n_users": scores.index.get_level_values("user_id").nunique(),
            "recall": recall.mean(), "revcov": revcov.mean(), "revcov_minus_recall": gap.mean(),
        }
        for metric, a, b in (
            ("recall", recall, baseline["recall"]),
            ("revcov", revcov, baseline["revcov"]),
            ("gap", gap, baseline["revcov"] - baseline["recall"]),
        ):
            ci = _paired_ci(a, b, n_bootstrap, bootstrap_seed)
            row.update({
                f"{metric}_delta_vs_bct": ci["mean"],
                f"{metric}_delta_ci_low": ci["ci_low"],
                f"{metric}_delta_ci_high": ci["ci_high"],
            })
        rows.append(row)
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class CompleteJourneyPromotions:
    """Exact store-week membership and cumulative all-store promotion counts."""

    order_store_week: Mapping[int, tuple[int, int]]
    store_week_items: Mapping[tuple[int, int], set[int]]
    item_index: pd.Index
    cumulative_counts: np.ndarray

    def select(
        self, order_id: str | int, candidates: Sequence[int], p: int,
    ) -> tuple[list[int], int]:
        """Take exact items by item id, then backfill by frequency (tie: item id)."""
        key = self.order_store_week[int(order_id)]
        in_pool = set(candidates)
        exact = self.store_week_items.get(key, set()) & in_pool
        forced = sorted(exact)[:p]
        n_exact = len(forced)
        if n_exact < p:
            remaining = sorted(in_pool - exact)
            cols = self.item_index.get_indexer(remaining)
            counts = self.cumulative_counts[key[1]]
            ranked = sorted(
                ((-int(counts[col]), item) for item, col in zip(remaining, cols) if col >= 0 and counts[col]),
            )
            forced.extend(item for _, item in ranked[:p - n_exact])
        if len(forced) != p:
            raise ValueError(f"Order {order_id} has fewer than {p} eligible promoted items, even after backfill")
        return forced, n_exact


def load_complete_journey_promotions(
    raw_dir: Path, items_path: Path, focal_order_ids: Sequence[str | int],
    *, chunksize: int = 250_000,
) -> CompleteJourneyPromotions:
    """Stream raw CSVs; retain exact membership only for focal (store, week) pairs.

    For backfill, tally qualifying catalog promotion records at all stores in
    bounded week-by-item counts. For a given order, count only weeks through its
    own week. No test targets or purchase frequencies enter promotion selection.
    """
    focal_ids = {int(order_id) for order_id in focal_order_ids}
    if not focal_ids:
        raise ValueError("At least one focal Complete Journey order is required")
    order_store_week: dict[int, tuple[int, int]] = {}
    tx_cols = ["BASKET_ID", "STORE_ID", "WEEK_NO"]
    with pd.read_csv(
        raw_dir / "transaction_data.csv", usecols=tx_cols, chunksize=chunksize,
        dtype={"BASKET_ID": np.int64, "STORE_ID": np.int32, "WEEK_NO": np.int32},
    ) as chunks:
        for chunk in chunks:
            focal = chunk.loc[chunk["BASKET_ID"].isin(focal_ids), tx_cols].drop_duplicates()
            for basket, store, week in focal.itertuples(index=False, name=None):
                if order_store_week.setdefault(basket, (store, week)) != (store, week):
                    raise ValueError(f"Basket {basket} maps to multiple store-weeks")
    missing = focal_ids - order_store_week.keys()
    if missing:
        raise ValueError(f"{len(missing)} focal baskets lack a transaction store-week")

    items = pd.read_parquet(items_path, columns=["orig_product_id", "item_idx"])
    product_index = pd.Index(items["orig_product_id"])
    item_index = pd.Index(items["item_idx"])
    if not product_index.is_unique or not item_index.is_unique:
        raise ValueError("Complete Journey product and item IDs must map one-to-one")
    focal_pairs = pd.MultiIndex.from_tuples(sorted(set(order_store_week.values())))
    last_week = max(week for _, week in focal_pairs)
    if min(week for _, week in focal_pairs) < 0:
        raise ValueError("Focal store-weeks must have nonnegative week numbers")
    counts = np.zeros((last_week + 1, len(items)), dtype=np.uint32)
    exact: dict[tuple[int, int], set[int]] = defaultdict(set)
    with pd.read_csv(
        raw_dir / "causal_data.csv",
        usecols=["PRODUCT_ID", "STORE_ID", "WEEK_NO", "display", "mailer"],
        dtype={
            "PRODUCT_ID": np.int64, "STORE_ID": np.int32, "WEEK_NO": np.int32,
            "display": "string", "mailer": "string",
        },
        chunksize=chunksize,
    ) as chunks:
        for chunk in chunks:
            display = chunk["display"].fillna("0").str.strip()
            mailer = chunk["mailer"].fillna("0").str.strip()
            active = chunk.loc[
                chunk["WEEK_NO"].between(0, last_week)
                & (~display.isin(["", "0"]) | ~mailer.isin(["", "0"]))
            ]
            cols = product_index.get_indexer(active["PRODUCT_ID"])
            known = cols >= 0
            cols = cols[known]
            stores = active["STORE_ID"].to_numpy()[known]
            weeks = active["WEEK_NO"].to_numpy()[known]
            np.add.at(counts, (weeks, cols), 1)
            in_focal = pd.MultiIndex.from_arrays([stores, weeks]).isin(focal_pairs)
            for store, week, item in zip(stores[in_focal], weeks[in_focal], item_index.to_numpy()[cols[in_focal]]):
                exact[(int(store), int(week))].add(int(item))
    np.cumsum(counts, axis=0, dtype=counts.dtype, out=counts)
    return CompleteJourneyPromotions(order_store_week, dict(exact), item_index, counts)


def prepare_complete_journey_simulation_orders(
    pools_df: pd.DataFrame, masks_df: pd.DataFrame, orders_df: pd.DataFrame,
    users_df: pd.DataFrame, bct: BCTRecommender,
) -> pd.DataFrame:
    """Build panel (b) inputs from the Study 1 data and matching BCT checkpoint.

    Like slate generation, use histories ending before the focal order and
    fit expected target size and isotonic probabilities only on calibration
    users' validation orders. Run checkpoint inference on a compute node.
    """
    from slate_basket.calibration.isotonic import HitProbabilityCalibrator, raw_hit_probabilities
    from slate_basket.data.statistics import build_user_item_history

    keys = ["split", "mask_id", *ORDER_KEYS]
    cal_users = users_df.loc[users_df["val_role"].eq("calibration"), "user_id"]
    calibration = masks_df.loc[
        masks_df["split"].eq("val") & masks_df["mask_id"].eq(MAIN_MASK) & masks_df["user_id"].isin(cal_users)
    ]
    test = _test_main(masks_df)
    if calibration.empty or test.empty:
        raise ValueError("Section 8 requires calibration validation and focal test masks")
    calibrator = HitProbabilityCalibrator()
    calibrator.fit_expected_m(calibration["n_observed"].to_numpy(), calibration["n_target"].to_numpy())

    def score(masks: pd.DataFrame, include_val: bool) -> tuple[pd.DataFrame, np.ndarray, list[np.ndarray]]:
        rows = masks.merge(pools_df[[*keys, "candidate_pool"]], on=keys, how="left", validate="one_to_one")
        if rows["candidate_pool"].isna().any():
            raise ValueError("Section 8 masks must have their matching frozen candidate pools")
        histories = build_user_item_history(orders_df, include_val=include_val)
        logits = bct.score_batch_candidates(
            [histories.get(user, {}) for user in rows["user_id"]],
            rows["observed_items"].tolist(), rows["candidate_pool"].tolist(),
        )
        raw = [
            raw_hit_probabilities(scores, calibrator.get_expected_m(n_observed))
            for scores, n_observed in zip(logits, rows["n_observed"])
        ]
        return rows, logits, raw

    cal_rows, _, raw = score(calibration, include_val=False)
    labels = [
        np.isin(pool, targets) for pool, targets in zip(cal_rows["candidate_pool"], cal_rows["target_items"])
    ]
    calibrator.fit_isotonic(np.concatenate(raw), np.concatenate(labels))
    test_rows, logits, raw = score(test, include_val=True)
    sales = orders_df.loc[orders_df["split"].eq("test"), [*ORDER_KEYS, "items", "sales_values"]]
    test_rows = test_rows.merge(sales, on=ORDER_KEYS, how="left", validate="one_to_one")
    if test_rows["sales_values"].isna().any():
        raise ValueError("Section 8 test masks must have realized focal-order sales")
    test_rows["bct_scores"] = list(logits)
    test_rows["hit_probs"] = [calibrator.transform(probs) for probs in raw]
    values = []
    for row in test_rows.itertuples(index=False):
        by_item = dict(zip(row.items, row.sales_values, strict=True))
        values.append([by_item[item] for item in row.target_items])
    return test_rows.drop(columns=["items", "sales_values"]).assign(target_sales_values=values)


@dataclass
class _SimulationOrder:
    user_id: str
    order_id: str
    observed: list[int]
    pool: np.ndarray
    categories: np.ndarray
    probs: np.ndarray
    bct_rank: list[int]
    target_values: dict[int, float]


def _simulation_orders(
    orders: pd.DataFrame, item_to_category: Mapping[int, int], k: int,
) -> list[_SimulationOrder]:
    inputs = []
    for row in orders.itertuples(index=False):
        pool = np.asarray(row.candidate_pool, dtype=np.int64)
        logits = np.asarray(row.bct_scores, dtype=float)
        probs = np.asarray(row.hit_probs, dtype=float)
        if pool.ndim != 1 or logits.shape != pool.shape or probs.shape != pool.shape:
            raise ValueError("candidate_pool, bct_scores and hit_probs must be aligned 1D lists")
        observed = list(map(int, row.observed_items))
        unobserved = ~np.isin(pool, observed)
        pool, logits, probs = pool[unobserved], logits[unobserved], probs[unobserved]
        if len(set(pool)) != len(pool) or len(pool) < k:
            raise ValueError(f"Order {row.order_id} requires a distinct unobserved pool of at least k items")
        if not np.isfinite(logits).all() or not np.isfinite(probs).all() or ((probs < 0) | (probs > 1)).any():
            raise ValueError(f"Invalid BCT scores or calibrated probabilities on order {row.order_id}")
        targets = list(map(int, row.target_items))
        values = np.asarray(row.target_sales_values, dtype=float)
        if (
            not targets or len(set(targets)) != len(targets) or set(targets).intersection(observed)
            or values.shape != (len(targets),) or not np.isfinite(values).all() or (values < 0).any()
        ):
            raise ValueError(f"Order {row.order_id} requires distinct hidden targets with aligned sales values")
        if not set(targets).issubset(item_to_category):
            raise ValueError(f"Order {row.order_id} has missing target categories")
        inputs.append(_SimulationOrder(
            row.user_id, row.order_id, observed, pool,
            np.array([item_to_category[item] for item in pool], dtype=np.int64), probs,
            pool[np.argsort(-logits, kind="stable")].tolist(), dict(zip(targets, values.tolist())),
        ))
    return inputs


def run_promotional_slot_simulation(
    orders_df: pd.DataFrame,
    promotions: CompleteJourneyPromotions,
    item_to_category: Mapping[int, int],
    *,
    slates_path: Path,
    ar_gen: ARGenRecommender | ARCallback | None = None,
    ar_user_history: Mapping[str, Mapping[int, int]] | None = None,
    k: int = 10,
    promotional_slots_p: Sequence[int] = PROMOTIONAL_SLOTS,
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 202602,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Store counterfactual slates, then return per-order scores and panel (b).

    Test rows require candidate_pool, observed_items, target_items, bct_scores
    (raw ranking), hit_probs (calibrated, both aligned to candidate_pool), and
    target_sales_values (realized sales aligned to target_items). A callback
    receives (user_id, observed + forced, residual_pool, k - p) without
    labels or sales values. An AR-Gen model instead uses its batch API and
    requires pre-focal histories (pass ar_user_history for a loaded checkpoint).
    """
    budgets = sorted(set(promotional_slots_p))
    if not budgets or budgets[0] != 0 or budgets[-1] > k or k < 1:
        raise ValueError("Slot budgets must include 0 and be between 0 and k")
    orders = _order_index(_test_main(orders_df), "Promotional simulation").reset_index()
    if orders.empty:
        raise ValueError("No Complete Journey half_basket_main test orders for promotional simulation")
    inputs = _simulation_orders(orders, item_to_category, k)
    ar_model = ar_gen if hasattr(ar_gen, "generate_slates_batch") else None
    if ar_model is not None:
        histories = ar_user_history if ar_user_history is not None else ar_model.user_hist_freq
        if any(order.user_id not in histories for order in inputs):
            raise ValueError("AR-Gen requires pre-focal history for each test user")
    choices = [
        promotions.select(order.order_id, order.pool.tolist(), budgets[-1]) for order in inputs
    ]
    records = []
    for p in budgets:
        forced_sets = [items[:p] for items, _ in choices]
        remaining = [
            [i for i in order.pool.tolist() if i not in forced]
            for order, forced in zip(inputs, forced_sets)
        ]
        completions = [None] * len(inputs)
        if ar_gen is not None:
            conditioned = [order.observed + forced for order, forced in zip(inputs, forced_sets)]
            if ar_model is not None:
                # Reserve room for forced items when the observed encoder truncates O.
                max_obs = ar_model.cfg.max_obs
                if p > max_obs:
                    raise ValueError("AR-Gen observed context cannot hold all forced promotions")
                limit = max_obs - p
                conditioned = [
                    order.observed[:limit] + forced + order.observed[limit:]
                    for order, forced in zip(inputs, forced_sets)
                ]
                completions, _ = ar_model.generate_slates_batch(
                    [histories[order.user_id] for order in inputs], conditioned, remaining, k=k - p,
                )
            else:
                completions = [
                    ar_gen(order.user_id, obs, pool, k - p)
                    for order, obs, pool in zip(inputs, conditioned, remaining)
                ]
            if len(completions) != len(inputs) or any(slate is None for slate in completions):
                raise ValueError("AR-Gen must return one completion for every order")

        for order, forced, pool, completion, (_, n_exact) in zip(inputs, forced_sets, remaining, completions, choices):
            idx = {item: i for i, item in enumerate(order.pool)}
            forced_idx = np.array([idx[item] for item in forced], dtype=np.intp)
            slates = {
                "BCT": forced + [item for item in order.bct_rank if item not in forced][:k - p],
                "Coverage-Greedy": coverage_greedy_select(
                    order.pool, order.probs, order.categories, k=k, forced_items=forced,
                    forced_probs=order.probs[forced_idx], forced_categories=order.categories[forced_idx],
                ),
            }
            if completion is not None:
                slates["AR-Gen"] = forced + list(map(int, completion))
            for method, slate in slates.items():
                if len(slate) != k or len(set(slate)) != k or slate[:p] != forced or not set(slate[p:]).issubset(pool):
                    raise ValueError(f"{method} produced an invalid p={p} slate for order {order.order_id}")
                records.append({
                    "dataset": DATASET, "split": "test", "mask_id": MAIN_MASK,
                    "user_id": order.user_id, "order_id": order.order_id, "method": method,
                    "k": k, "p": p, "forced_items": forced, "exact_store_week_slots": min(p, n_exact),
                    "slate": slate,
                })
    slates_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_parquet(slates_path, index=False)
    scored = pd.read_parquet(slates_path)
    lookup = {(order.user_id, order.order_id): order.target_values for order in inputs}
    metrics = []
    for row in scored.itertuples(index=False):
        values = lookup[row.user_id, row.order_id]
        targets = set(values)
        metrics.append((
            catcov_at_k(row.slate, targets, item_to_category, k),
            revcov_at_k(row.slate, targets, values, k),
            sum(values.values()),
        ))
    scored[["catcov", "revcov", "sales_value"]] = metrics

    summaries = []
    scored_frames = []
    for method, frame in scored.groupby("method", sort=False):
        base = _order_index(frame.loc[frame["p"].eq(0)], f"{method} p=0")
        for p, scenario in frame.groupby("p", sort=True):
            scenario = _order_index(scenario, f"{method} p={p}")
            ci = _paired_ci(base["catcov"], scenario["catcov"], n_bootstrap, bootstrap_seed)
            scenario["loss_pp"] = (base["catcov"] - scenario["catcov"]) * 100
            scored_frames.append(scenario.reset_index())
            summaries.append({
                "method": method, "k": k, "p": int(p), "n_orders": len(scenario),
                "n_users": scenario.index.get_level_values("user_id").nunique(),
                "catcov": scenario["catcov"].mean(), "revcov": scenario["revcov"].mean(),
                "loss_pp": scenario["loss_pp"].mean(),
                "loss_ci_low": ci["ci_low"] * 100, "loss_ci_high": ci["ci_high"] * 100,
            })
    return pd.concat(scored_frames, ignore_index=True), pd.DataFrame(summaries)


def compute_conversion_sensitivity(
    per_order_df: pd.DataFrame, conversion_rates: Sequence[float] = CONVERSION_RATES,
) -> pd.DataFrame:
    """Apply hypothetical conversion to covered target dollars before averaging orders."""
    rates = tuple(conversion_rates)
    if not rates or not all(np.isfinite(rate) and 0 <= rate <= 1 for rate in rates):
        raise ValueError("Conversion rates must be finite and in [0, 1]")
    values = per_order_df.assign(recoverable_sales_value=per_order_df["sales_value"] * per_order_df["revcov"])
    rows = []
    for (method, p), frame in values.groupby(["method", "p"], sort=False):
        recoverable = float(frame["recoverable_sales_value"].mean())
        for rate in rates:
            expected = recoverable * rate
            rows.append({
                "method": method, "p": p, "conversion_rate": rate,
                "recoverable_sales_value_per_order": recoverable,
                "expected_incremental_revenue_per_order": expected,
                "expected_incremental_revenue_per_1000_orders": expected * 1000,
            })
    return pd.DataFrame(rows)


def plot_fig12_economic_value(
    revcov_summary: pd.DataFrame, promotional_summary: pd.DataFrame, out_path: Path,
) -> None:
    """Draw ISR-style paired bars and promotional-loss lines with percentile CIs."""
    import matplotlib.pyplot as plt

    from slate_basket.visualization.style import LEVEL_COLORS, apply_isr_style

    data = revcov_summary.set_index("method")
    methods = [method for method in FOCAL_METHODS if method in data.index]
    ks = set(revcov_summary["k"]) | set(promotional_summary["k"])
    if len(ks) != 1:
        raise ValueError("Figure 12 requires a common slate size across panels")
    k = next(iter(ks))
    with plt.rc_context():
        apply_isr_style()
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10.2, 3.9), layout="constrained")
        try:
            x = np.arange(len(methods))
            colors = [LEVEL_COLORS[FOCAL_METHODS[method]] for method in methods]
            ax_a.bar(x - 0.19, 100 * data.loc[methods, "recall"], width=0.36,
                     color="white", edgecolor=colors, hatch="///", label=f"Recall@{k}")
            ax_a.bar(x + 0.19, 100 * data.loc[methods, "revcov"], width=0.36,
                     color=colors, label=f"RevCov@{k}")
            ax_a.set_xticks(x, methods, rotation=28, ha="right")
            ax_a.set(ylabel="Coverage (%)", title="(a) Revenue-weighted coverage")
            ax_a.legend(frameon=False)

            for method, rows in promotional_summary.groupby("method", sort=False):
                rows = rows.sort_values("p")
                color = LEVEL_COLORS[FOCAL_METHODS[method]]
                low, high = rows["loss_ci_low"], rows["loss_ci_high"]
                # Center error bars on the interval, and plot point estimates separately.
                ax_b.errorbar(rows["p"], (low + high) / 2, yerr=(high - low) / 2,
                              fmt="none", ecolor=color, capsize=3, alpha=0.8)
                ax_b.plot(rows["p"], rows["loss_pp"], marker="o", color=color, label=method)
            ax_b.axhline(0, color="0.5", linewidth=0.7, zorder=0)
            ax_b.set_xticks(sorted(promotional_summary["p"].unique()))
            ax_b.set(xlabel="Forced promotional slots", ylabel=f"CatCov@{k} loss (pp)",
                     title="(b) Opportunity cost of promotional slots")
            ax_b.legend(frameon=False)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, dpi=300)
        finally:
            plt.close(fig)


def run_economic_value_analysis(
    per_order_df: pd.DataFrame,
    simulation_orders: pd.DataFrame,
    raw_dir: Path,
    items_path: Path,
    out_table_dir: Path,
    *,
    out_slate_dir: Path,
    out_fig_dir: Path | None = None,
    ar_gen: ARGenRecommender | ARCallback | None = None,
    ar_user_history: Mapping[str, Mapping[int, int]] | None = None,
    k: int = 10,
    promotional_slots_p: Sequence[int] = PROMOTIONAL_SLOTS,
    conversion_rates: Sequence[float] = CONVERSION_RATES,
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 202602,
    chunksize: int = 250_000,
) -> dict:
    """Produce Figure 12, its source tables, and the conversion sensitivity.

    Pass one pool/seed of pre-scored slates (panel a) and aligned simulation
    inputs (panel b, see prepare_complete_journey_simulation_orders).
    For production, place out_slate_dir under outputs/slates.
    Panel (a) uses the input RevCov weights as supplied; panel (b) values hits
    at realized focal-order target sales. Neither estimates a causal lift.
    """
    revcov = compute_revcov_summary(per_order_df, k=k, n_bootstrap=n_bootstrap, bootstrap_seed=bootstrap_seed)
    scored_bct = _test_main(per_order_df).loc[lambda frame: frame["method"].eq("BCT")]
    if "k" in scored_bct:
        scored_bct = scored_bct.loc[scored_bct["k"].eq(k)]
    simulation_orders = _test_main(simulation_orders)
    if not _order_index(scored_bct, "BCT").index.equals(_order_index(simulation_orders, "Simulation").index):
        raise ValueError("Section 8 panels must use the same focal test orders")
    promotions = load_complete_journey_promotions(
        raw_dir, items_path, simulation_orders["order_id"].tolist(), chunksize=chunksize,
    )
    items = pd.read_parquet(items_path, columns=["item_idx", "category_id"])
    category = dict(zip(items["item_idx"], items["category_id"]))
    slates_path = out_slate_dir / "slates_sec8_promotional_slots.parquet"
    scored, promotional = run_promotional_slot_simulation(
        simulation_orders, promotions, category, slates_path=slates_path, ar_gen=ar_gen,
        ar_user_history=ar_user_history, k=k, promotional_slots_p=promotional_slots_p,
        n_bootstrap=n_bootstrap, bootstrap_seed=bootstrap_seed,
    )
    conversion = compute_conversion_sensitivity(scored, conversion_rates)
    out_table_dir.mkdir(parents=True, exist_ok=True)
    out_fig_dir = out_table_dir if out_fig_dir is None else out_fig_dir
    paths = {
        "revcov_table": out_table_dir / "table_sec8_revcov.csv",
        "promotional_slots_table": out_table_dir / "table_sec8_promotional_slots.csv",
        "conversion_sensitivity_table": out_table_dir / "table_sec8_conversion_sensitivity.csv",
        "figure": out_fig_dir / "fig12_revenue_and_promotional_slots.png",
        "promotional_slates": slates_path,
    }
    revcov.to_csv(paths["revcov_table"], index=False)
    promotional.to_csv(paths["promotional_slots_table"], index=False)
    conversion.to_csv(paths["conversion_sensitivity_table"], index=False)
    plot_fig12_economic_value(revcov, promotional, paths["figure"])

    # Forced items are shared by all methods: do not count the same scenario repeatedly.
    forced = scored.loc[scored["method"].eq("BCT") & scored["p"].gt(0)]
    exact = forced["exact_store_week_slots"].eq(forced["p"])
    summary = {
        "dataset": DATASET, "mask_id": MAIN_MASK, "k": k,
        "n_test_orders": len(simulation_orders), "n_bootstrap": n_bootstrap, "bootstrap_seed": bootstrap_seed,
        "promotional_slots_p": sorted(map(int, promotional["p"].unique())),
        "methods_panel_a": revcov["method"].tolist(),
        "methods_panel_b": promotional["method"].unique().tolist(),
        "conversion_rates": list(map(float, conversion_rates)),
        "conversion_is_hypothetical": True,
        "exact_store_week_promo_rate": float(exact.mean()) if len(forced) else None,
        "exact_store_week_promo_rate_definition": "Fraction of order × positive-p scenarios with all slots exact",
        "exact_store_week_promo_rate_by_p": {
            str(int(p)): float(group.mean()) for p, group in exact.groupby(forced["p"])
        },
        "exact_store_week_slot_rate": float(forced["exact_store_week_slots"].sum() / forced["p"].sum())
        if len(forced) else None,
        "fallback_policy": "All-store promotion counts through each order's week, ties by ascending item_idx",
        "artifacts": {name: str(path) for name, path in paths.items()},
    }
    (out_table_dir / f"economic_value_summary_{DATASET}.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    return summary
