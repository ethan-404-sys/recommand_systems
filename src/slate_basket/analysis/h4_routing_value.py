"""Phase 10A: paired held-out H4 analyses from frozen seed-13 slates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import log_softmax

from slate_basket.data.statistics import build_user_item_history
from slate_basket.evaluation.metrics import catcov_at_k, recall_at_k, revcov_at_k

KEYS = ["user_id", "order_id"]
MASK = "half_basket_main"
POOL = "main_N200"
K = 10
BOOTSTRAPS = 2000
BOOT_SEED = 202602
RANDOM_DRAWS = 200
RANDOM_SEED = 202603
TIE_SEED = 202604
CALL_RATES = (0.05, 0.10, 0.20, 0.30)
CHEAP = ("Coverage-Greedy", "TIFU-KNN")
SFT, COVRL, RERANK = "LLM-SID-Gen", "LLM-SID-Gen+CovRL", "LLM-Rerank"
BASELINES = ("AR-Gen", *CHEAP, "BCT")
H4_METHODS = (*BASELINES, SFT, COVRL, RERANK)
VALUE_METHODS = (*CHEAP[::-1], "BCT", "AR-Gen", "Pairwise-Greedy", "MMR", "DPP", SFT, COVRL, RERANK, "Pool-prefix@10")
NOVELTY = ("Repeat", "New-Frequent", "New-Rare")
QUINTILES = tuple(f"Q{i}" for i in range(1, 6))
ROUTING_METRICS = ("catcov", "recall", "explore_recall")
FEATURES = ("history_order_count", "pool_repeat_share", "bct_pool_entropy")
POLICIES = ("policy_low_history", "policy_low_repeat_share", "policy_high_bct_entropy",
            "policy_composite_observable")
FULL, EXACT, FALLBACK = "full_sample", "exact_store_week_matched_subsample", "fallback_promo_subsample"
PRICE_ARMS = ("row_sales_mean_price", "train_only_unit_price")


def order_index(frame: pd.DataFrame) -> pd.DataFrame:
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError("Expected unique, non-null (user_id, order_id) keys")
    return frame.set_index(KEYS).sort_index()


def stored_top_k(frame: pd.DataFrame, k: int = K) -> pd.Series:
    """Use a frozen slate prefix; Phase 3 stores K=20 while L5 stores K=10."""
    for slate, declared in zip(frame["slate"], frame["k"], strict=True):
        if declared < k or len(slate) != declared or len(set(slate)) != declared:
            raise ValueError("Short, duplicate-item or length-mismatched stored slate")
    return frame["slate"].map(lambda slate: slate[:k])


def prefocal_history(orders: pd.DataFrame, *, split: str) -> tuple[dict, pd.Series]:
    """Repo convention: prior orders (val: train; test: train + val), not distinct items."""
    if split not in ("val", "test"):
        raise ValueError("Expected a focal val or test split")
    include_val = split == "test"
    allowed = ["train", "val"] if include_val else ["train"]
    prior = orders.loc[orders["split"].isin(allowed), ["user_id", "split", "items"]]
    return build_user_item_history(prior, include_val), prior.groupby("user_id").size()


def routing_observation_cohorts(observations: pd.DataFrame, users: pd.DataFrame,
                                orders: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    obs = observations.merge(users[["user_id", "val_role"]], on="user_id", validate="many_to_one", how="left")
    val = obs.loc[obs["split"].eq("val") & obs["val_role"].eq("selection")]
    test = obs.loc[obs["split"].eq("test")]
    # build_masks_table excludes orders with fewer than two items. Such
    # validation users aren't replaced with test or another validation role.
    eligible_val = orders.loc[orders["split"].eq("val")
                              & orders["user_id"].isin(users.loc[users["val_role"].eq("selection"), "user_id"])]
    eligible_val = eligible_val.loc[eligible_val["items"].map(len).ge(2)]
    if not val["user_id"].is_unique or not order_index(val).index.equals(order_index(eligible_val).index):
        raise ValueError("Selection masks must match all mask-eligible validation orders")
    if not test["user_id"].is_unique or set(test["user_id"]) != set(users["user_id"]):
        raise ValueError("Main test masks must cover the full test cohort")
    return val, test


def history_quintiles(lengths: pd.Series) -> tuple[pd.Series, list[dict]]:
    """User-weighted empirical quintiles; right-closed cutpoints never split integer ties."""
    if lengths.empty or lengths.isna().any() or lengths.lt(0).any():
        raise ValueError("Expected nonnegative history lengths for a nonempty cohort")
    by_user = lengths.groupby(level="user_id")
    if not by_user.min().equals(by_user.max()):
        raise ValueError("A user must have a single history length within a cohort")
    users = by_user.first()
    cutpoints = np.quantile(users, (0.2, 0.4, 0.6, 0.8), method="inverted_cdf")
    codes = np.searchsorted(cutpoints, lengths, side="left")
    labels = pd.Series(np.asarray(QUINTILES)[codes], index=lengths.index)
    bounds = []
    for i, label in enumerate(QUINTILES):
        group = lengths[codes == i]
        bounds.append(dict(slice=label, lower_exclusive=int(cutpoints[i - 1]) if i else None,
                           upper_inclusive=int(cutpoints[i]) if i < 4 else None,
                           observed_min=int(group.min()) if len(group) else None,
                           observed_max=int(group.max()) if len(group) else None,
                           n_orders=len(group), n_users=group.index.get_level_values("user_id").nunique()))
    return labels, bounds


def popularity_cutoff(train_counts: np.ndarray) -> float:
    """Same threshold as TrainingStatistics.high_pop_mask (Table 6)."""
    positive = train_counts[train_counts > 0]
    if not len(positive):
        raise ValueError("Training popularity requires positive training item counts")
    return float(np.quantile(positive, 0.80))


def novelty_targets(targets, history, train_counts: np.ndarray, cutoff: float) -> tuple[set, set, set]:
    repeat = {item for item in targets if item in history}
    new = set(targets) - repeat
    frequent = {item for item in new if train_counts[item] >= cutoff}
    return repeat, frequent, new - frequent


def user_intervals(values: np.ndarray, index: pd.Index, *, seed: int = BOOT_SEED,
                   n_resamples: int = BOOTSTRAPS) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Percentile CI on user means; all columns share the same cluster resamples.

    Columns can be paired order-level differences. Work in small batches of
    multiplicities, not an (n_bootstrap, n_users, n_columns) indexed array.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if not len(index):
        missing = np.full(values.shape[1], np.nan)
        return missing, missing, missing, 0
    if len(index) != len(values) or not np.isfinite(values).all() or n_resamples < 1:
        raise ValueError("Bootstrap requires aligned, finite paired scores and positive resample count")
    users = pd.DataFrame(values).groupby(index.get_level_values("user_id"), sort=False).mean().to_numpy()
    n = len(users)
    rng = np.random.default_rng(seed)
    means = np.empty((n_resamples, users.shape[1]))
    chunk = min(64, max(1, 4_000_000 // n))
    for start in range(0, n_resamples, chunk):
        end = min(start + chunk, n_resamples)
        draws = rng.integers(n, size=(end - start, n), dtype=np.int32)
        counts = np.stack([np.bincount(draw, minlength=n) for draw in draws]).astype(float)
        means[start:end] = (counts @ users) / n
    low, high = np.quantile(means, [0.025, 0.975], axis=0)
    return users.mean(axis=0), low, high, n


def interval_columns(mean: float, low: float, high: float, prefix: str = "estimate") -> dict:
    return {prefix: mean, f"{prefix}_ci_low": low, f"{prefix}_ci_high": high}


def _require_alignment(index: pd.Index, *vectors: pd.Series) -> None:
    if not all(index.equals(v.index) for v in vectors):
        raise ValueError("Paired analysis requires identically ordered focal keys")


def history_novelty_table(targets: pd.Series, slates: dict, categories: dict, history: dict,
                          lengths: pd.Series, train_counts: np.ndarray) -> tuple[pd.DataFrame, dict]:
    _require_alignment(targets.index, lengths, *(slates[m] for m in H4_METHODS))
    labels, bounds = history_quintiles(lengths)
    cutoff = popularity_cutoff(train_counts)
    slices = [novelty_targets(t, history.get(u, {}), train_counts, cutoff)
              for u, t in zip(targets.index.get_level_values("user_id"), targets)]
    full_targets = targets.tolist()
    rows = []
    contrasts = [(method, ref) for method in (SFT, COVRL) for ref in BASELINES]
    contrasts.append((COVRL, SFT))
    groups = [
        ("history", label, np.flatnonzero(labels.to_numpy() == label), full_targets, bounds[i])
        for i, label in enumerate(QUINTILES)
    ]
    novelty_sizes = {}
    for i, label in enumerate(NOVELTY):
        sliced = [t[i] for t in slices]
        positions = np.flatnonzero([bool(t) for t in sliced])
        novelty_sizes[label] = dict(n_orders=len(positions), n_targets=sum(map(len, sliced)))
        groups.append(("novelty", label, positions, sliced, {}))
    for kind, label, positions, order_targets, bound in groups:
        sub_targets = [set(order_targets[i]) for i in positions]
        sub_index = targets.index[positions]
        n_targets = sum(map(len, sub_targets))
        metrics = {}
        for method in H4_METHODS:
            stored = slates[method].to_numpy()
            metrics[method] = np.array([
                (recall_at_k(stored[i], ts, K), catcov_at_k(stored[i], ts, categories, K))
                for i, ts in zip(positions, sub_targets)
            ]).reshape(-1, 2)
        comparisons = [(m, None) for m in H4_METHODS] + contrasts
        values = np.concatenate([metrics[m] if b is None else metrics[m] - metrics[b]
                                 for m, b in comparisons], axis=1)
        mean, low, high, n_users = user_intervals(values, sub_index)
        for j, (method, reference) in enumerate(comparisons):
            for offset, metric in enumerate(("recall", "catcov")):
                i = 2 * j + offset
                rows.append(dict(slice_type=kind, **bound, method=method, reference=reference,
                                 metric=metric, row_type="paired_delta" if reference else "method",
                                 annotation="Reference only: pool-order anchored" if method == RERANK else "",
                                 n_targets=n_targets, **interval_columns(mean[i], low[i], high[i])))
                rows[-1].update(slice=label, n_orders=len(positions), n_users=n_users,
                                train_popularity_cutoff=cutoff)
    return pd.DataFrame(rows), dict(
        history_definition="Number of prior orders (train+val for test); tied lengths stay together",
        quintiles=bounds, quintile_rule="Empirical inverse-CDF cutpoints; upper-inclusive; empty bins retained",
        train_popularity_cutoff=cutoff, novelty_sizes=novelty_sizes,
        novelty_definition="Repeat in train+val history; new frequent >= train positive item-count p80; else new rare",
        slice_denominator="Target items (or categories of target items) in slice; exclude empty order slices",
        reference_only=RERANK,
    )


def observable_features(observations: pd.DataFrame, history: dict, lengths: pd.Series,
                        score_candidates) -> pd.DataFrame:
    """Only explicitly projected H, O and candidate IDs reach the frozen scorer."""
    metadata = ["split", "val_role", *KEYS]
    x = observations.loc[:, [*metadata, "observed_items", "candidate_pool"]]
    result = x[metadata].copy()
    result[FEATURES[0]] = x["user_id"].map(lengths).fillna(0).astype(int)
    repeat = np.empty(len(x))
    entropy = np.empty(len(x))
    for start in range(0, len(x), 512):
        batch = x.iloc[start:start + 512]
        histories = [history.get(u, {}) for u in batch["user_id"]]
        pools = batch["candidate_pool"].tolist()
        if any(len(pool) < 2 for pool in pools):
            raise ValueError("BCT entropy requires nonempty fixed-width pools of at least two items")
        logits = np.asarray(score_candidates(histories, batch["observed_items"].tolist(), pools), dtype=float)
        if logits.shape != (len(batch), len(pools[0])) or not np.isfinite(logits).all():
            raise ValueError("Invalid BCT pool logits")
        log_p = log_softmax(logits, axis=1)
        entropy[start:start + len(batch)] = -(np.exp(log_p) * log_p).sum(axis=1) / np.log(logits.shape[1])
        repeat[start:start + len(batch)] = [sum(i in h for i in pool) / len(pool)
                                           for h, pool in zip(histories, pools)]
    return result.assign(pool_repeat_share=repeat, bct_pool_entropy=entropy)


@dataclass(frozen=True)
class RoutingFit:
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    cutoffs: dict[str, dict[float, tuple[float, float]]]
    n_selection: int


def _ordered_features(frame: pd.DataFrame) -> pd.DataFrame:
    return order_index(frame.loc[:, [*KEYS, *FEATURES]])


def _routing_scores(x: pd.DataFrame, mean: tuple, scale: tuple) -> np.ndarray:
    values = x.to_numpy(dtype=float) * [-1, -1, 1]  # higher score routes first
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite routing features")
    return np.column_stack((values, ((values - mean) / scale).mean(axis=1)))


def fit_routing_thresholds(features: pd.DataFrame) -> RoutingFit:
    selection = _ordered_features(features.loc[features["split"].eq("val") & features["val_role"].eq("selection")])
    n = len(selection)
    if not n:
        raise ValueError("Routing needs val_role=selection validation orders")
    signed = selection.to_numpy(dtype=float) * [-1, -1, 1]
    mean = tuple(signed.mean(axis=0))
    std = signed.std(axis=0)
    scale = tuple(np.where(std > 0, std, 1.0))
    scores = _routing_scores(selection, mean, scale)
    tie = np.random.default_rng(TIE_SEED).random(n)
    cutoffs = {}
    for policy, score in zip(POLICIES, scores.T, strict=True):
        rank = np.lexsort((tie, -score))
        cutoffs[policy] = {}
        for rate in CALL_RATES:
            count = int(np.floor(rate * n + 0.5))
            if not count:
                cutoff, tie_cutoff = np.nextafter(score.max(), np.inf), 0.0
            else:
                last = rank[count - 1]
                cutoff = score[last]
                tie_cutoff = tie[last] if count < n and score[rank[count]] == cutoff else 1.0
            cutoffs[policy][rate] = (float(cutoff), float(tie_cutoff))
    return RoutingFit(mean, scale, cutoffs, n)


def apply_routing_thresholds(features: pd.DataFrame, fit: RoutingFit) -> pd.DataFrame:
    """Apply frozen cutoffs; no top-r ranking or target access on test."""
    if features.empty or not features["split"].eq("test").all():
        raise ValueError("Expected only test observations for routing decisions")
    x = _ordered_features(features)
    tie = np.random.default_rng(TIE_SEED + 1).random(len(x))  # independent of selection ties
    decisions = {}
    for policy, score in zip(POLICIES, _routing_scores(x, fit.mean, fit.scale).T, strict=True):
        for rate, (cutoff, tie_cutoff) in fit.cutoffs[policy].items():
            decisions[policy, rate] = (score > cutoff) | ((score == cutoff) & (tie <= tie_cutoff))
    return pd.DataFrame(decisions, index=x.index)


def matched_random_weights(n: int, count: int, *, draws: int = RANDOM_DRAWS) -> np.ndarray:
    """Per-order inclusion frequency across deterministic exact-cardinality draws."""
    if not 0 <= count <= n or draws < 1:
        raise ValueError("Invalid random routing budget")
    if count in (0, n):
        return np.full(n, float(count > 0))
    rng = np.random.default_rng(np.random.SeedSequence([RANDOM_SEED, count]))
    hits = np.zeros(n, dtype=np.int32)
    for _ in range(draws):
        hits[rng.choice(n, count, replace=False)] += 1
    return hits / draws


def routing_scores(targets: pd.Series, slates: dict, categories: dict, history: dict) -> dict[str, np.ndarray]:
    """Outcome scoring runs after the decisions are fixed; Study 1 Explore excludes empty T-new."""
    _require_alignment(targets.index, *(slates[m] for m in (*CHEAP, COVRL)))
    all_targets = [set(t) for t in targets]
    new_targets = [t.difference(history.get(u, {})) for u, t in
                   zip(targets.index.get_level_values("user_id"), all_targets)]
    return {method: np.array([
        (catcov_at_k(slate, t, categories, K), recall_at_k(slate, t, K),
         recall_at_k(slate, new, K) if new else np.nan)
        for slate, t, new in zip(slates[method], all_targets, new_targets, strict=True)
    ]) for method in (*CHEAP, COVRL)}


def routing_frontier(decisions: pd.DataFrame, scores: dict, latencies: dict) -> pd.DataFrame:
    n = len(decisions)
    llm_p50 = latencies[COVRL]
    counts = {tuple(key): int(mask.sum()) for key, mask in decisions.items()}
    budgets = sorted(set(counts.values()) | {0, n})
    random = {count: matched_random_weights(n, count) for count in budgets}
    rows = []
    for cheap in CHEAP:
        cheap_values = scores[cheap]
        lift = scores[COVRL] - cheap_values
        specs = [
            ("all_cheap", 0.0, 0, random[0], None),
            ("all_llm", 1.0, n, random[n], None),
        ]
        # Emit one random row per matching policy/budget, using the same draws for identical counts.
        for (policy, nominal), count in counts.items():
            specs.extend([(policy, nominal, count, decisions[policy, nominal].to_numpy(), None),
                          ("random_routing", nominal, count, random[count], policy)])
        for metric_i, metric in enumerate(ROUTING_METRICS):
            valid = np.isfinite(cheap_values[:, metric_i])
            if not np.array_equal(valid, np.isfinite(scores[COVRL][:, metric_i])):
                raise ValueError("Routing arms disagree on eligible outcome orders")
            base = cheap_values[valid, metric_i]
            gain = lift[valid, metric_i]
            blocks = []
            for _, _, count, weight, _ in specs:
                routed_gain = weight[valid] * gain
                blocks.extend((base + routed_gain, routed_gain, (weight[valid] - random[count][valid]) * gain))
            mean, low, high, n_users = user_intervals(np.column_stack(blocks), decisions.index[valid])
            for j, (policy, nominal, count, _, matched_policy) in enumerate(specs):
                r = count / n
                row = dict(cheap_method=cheap, expensive_method=COVRL, policy=policy,
                           matched_policy=matched_policy, nominal_call_rate=nominal, realized_call_rate=r,
                           n_llm_calls=count, n_test_orders=n, n_orders=int(valid.sum()), n_users=n_users,
                           metric=metric, average_latency_ms_p50_proxy=(1 - r) * latencies[cheap] + r * llm_p50,
                           gpu_seconds_per_1000_orders_p50_proxy=r * llm_p50,
                           relative_gpu_cost=r)
                for offset, name in enumerate(("estimate", "delta_vs_all_cheap", "delta_vs_random")):
                    i = j * 3 + offset
                    row.update(interval_columns(mean[i], low[i], high[i], name))
                rows.append(row)
    return pd.DataFrame(rows)


def train_unit_prices(transactions: pd.DataFrame, orders: pd.DataFrame, items: pd.DataFrame) -> tuple[dict, dict]:
    """Mean valid line unit price, with median over valid train lines as fallback."""
    train = orders.loc[orders["split"].eq("train"), KEYS].rename(
        columns={"user_id": "household_key", "order_id": "BASKET_ID"}).astype("int64")
    # Join both identifiers; validation/test lines must not contribute even to the fallback.
    tx = transactions.merge(train, on=["household_key", "BASKET_ID"], validate="many_to_one")
    tx = tx.loc[np.isfinite(tx["QUANTITY"]) & np.isfinite(tx["SALES_VALUE"])
                & tx["QUANTITY"].gt(0) & tx["SALES_VALUE"].gt(0)].copy()
    tx["unit_price"] = tx["SALES_VALUE"] / tx["QUANTITY"]
    unit = tx["unit_price"]
    if unit.empty or not np.isfinite(unit).all():
        raise ValueError("No valid, finite training unit prices")
    fallback = float(unit.median())
    means = items["orig_product_id"].map(tx.groupby("PRODUCT_ID")["unit_price"].mean())
    return dict(zip(items["item_idx"], means.fillna(fallback), strict=True)), dict(
        global_train_median_unit_price=fallback, n_valid_train_transaction_lines=len(tx),
        n_items_using_fallback=int(means.isna().sum()),
        unit_price_definition="Per-item mean of SALES_VALUE / QUANTITY on positive train lines; "
                              "fallback is the median unit price over all such train lines",
    )


def price_sensitivity(targets: pd.Series, slates: dict, prices: dict[str, dict]) -> pd.DataFrame:
    _require_alignment(targets.index, *(slates[m] for m in VALUE_METHODS))
    if set(prices) != set(PRICE_ARMS):
        raise ValueError(f"Expected both price definitions: {PRICE_ARMS}")
    t_sets = [set(t) for t in targets]
    references = [np.array([revcov_at_k(s, t, prices[arm], K) for s, t in zip(slates["BCT"], t_sets)])
                  for arm in PRICE_ARMS]
    rows = []
    for method in VALUE_METHODS:
        scores = [np.array([revcov_at_k(s, t, prices[arm], K) for s, t in zip(slates[method], t_sets)])
                  for arm in PRICE_ARMS]
        values = np.column_stack([*scores, scores[0] - references[0], scores[1] - references[1], scores[1] - scores[0]])
        mean, low, high, n_users = user_intervals(values, targets.index)
        for i, arm in enumerate(PRICE_ARMS):
            row = dict(panel="A", method=method, price_source=arm, metric="revcov",
                       n_orders=len(targets), n_users=n_users)
            for j, name in [(i, "estimate"), (i + 2, "delta_vs_bct")]:
                row.update(interval_columns(mean[j], low[j], high[j], name))
            if i == 1:
                row.update(interval_columns(mean[4], low[4], high[4], "delta_vs_row_sales_mean_price"))
            rows.append(row)
    return pd.DataFrame(rows)


def promo_cohort_mask(exact_slots: pd.Series, p: int) -> dict[str, np.ndarray]:
    """Positive-p scenarios are exact iff every forced slot is a store-week match."""
    if p not in (1, 2, 3) or not exact_slots.isin(range(p + 1)).all():
        raise ValueError("Store-week audit requires an integer slot count in [0,p] at positive p")
    exact = exact_slots.eq(p).to_numpy()
    return {FULL: np.ones(len(exact), dtype=bool), EXACT: exact, FALLBACK: ~exact}


def promo_sensitivity(stored: pd.DataFrame, targets: pd.Series, realized_sales: pd.Series,
                      categories: dict) -> tuple[pd.DataFrame, dict]:
    _require_alignment(targets.index, realized_sales)
    if sorted(stored["p"].unique()) != [0, 1, 2, 3] or set(stored["method"]) != {"AR-Gen", "BCT", "Coverage-Greedy"}:
        raise ValueError("Section 8 requires all original promotion methods and p=0,1,2,3")
    t_sets = [set(t) for t in targets]
    realized = [dict(zip(t, v, strict=True)) for t, v in zip(targets, realized_sales, strict=True)]
    rows = []
    cohorts = {}
    audit = {}
    for method, group in stored.groupby("method"):
        scores = {}
        for p in range(4):
            frame = order_index(group.loc[group["p"].eq(p)])
            if not frame.index.equals(targets.index):
                raise ValueError(f"Section 8 {method} p={p} does not match the focal cohort")
            forced = [tuple(x) for x in frame["forced_items"]]
            exact = frame["exact_store_week_slots"]
            if not exact.isin(range(p + 1)).all() or any(
                len(s) != K or len(set(s)) != K or len(f) != p or tuple(s[:p]) != f
                for s, f in zip(frame["slate"], forced, strict=True)
            ):
                raise ValueError("Invalid stored promotion slate or exact-slot count")
            if p in audit and audit[p] != (forced, exact.tolist()):
                raise ValueError("Forced items and store-week audit must agree across methods")
            audit[p] = (forced, exact.tolist())
            if p and p not in cohorts:
                cohorts[p] = promo_cohort_mask(exact, p)
            scores[p] = np.array([
                (catcov_at_k(s, t, categories, K), revcov_at_k(s, t, weights, K))
                for s, t, weights in zip(frame["slate"], t_sets, realized, strict=True)
            ])
        for p, subsamples in cohorts.items():
            for name, mask in subsamples.items():
                baseline, treated = scores[0][mask], scores[p][mask]
                mean, low, high, n_users = user_intervals(
                    np.column_stack((baseline, treated, treated - baseline)), targets.index[mask])
                for j, metric in enumerate(("catcov", "revcov")):
                    for budget, offset in [(0, 0), (p, 2)]:
                        if budget == 0 and name == FULL and p != 1:
                            continue  # one p=0 row suffices for the entire cohort
                        i = offset + j
                        row = dict(panel="B", method=method, metric=metric, p=budget, cohort=name,
                                   cohort_reference_p=p if name != FULL else None,
                                   n_orders=int(mask.sum()), n_users=n_users,
                                   **interval_columns(mean[i], low[i], high[i]))
                        if budget:
                            row.update(interval_columns(mean[4 + j], low[4 + j], high[4 + j], "delta_vs_p0"))
                        elif n_users:
                            row.update(interval_columns(0.0, 0.0, 0.0, "delta_vs_p0"))
                        rows.append(row)
    counts = {p: {label: int(mask.sum()) for label, mask in masks.items()} for p, masks in cohorts.items()}
    return pd.DataFrame(rows), dict(
        promo_cohort_counts_by_p=counts,
        exact_store_week_rate=sum(c[EXACT] for c in counts.values()) / (3 * len(targets)),
        promo_definition="Stored store-week audit at each positive p; p=0 reuses that p's cohort for pairing",
        promo_revcov_definition="Section 8 realized focal-order target sales; descriptive, not causal",
    )
