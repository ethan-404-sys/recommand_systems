"""Stage A1: paired diagnostics on frozen test slates and train-only history."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations, groupby
from operator import itemgetter

import numpy as np
import pandas as pd

from slate_basket.analysis import guidebook_h1h2 as guide
from slate_basket.evaluation.metrics import ndcg_at_k

K = 10
METRICS = ("Recall@10", "NDCG@10", "CatCov@10", "CoveredCategories@10")
RECALL, NDCG, CATCOV, COVERED = range(len(METRICS))
PREFIX = "Pool-prefix@10"
CG, BCT, TIFU, SID = "Coverage-Greedy", "BCT", "TIFU-KNN", "LLM-SID-Gen"
TIFU_CG = "TIFU-CG (isotonic, tifu_tie)"
TIFU_ARMS = (TIFU, "TIFU-CG (uncalibrated m-formula)", TIFU_CG, "TIFU-CG (isotonic, pool_tie)")
TOP = "LLM-Exact4Tok (Top-K)"
HYBRID_ARMS = (
    TOP, "LLM-Exact4Tok + CG (uncalibrated m-formula)",
    "LLM-Exact4Tok + CG (isotonic, llm_tie)", "LLM-Exact4Tok + CG (isotonic, pool_tie)",
)
STEP7_ARMS = (
    "arm_a_greedy_prefix_rep1p1", "arm_b_greedy_prefix_rep1p0", "arm_c_exact4tok_prefix_rep1p0",
    "arm_d_exact4tok_noprefix_rep1p0", "arm_e_covrl_greedy_prefix_rep1p0",
)
A, B, C, D, E = STEP7_ARMS
STEP7_METHODS = (*STEP7_ARMS, "arm_e0_covrl_greedy_prefix_rep1p1", BCT, CG, "AR-Gen")
REPRESENTATIVES = (BCT, CG, TIFU, TIFU_CG, "AR-Gen", "TIGER-Set", SID, "LLM-Rerank")


def aligned_positions(rows, focal, *, full=False):
    """Positions in focal in the original stored order, after one-to-one key validation."""
    expected, actual = guide.index_of(focal), guide.index_of(rows)
    positions = expected.get_indexer(actual)
    if not len(actual) or (positions < 0).any() or (full and len(actual) != len(expected)):
        raise ValueError("Stored input does not match its frozen test cohort")
    return positions


def ordered_subset(rows, focal, *, full=False):
    return np.sort(aligned_positions(rows, focal, full=full))


@dataclass(frozen=True)
class ScoredSlate:
    slots: np.ndarray
    metrics: np.ndarray

    def take(self, positions):
        return ScoredSlate(self.slots[positions], self.metrics[positions])


class SlateCohort:
    def __init__(self, focal, cats, *, split="test"):
        guide.index_of(focal)
        if not len(focal) or not focal["split"].eq(split).all() or not focal["mask_id"].eq(guide.MAIN).all():
            raise ValueError(f"Stage A1 requires nonempty frozen {split} half-basket masks")
        self.focal, self.cats = focal, cats
        self.targets = guide.target_sets(focal)["all"]
        self.target_cat_sizes = [len({cats[t] for t in target}) for target in self.targets]
        self.pooled_targets = []
        for obs, target, pool in zip(focal["observed_items"], self.targets, focal["candidate_pool"], strict=True):
            observed = set(obs)
            if not observed or len(observed) != len(obs) or observed & target or not observed <= cats.keys():
                raise ValueError("Invalid frozen observed/target mask")
            candidates = set(pool)
            if (len(candidates) < K or len(pool) != len(candidates) or observed & candidates
                    or not candidates <= cats.keys()):
                raise ValueError("Invalid frozen candidate pool")
            self.pooled_targets.append(target & candidates)
        self.pool = np.stack(focal["candidate_pool"])

    def take(self, positions):
        return SlateCohort(self.focal.iloc[positions].reset_index(drop=True), self.cats,
                           split=self.focal["split"].iat[0])

    def score(self, rows, methods, dataset):
        guide.require_metadata(rows, dataset=dataset, seed=guide.SEED, pool_id=guide.POOL)
        guide.check_slate_cohort(rows, self.focal, methods)
        result = {}
        for method, group in rows.groupby("method", sort=False):
            positions = aligned_positions(group, self.focal, full=True)
            if not group["k"].ge(K).all() or not group["slate"].str.len().ge(K).all():
                raise ValueError(f"{method}: incomplete K={K} slate")
            slots = np.stack([s[:K] for s in group["slate"]])[np.argsort(positions)]
            if method == PREFIX and not np.array_equal(slots, self.pool[:, :K]):
                raise ValueError("Stored Pool-prefix@10 differs from frozen pool order")
            result[method] = self.score_slots(slots, method)
        return result

    def score_slots(self, slots, method):
        # Bounded validation; no Python set for every method/order pair.
        for start in range(0, len(slots), 1024):
            stop = start + 1024
            top, pool = slots[start:stop], self.pool[start:stop]
            if (np.diff(np.sort(top, axis=1), axis=1) == 0).any():
                raise ValueError(f"{method}: duplicate stored slots")
            if not (top[:, :, None] == pool[:, None, :]).any(axis=2).all():
                raise ValueError(f"{method}: stored slot outside pool or observed-item leak")
        values = np.empty((len(slots), len(METRICS)))
        for i, (slate, target, n_cat) in enumerate(zip(slots.tolist(), self.targets, self.target_cat_sizes, strict=True)):
            hits = target.intersection(slate)
            covered = len({self.cats[t] for t in hits})
            values[i] = len(hits) / len(target), ndcg_at_k(slate, target, K), covered / n_cat, covered
        return ScoredSlate(slots, values)


def summary_rows(scored, focal, *, family, cohort):
    result = []
    for method, batch in scored.items():
        means = pd.DataFrame(batch.metrics).groupby(focal["user_id"].to_numpy(), sort=False).mean().mean()
        result.append(dict(family=family, cohort=cohort, method=method,
                           n_users=focal["user_id"].nunique(), n_orders=len(focal),
                           **dict(zip(METRICS, means, strict=True))))
    return pd.DataFrame(result)


def rank_rows(scored, focal):
    """One paired user draw for all formal methods and all metric pairs."""
    methods = guide.FORMAL
    ids = (RECALL, NDCG, CATCOV)
    matrix = np.column_stack([scored[method].metrics[:, j] for j in ids for method in methods])
    point, draws, n_users = guide.user_bootstrap(matrix, focal["user_id"], n_resamples=guide.N_BOOT)
    point = point.reshape(len(ids), len(methods))
    draws = draws.reshape(guide.N_BOOT, len(ids), len(methods))
    no_pop = [i for i, method in enumerate(methods) if method != "Pop"]
    rows = []
    for keep in (list(range(len(methods))), no_pop):
        for i, j in combinations(range(len(ids)), 2):
            rhos = guide._rho(draws[:, i, keep], draws[:, j, keep])
            stats = guide.interval(guide._rho(point[i, keep], point[j, keep]), rhos)
            stats.pop("p_value")
            rows.append(dict(metric_a=METRICS[ids[i]], metric_b=METRICS[ids[j]], n_methods=len(keep),
                             excludes_pop=len(keep) == len(no_pop), n_orders=len(focal), n_users=n_users,
                             n_resamples=guide.N_BOOT, valid_draws=int(np.isfinite(rhos).sum()), **stats))
    return pd.DataFrame(rows)


def cached_topk(rows, cohort, dataset):
    """Use cache only as attribution evidence; never substitute it for a scored slate."""
    guide.require_metadata(rows, dataset=dataset, pool_id=guide.POOL, seed=guide.SEED,
                           val_role="test", decoder="exact4tok_noprefix", repetition_penalty=1.0)
    positions = aligned_positions(rows, cohort.focal, full=True)
    rows = rows.iloc[np.argsort(positions)]
    pool = np.stack(rows["candidate_pool"])
    logp = np.stack(rows["logprobs"])
    if (not np.array_equal(pool, cohort.pool) or logp.shape != pool.shape
            or not np.isfinite(logp).all() or (logp > 1e-6).any()):
        raise ValueError("Misaligned pool or invalid cached exact log probabilities")
    return np.take_along_axis(pool, np.argsort(-logp, axis=1, kind="stable")[:, :K], axis=1)


STAGES = (
    "not_in_pool", "in_pool_low_exact_score", "missed_outside_prefix_exact_endpoint",
    "endpoint_hit_delta_vs_exact4tok", "missed_but_category_already_covered",
    "position_copying", "other_in_pool_miss", "hit_in_slate",
)


@dataclass(frozen=True)
class ExactReference:
    slots: np.ndarray
    source: str
    endpoint_context: str | None = None
    prefix_conditioned: bool = False

    def metadata(self):
        return dict(exact_source=self.source, exact_context=self.endpoint_context or "ranking_reference",
                    exact_reference_kind="prefix_conditioned_endpoint" if self.prefix_conditioned
                    else "static_no_prefix_ranking")

    def for_order(self, index):
        return dict(exact_top=self.slots[index], endpoint=self.endpoint_context is not None,
                    prefix_conditioned=self.prefix_conditioned)


def _target_stages(targets, pool, slate, cats, *, exact_top=None, endpoint=False,
                   prefix_conditioned=False, copied=False):
    """Partition actual hits and misses; exact endpoints never establish pure search loss."""
    if not targets:
        raise ValueError("The funnel denominator requires hidden targets")
    hits = targets.intersection(slate)
    hit_cats = {cats[item] for item in hits}
    if not isinstance(pool, (set, frozenset)):
        pool = set(pool)
    if not hits <= pool:
        raise ValueError("A hit outside the frozen pool cannot enter the funnel")
    top = None if exact_top is None else set(exact_top)
    labels = {}
    for t in targets:
        if t in hits:
            stage = "hit_in_slate"
        elif t not in pool:
            stage = "not_in_pool"
        elif top is not None and t not in top:
            stage = "missed_outside_prefix_exact_endpoint" if prefix_conditioned else "in_pool_low_exact_score"
        elif top is not None and endpoint:
            stage = "endpoint_hit_delta_vs_exact4tok"
        elif cats[t] in hit_cats:
            stage = "missed_but_category_already_covered"
        elif copied:
            stage = "position_copying"
        else:
            stage = "other_in_pool_miss"
        labels[t] = stage
    return labels, len(hits) - len(hit_cats), hits


def classify_order(targets, pool, slate, cats, **evidence):
    stages, duplicates, hits = _target_stages(targets, pool, slate, cats, **evidence)
    labels = Counter(stages.values())
    earliest = next(stage for stage in STAGES if labels[stage])
    return labels, earliest, duplicates, len(hits)


def rate_row(stage, count, denominator, unit, **extra):
    return dict(stage=stage, count=int(count), denominator=int(denominator), unit=unit,
                rate=float(count / denominator) if denominator and extra.get("applicable", True) else None, **extra)


def funnel_rows(cohort, scored, method, *, family, name, exact=None, prefix=None):
    """Counts have disjoint target/order denominators; auxiliary rates are separate."""
    slots = scored.slots
    context = dict(family=family, cohort=name, method=method, **(exact.metadata() if exact else {}),
                   n_users=cohort.focal["user_id"].nunique(), n_orders=len(slots),
                   n_targets=sum(map(len, cohort.targets)))
    matched = None if prefix is None else slots == prefix.slots
    copied = np.zeros(len(slots), dtype=bool) if matched is None else matched.all(axis=1)
    target_counts, order_counts = Counter(), Counter()
    duplicates = hit_slots = dup_orders = 0
    for i, slate in enumerate(slots):
        labels, earliest, dup, hits = classify_order(
            cohort.targets[i], cohort.pooled_targets[i], slate, cohort.cats,
            copied=copied[i], **(exact.for_order(i) if exact else {}),
        )
        target_counts.update(labels)
        order_counts[earliest] += 1
        duplicates += dup
        hit_slots += hits
        dup_orders += bool(dup)
    misses = context["n_targets"] - hit_slots
    if (target_counts["hit_in_slate"] != hit_slots
            or sum(count for stage, count in target_counts.items() if stage != "hit_in_slate") != misses):
        raise ValueError("Funnel target buckets do not reconcile with actual hits and misses")
    context.update(n_hits=hit_slots, n_misses=misses)
    applicability = {
        "in_pool_low_exact_score": exact is not None and not exact.prefix_conditioned,
        "missed_outside_prefix_exact_endpoint": exact is not None and exact.prefix_conditioned,
        "endpoint_hit_delta_vs_exact4tok": exact is not None and exact.endpoint_context is not None,
        "position_copying": prefix is not None,
    }
    rows = []
    for counts, unit, denominator in ((target_counts, "target", context["n_targets"]),
                                      (order_counts, "order", context["n_orders"])):
        if sum(counts.values()) != denominator:
            raise ValueError("Funnel buckets do not partition the denominator")
        rows.extend(rate_row(stage, counts[stage], denominator, unit, accounting="exclusive",
                             applicable=applicability.get(stage, True), **context) for stage in STAGES)
    rows.extend((
        rate_row("duplicate_hit_category_slots", duplicates, hit_slots, "hit_slot",
                 accounting="auxiliary", applicable=True, **context),
        rate_row("orders_with_duplicate_hit_category_slots", dup_orders, len(slots), "order",
                 accounting="auxiliary", applicable=True, **context),
    ))
    if matched is not None:
        rows.extend((
            rate_row("pool_prefix_exact_slot_matches", matched.sum(), matched.size, "slot",
                     accounting="auxiliary", applicable=True, **context),
            rate_row("pool_prefix_exact_order_matches", copied.sum(), len(slots), "order",
                     accounting="auxiliary", applicable=True, **context),
        ))
        for metric, loss in zip(METRICS, (scored.metrics < prefix.metrics - 1e-12).sum(axis=0), strict=True):
            rows.append(rate_row("loses_to_pool_prefix", loss, len(slots), "order", metric=metric,
                                 accounting="auxiliary", applicable=True, **context))
        for slot, count in enumerate(matched.sum(axis=0), 1):
            rows.append(rate_row("pool_prefix_slot_match_by_rank", count, len(slots), "slot",
                                 slot=slot, accounting="auxiliary", applicable=True, **context))
    return rows


@dataclass(frozen=True)
class Contrast:
    family: str
    cohort: str
    left: str
    right: str
    positions: np.ndarray
    candidate: ScoredSlate
    baseline: ScoredSlate


def rescue_rows(pair, focal, *, cg=False, exact=None):
    """Plug-in wins, ties and losses among paired orders, not counterfactual estimates."""
    a, b = pair.candidate.metrics, pair.baseline.metrics
    context = dict(family=pair.family, cohort=pair.cohort, method=pair.left, reference=pair.right,
                   n_orders=len(a), n_users=focal["user_id"].iloc[pair.positions].nunique(),
                   **(exact.metadata() if exact else {}),
                   accounting="paired_rescue", applicable=True)
    rows = []
    for j, metric in enumerate(METRICS):
        diff = a[:, j] - b[:, j]
        wins, losses = diff > 1e-12, diff < -1e-12
        rows.extend(rate_row(label, count, len(a), "paired_order", metric=metric, **context)
                    for label, count in (("rescue_success", wins.sum()), ("rescue_failure", losses.sum()),
                                         ("rescue_tie", len(a) - wins.sum() - losses.sum())))
        eligible = (b[:, CATCOV] < 1) if j == COVERED else (b[:, j] < 1 - 1e-12)
        rows.append(rate_row("rescue_given_baseline_headroom", (wins & eligible).sum(), eligible.sum(),
                             "paired_order_with_baseline_headroom", metric=metric, **context))
        if cg and j == COVERED:
            rows.append(rate_row("cg_rescue_rate", wins.sum(), len(a), "paired_order", metric=metric, **context))
    return rows


def stage_rescue_rows(pair, cohort, *, exact=None, prefix=None):
    """Count newly hit targets and category-gaining orders by baseline stage.

    The exact endpoint target row divides newly hit targets in that bucket by
    all baseline in-pool misses across paired orders, not just exact hits.
    Without endpoint evidence or an in-pool miss, that rate is N/A.
    """
    denominators = {"target": Counter(), "order": Counter()}
    rescued = {"target": Counter(), "order": Counter()}
    endpoint_stage = "endpoint_hit_delta_vs_exact4tok"
    has_endpoint = exact is not None and exact.endpoint_context is not None
    in_pool_misses = 0
    for i, pos in enumerate(pair.positions):
        target = cohort.targets[pos]
        base, new = pair.baseline.slots[i], pair.candidate.slots[i]
        stages, _, old_hits = _target_stages(
            target, cohort.pooled_targets[pos], base, cohort.cats,
            copied=prefix is not None and np.array_equal(base, prefix.slots[i]),
            **(exact.for_order(i) if exact else {}),
        )
        if has_endpoint:
            in_pool_misses += len(cohort.pooled_targets[pos] - old_hits)
        new_hits = target.intersection(new)
        order_stage = min(stages.values(), key=STAGES.index)
        denominators["order"][order_stage] += 1
        rescued["order"][order_stage] += pair.candidate.metrics[i, COVERED] > pair.baseline.metrics[i, COVERED]
        for item in target - old_hits:
            stage = stages[item]
            denominators["target"][stage] += 1
            rescued["target"][stage] += item in new_hits
    denominators["target"][endpoint_stage] = in_pool_misses
    return [
        rate_row("plug_in_rescue_from_baseline_stage", rescued[unit][stage], denominators[unit][stage],
                 ("paired_order" if unit == "order" else "baseline_in_pool_missed_target"
                  if stage == endpoint_stage else "baseline_missed_target"), baseline_stage=stage,
                 family=pair.family, cohort=pair.cohort, method=pair.left, reference=pair.right,
                 accounting="stage_conditional_rescue", applicable=denominators[unit][stage] > 0,
                 **(exact.metadata() if exact else {}), n_orders=len(pair.positions),
                 n_users=cohort.focal["user_id"].iloc[pair.positions].nunique())
        for unit in ("target", "order") for stage in STAGES
    ]


def representative_cases(pairs, cohort, limit=3):
    """Largest category changes, balanced by sign and deduplicated by order; no IDs exported."""
    candidates = []
    for comparison, pair in enumerate(pairs):
        delta = pair.candidate.metrics[:, COVERED] - pair.baseline.metrics[:, COVERED]
        for i in np.flatnonzero(delta):
            pos = int(pair.positions[i])
            candidates.append((-abs(delta[i]), comparison, pos, int(i), int(np.sign(delta[i]))))
    candidates.sort()
    cases, chosen = [], set()
    for desired_sign in (1, -1, 0):
        available = (x for x in candidates if x[2] not in chosen and (not desired_sign or x[4] == desired_sign))
        if len(cases) == limit or (best := next(available, None)) is None:
            continue
        _, comparison, pos, i, sign = best
        pair = pairs[comparison]
        chosen.add(pos)
        row = dict(case=f"case_{len(cases) + 1}", family=pair.family, cohort=pair.cohort,
                   method=pair.left, reference=pair.right, outcome="rescue_success" if sign > 0 else "rescue_failure",
                   n_observed=len(cohort.focal["observed_items"].iat[pos]), n_targets=len(cohort.targets[pos]),
                   n_target_categories=cohort.target_cat_sizes[pos],
                   n_targets_in_pool=len(cohort.pooled_targets[pos]))
        for suffix, batch in (("method", pair.candidate), ("reference", pair.baseline)):
            row.update({f"{metric}_{suffix}": value for metric, value in zip(METRICS, batch.metrics[i], strict=True)})
        cases.append(row)
    return cases


EX_ANTE, EX_POST = "ex_ante_observable", "ex_post_diagnostic"
FEATURES = {
    "trip_mission": ("trip_mission", EX_ANTE),
    "rel_obs_size": ("trip_mission", EX_ANTE),
    "obs_cat_span": ("trip_mission", EX_ANTE),
    "obs_coarse_span": ("trip_mission", EX_ANTE),
    "obs_coherence_ex_ante": ("co_purchase_coherence", EX_ANTE),
    "obs_to_target_lift_density_ex_post": ("co_purchase_coherence", EX_POST),
    "norm_target_cat_entropy_ex_post": ("co_purchase_coherence", EX_POST),
    "user_repeat_rate_train": ("repeat_replenishment", EX_ANTE),
    "obs_novel_share_ex_ante": ("repeat_replenishment", EX_ANTE),
    "replenishment_sync_ex_ante": ("repeat_replenishment", EX_ANTE),
    "obs_item_replenishment_sync_ex_ante": ("repeat_replenishment", EX_ANTE),
    "obs_category_replenishment_sync_ex_ante": ("repeat_replenishment", EX_ANTE),
    "insufficient_history": ("repeat_replenishment", EX_ANTE),
    "obs_within_cat_multiplicity": ("within_category_multiplicity", EX_ANTE),
    "obs_fine_to_coarse_ratio": ("within_category_multiplicity", EX_ANTE),
}


def category_associations(counts, pairs, n_orders, *, alpha=1.0, min_support=5):
    """Purchase-incidence log association with add-alpha on each 2x2 cell."""
    result = {}
    n = n_orders + 4 * alpha
    for (a, b), joint in pairs.items():
        if joint < min_support:
            continue
        pab = (joint + alpha) / n
        lift = pab / (((counts[a] + 2 * alpha) / n) * ((counts[b] + 2 * alpha) / n))
        result[a, b] = (lift, math.log(lift) / -math.log(pab))
    return result


def _coherence_features(observed, targets, cats, associations):
    def npmi(a, b):
        return associations.get((min(a, b), max(a, b)), (0.0, 0.0))[1] if a != b else 0.0

    oc, tc = (Counter(cats[i] for i in items) for items in (observed, targets))
    positive = [s for a, b in combinations(oc, 2) if (s := npmi(a, b)) > 0]
    cross = sum(n_o * n_t for a, n_o in oc.items() for b, n_t in tc.items() if npmi(a, b) > 0)
    n_target = len(targets)
    entropy = -sum((n / n_target) * math.log(n / n_target) for n in tc.values())
    return (sum(positive) / len(positive) if positive else 0.0,
            cross / (len(observed) * n_target), entropy / math.log(n_target) if n_target > 1 else 0.0)


def taxonomy_features(orders, focal, cats, coarse):
    """Compute history from train only; focal order sequence is context, not its items."""
    train = orders.loc[orders["split"].eq("train"), ["user_id", "order_seq", "items"]]
    if (train.empty or train[["user_id", "order_seq"]].isna().any().any()
            or train.duplicated(["user_id", "order_seq"]).any()):
        raise ValueError("Taxonomy requires unique train order sequences")
    if focal["order_seq"].isna().any():
        raise ValueError("Missing focal order sequence")
    global_mean = train["items"].str.len().mean()
    if not np.isfinite(global_mean) or global_mean <= 0:
        raise ValueError("Invalid train basket size")
    sequence = train.sort_values(["user_id", "order_seq"])
    by_user = {u: group for u, group in focal.groupby("user_id", sort=False).indices.items()}
    seen_users, category_counts, pair_counts = set(), Counter(), Counter()
    records = [None] * len(focal)

    def user_features(pos, n_orders, total_size, items, occurrences):
        row = focal.iloc[pos]
        observed = set(row["observed_items"])
        fine = {cats[x] for x in observed}
        broad = {coarse[x] for x in observed}
        mean_size = total_size / n_orders if n_orders >= 2 else global_mean
        relative = len(observed) / mean_size
        def due(first, last, n):
            return 0.7 <= (row["order_seq"] - last) * (n - 1) / (last - first) <= 1.5

        recurring = {c: due(*stats) for c, stats in occurrences.items() if stats[-1] >= 2}
        observed_recurring = [recurring[c] for c in fine if c in recurring]
        observed_item_due = [due(*items[x]) for x in observed if x in items and items[x][-1] >= 2]
        records[pos] = dict(
            # With a half-basket mask, 0.5 is the observed-size proxy for a typical full trip.
            trip_mission="stock_up" if relative >= 0.5 else "fill_in",
            rel_obs_size=relative, obs_cat_span=len(fine), obs_coarse_span=len(broad),
            user_repeat_rate_train=(sum(stats[-1] >= 2 for stats in items.values()) / len(items)
                                    if items else 0.0),
            obs_novel_share_ex_ante=len(observed.difference(items)) / len(observed),
            replenishment_sync_ex_ante=sum(recurring.values()) / len(recurring) if len(recurring) >= 2 else np.nan,
            obs_item_replenishment_sync_ex_ante=(sum(observed_item_due) / len(observed_item_due)
                                                 if observed_item_due else np.nan),
            obs_category_replenishment_sync_ex_ante=(sum(observed_recurring) / len(observed_recurring)
                                                     if observed_recurring else np.nan),
            insufficient_history=len(recurring) < 2,
            obs_within_cat_multiplicity=len(observed) / max(1, len(fine)),
            obs_fine_to_coarse_ratio=len(fine) / max(1, len(broad)),
        )

    for user, rows in groupby(sequence.itertuples(index=False, name=None), key=itemgetter(0)):
        seen_users.add(user)
        positions = by_user.get(user, ())
        n_orders = total_size = 0
        item_orders, occurrences = {}, {}
        for _, seq, items in rows:
            basket = set(items)
            if not basket:
                raise ValueError("Empty train basket")
            order_cats = sorted({cats[i] for i in basket})
            category_counts.update(order_cats)
            pair_counts.update(combinations(order_cats, 2))
            n_orders += 1
            total_size += len(basket)
            if len(positions):
                for history, values in ((item_orders, basket), (occurrences, order_cats)):
                    for value in values:
                        first, _, n = history.get(value, (seq, seq, 0))
                        history[value] = first, seq, n + 1
        for pos in positions:
            if focal["order_seq"].iat[pos] <= seq:
                raise ValueError("Train order sequence is not strictly before focal test")
            user_features(pos, n_orders, total_size, item_orders, occurrences)
    for user in by_user.keys() - seen_users:
        for pos in by_user[user]:
            user_features(pos, 0, 0, {}, {})
    associations = category_associations(category_counts, pair_counts, len(train))
    coherence_columns = ("obs_coherence_ex_ante", "obs_to_target_lift_density_ex_post",
                         "norm_target_cat_entropy_ex_post")
    for rec, obs, targets in zip(records, focal["observed_items"], focal["target_items"], strict=True):
        rec.update(zip(coherence_columns, _coherence_features(obs, targets, cats, associations), strict=True))
    return pd.DataFrame.from_records(records), dict(n_train_orders=len(train), n_supported_pairs=len(associations),
                                                    global_mean_train_basket_size=float(global_mean))


def feature_regimes(series):
    """Freeze full-test cutpoints, keep ties together; do not force four nonempty bins."""
    if series.name in ("trip_mission", "insufficient_history"):
        regimes = series.map({True: "insufficient_history", False: "sufficient_history"}) if (
            series.name == "insufficient_history") else series.copy()
        return regimes, []
    finite = series.dropna()
    cuts = np.unique(finite.quantile([0.25, 0.5, 0.75]).to_numpy()) if len(finite) else np.array([])
    cuts = cuts[cuts < finite.max()]  # a cut at max would create an empty last bin
    _, keep = np.unique(np.searchsorted(np.sort(finite), cuts, side="right"), return_index=True)
    cuts = cuts[keep]
    labels = np.full(len(series), "insufficient_history", dtype=object)
    valid = series.notna()
    labels[valid] = [f"Q{i + 1}" for i in np.searchsorted(cuts, series[valid], side="left")]
    return pd.Series(labels, index=series.index), cuts.tolist()


def taxonomy_rows(features, focal, pairs):
    """Paired percentile CIs; Holm across regimes for each feature/contrast/metric."""
    rows, regime_info = [], {}
    users = focal["user_id"].to_numpy()
    panels = defaultdict(list)
    for pair in pairs:
        panels[pair.family, pair.cohort].append(pair)
    for feature, (dimension, timing) in FEATURES.items():
        labels, cuts = feature_regimes(features[feature])
        counts = {key: int(count) for key, count in labels.value_counts().sort_index().items()}
        regime_info[feature] = dict(dimension=dimension, observability=timing, cutpoints=cuts, n_orders=counts)
        for panel in panels.values():
            positions = panel[0].positions
            if not all(np.array_equal(pair.positions, positions) for pair in panel):
                raise ValueError("Taxonomy panels must share an identical cohort")
            deltas = np.column_stack([x.candidate.metrics - x.baseline.metrics for x in panel])
            for regime in counts:
                use = labels.to_numpy()[positions] == regime
                n_orders = int(use.sum())
                if n_orders:
                    point, draws, n_users = guide.user_bootstrap(
                        deltas[use], users[positions][use], n_resamples=guide.N_BOOT,
                    )
                else:
                    point, draws, n_users = np.full(deltas.shape[1], np.nan), np.empty((0, deltas.shape[1])), 0
                for i, pair in enumerate(panel):
                    for j, metric in enumerate(METRICS):
                        col = i * len(METRICS) + j
                        rows.append(dict(
                            family="|".join((pair.family, pair.cohort, dimension, feature,
                                             f"{pair.left}-vs-{pair.right}", metric)),
                            # Keep full-test regimes in the family even when a probe has no rows there.
                            family_size=len(counts),
                            source=pair.family, cohort=pair.cohort, dimension=dimension,
                            feature=feature, observability=timing, regime=regime, method=pair.left,
                            reference=pair.right, metric=metric, n_orders=n_orders, n_users=n_users,
                            n_resamples=guide.N_BOOT if n_orders else 0,
                            **guide.interval(point[col], draws[:, col], test=True),
                        ))
    guide.adjust_rows(rows)
    return pd.DataFrame(rows), regime_info
