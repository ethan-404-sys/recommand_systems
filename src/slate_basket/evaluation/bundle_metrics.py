"""Stored-slate metrics, CPU rankers and paired inference for Steam bundles."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from slate_basket.data.steam_bundle import SteamBundleInstance, SteamBundleStats
from slate_basket.evaluation.inference import holm_bonferroni, paired_user_bootstrap_ci
from slate_basket.evaluation.metrics import ndcg_at_k, recall_at_k
from slate_basket.models.base import PredictionRequest

METHODS = ("Pop", "Cooc-KNN", "Cooc-MultiLabel-CG", "Pool-prefix@10")
METRICS = ("recall", "ndcg", "genre_coverage_hit_only", "genre_coverage_slate_union")
N_RESAMPLES = 2000
UNKNOWN_GENRE_DENOMINATOR = "Held-out target item occurrences across eligible bundle instances within each mask"
GROUP_ESTIMAND = (
    "Within each mask and metric, average evaluable instances within each split group, then weight the "
    "evaluable groups equally. A split group is a canonical member set or, in publisher-isolated mode, a "
    "connected component of shared explicit publishers and equal member sets. Unknown-only genre instances "
    "are excluded; groups with no evaluable instances do not contribute to that metric."
)
BOOTSTRAP_PROTOCOL = (
    "Pair on identical evaluable instance support. The point contrast subtracts the same equally weighted "
    "split-group arm means reported in the summary. Arm differences per split group feed 2000 paired "
    "percentile bootstrap draws for 95% CI. Two-sided cluster sign-flip test assumes "
    "exchangeable signs under the null: exact up to 15 nonzero groups, otherwise 2000 draws with +1 "
    "correction (unanimous nonzero signs use the exact tail). Holm over all method pairs, metrics and masks."
)


def _genre_union(items, item_genres):
    return {genre for item in items for genre in item_genres.get(item, ())}


def multilabel_genre_coverage_at_k(slate, targets, item_genres, k=10, *, mode="hit_only") -> float:
    """Fraction of known target genres covered; return NaN when none are known.

    ``hit_only`` counts genres only from exact held-out item hits. ``slate_union``
    also gives genre credit for non-hits, but only for genres found on targets.
    The denominator in either mode is the unique known genre union of all targets.
    """
    if mode not in {"hit_only", "slate_union"} or k < 0:
        raise ValueError("Unknown genre coverage mode or negative cutoff")
    targets = set(targets)
    known = _genre_union(targets, item_genres)
    if not known:
        return math.nan
    prefix = set(slate[:k])
    if mode == "hit_only":
        prefix &= targets
    return len(_genre_union(prefix, item_genres) & known) / len(known)


def coverage_greedy_multilabel_select(candidate_pool, item_probs, item_genres, k=10, *, tie_scores=None) -> list[int]:
    """Maximize exact marginal p_i * sum_g prod(selected j with g)(1-p_j).

    Probabilities must be finite in [0, 1]; missing probabilities are zero.
    Deduplicate the pool and fill even at zero gain (including unlabelled items).
    Ties use descending finite tie_scores (missing defaults to zero), then
    ascending numeric ID, independent of pool input order.
    """
    if k < 0:
        raise ValueError("Negative slate cutoff")
    probabilities = {item: float(value) for item, value in item_probs.items()}
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities.values()):
        raise ValueError("Item probabilities must be finite and in [0, 1]")
    remaining = set(candidate_pool)
    labels = {item: frozenset(item_genres.get(item, ())) for item in remaining}
    supplied = {} if tie_scores is None else tie_scores
    ties = {item: float(supplied.get(item, 0.0)) for item in remaining}
    if any(not math.isfinite(score) for score in ties.values()):
        raise ValueError("Tie scores must be finite")
    residual = {}
    slate = []
    for _ in range(min(k, len(remaining))):
        best = max(remaining, key=lambda item: (
            probabilities.get(item, 0.0) * math.fsum(residual.get(genre, 1.0) for genre in labels[item]),
            ties[item], -item,
        ))
        slate.append(best)
        remaining.remove(best)
        for genre in labels[best]:
            residual[genre] = residual.get(genre, 1.0) * (1.0 - probabilities.get(best, 0.0))
    return slate


def rank_bundle_request(request: PredictionRequest, stats: SteamBundleStats,
                        candidate_genres: Mapping[int, Iterable[str]]) -> dict[str, list[int]]:
    """Four @10 rankers on one GT-free request; candidate genres are catalog metadata.

    Pop and Cooc sort by descending frequency and neighborhood probability,
    respectively. Cooc ties use Pop then ascending ID; CG gain ties use Cooc rank
    (including its tie-breaks). Prefix is the first ten entries in shared pool order.
    """
    pool = request.candidate_pool
    if set(pool) & set(request.observed_items) or len(set(pool)) != len(pool):
        raise ValueError("Request pool contains observed or duplicated items")
    freq = stats.item_counts
    pop = sorted(pool, key=lambda item: (-freq.get(item, 0), item))
    probs = stats.cooc_probabilities(request)
    cooc = sorted(pool, key=lambda item: (-probs[item], -freq.get(item, 0), item))
    tie_scores = {item: -rank for rank, item in enumerate(cooc)}
    return {"Pop": pop[:10], "Cooc-KNN": cooc[:10],
            "Cooc-MultiLabel-CG": coverage_greedy_multilabel_select(pool, probs, candidate_genres,
                                                                    tie_scores=tie_scores),
            "Pool-prefix@10": pool[:10]}


@dataclass(frozen=True)
class BundleSlate:
    """Minimal stored-slate record; one immutable ranked list per method/instance."""

    instance_id: str
    method: str
    slate: tuple[int, ...]


def _validate_methods(methods):
    if not methods or len(set(methods)) != len(methods):
        raise ValueError("Expected a nonempty list of unique methods")


def _ordered_arm(frame):
    return frame.set_index("instance_id").sort_index()


def _arm_split_group_means(arm, metric, evaluable):
    return arm.loc[evaluable].groupby("split_group_id", sort=True)[metric].mean()


def _equal_group_mean(group_means):
    return float(group_means.to_numpy(dtype=float).mean()) if len(group_means) else math.nan


def evaluate_bundle_slates(
    slates: Iterable[BundleSlate], pairs: Sequence[tuple[SteamBundleInstance, PredictionRequest]],
    item_genres: Mapping[int, Iterable[str]], *, k: int = 10, methods: Sequence[str] = METHODS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score an exact stored-slate panel and summarize with equal split-group weights.

    Unknown genre rate is over held-out target item occurrences, including
    out-of-pool targets and repeated occurrences across bundles. Genre means
    exclude bundles with no known target genres; an empty mean is NaN, not zero.
    """
    _validate_methods(methods)
    instances = {instance.instance_id: (instance, request) for instance, request in pairs}
    if not pairs or len(instances) != len(pairs) or k < 1:
        raise ValueError("Expected unique, nonempty evaluation instances and a positive cutoff")
    if any(not instance.target_items or instance.mask_id != request.mask_id
           or not isinstance(instance.split_group_id, str) or not instance.split_group_id
           or not isinstance(instance.member_set_group_id, str) or not instance.member_set_group_id
           or set(instance.target_items) & set(request.observed_items) for instance, request in pairs):
        raise ValueError("Inconsistent evaluation labels, group keys or prediction requests")

    rows, seen = [], set()
    for record in slates:
        key = record.instance_id, record.method
        if record.instance_id not in instances or record.method not in methods or key in seen:
            raise ValueError("Unexpected or duplicate stored slate key")
        seen.add(key)
        instance, request = instances[record.instance_id]
        slate = record.slate
        selected = set(slate)
        if (len(selected) != len(slate) or selected & set(request.observed_items)
                or not selected.issubset(request.candidate_pool)):
            raise ValueError("Stored slate contains duplicate, observed or out-of-pool items")
        expected_len = min(k, len(request.candidate_pool))
        if len(slate) != expected_len:
            raise ValueError(f"Stored slate must have exact length {expected_len}; got {len(slate)}")
        targets = set(instance.target_items)
        rows.append({"instance_id": record.instance_id, "method": record.method,
                     "mask_id": instance.mask_id, "member_set_group_id": instance.member_set_group_id,
                     "split_group_id": instance.split_group_id,
                     "n_targets": len(targets),
                     "n_unknown_genre_targets": sum(not item_genres.get(item) for item in targets),
                     "recall": recall_at_k(slate, targets, k), "ndcg": ndcg_at_k(slate, targets, k),
                     **{f"genre_coverage_{mode}": multilabel_genre_coverage_at_k(slate, targets, item_genres, k,
                                                                                mode=mode)
                        for mode in ("hit_only", "slate_union")}})
    if len(seen) != len(pairs) * len(methods):
        raise ValueError("Missing stored slates for one or more method/instance pairs")
    scores = pd.DataFrame(rows)
    summaries = []
    for (mask, method), frame in scores.groupby(["mask_id", "method"], sort=True):
        n_targets = int(frame.n_targets.sum())
        n_unknown = int(frame.n_unknown_genre_targets.sum())
        arm = _ordered_arm(frame)
        means = {metric: _arm_split_group_means(arm, metric, arm[metric].notna()) for metric in METRICS}
        summaries.append({"mask_id": mask, "method": method, "k": k, "n_bundles": len(frame),
                          "n_member_set_groups": frame.member_set_group_id.nunique(),
                          "n_split_groups": frame.split_group_id.nunique(),
                          "n_evaluable_genre_bundles": int(frame.genre_coverage_hit_only.count()),
                          "n_evaluable_genre_split_groups": len(means["genre_coverage_hit_only"]),
                          "n_target_item_occurrences": n_targets, "n_unknown_genre_target_occurrences": n_unknown,
                          "unknown_genre_item_rate": n_unknown / n_targets,
                          **{metric: _equal_group_mean(means[metric]) for metric in METRICS}})
    return scores, pd.DataFrame(summaries)


def _two_sided_sign_flip(diff, seed):
    nonzero = diff[diff != 0]
    n = len(nonzero)
    if not n:
        return 1.0
    if np.all(nonzero > 0) or np.all(nonzero < 0):
        return math.ldexp(1.0, 1 - n)
    observed = abs(math.fsum(nonzero))
    tolerance = 8 * np.finfo(float).eps * math.fsum(abs(nonzero))
    if n <= 15:
        signs = np.zeros(1)
        for value in nonzero:
            signs = np.concatenate((signs + value, signs - value))
        return float(np.mean(np.abs(signs) >= observed - tolerance))
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(N_RESAMPLES // 100):
        signs = 2 * rng.integers(0, 2, size=(100, n), dtype=np.int8) - 1
        extreme += np.count_nonzero(np.abs((signs * nonzero).sum(axis=1)) >= observed - tolerance)
    return float((1 + extreme) / (1 + N_RESAMPLES))


def paired_bundle_contrasts(scores: pd.DataFrame, *, methods: Sequence[str] = METHODS,
                            seed: int = 202602) -> pd.DataFrame:
    """All unordered method pairs per mask and metric, reporting A minus B.

    Pair on instance ID before taking arm means within split groups. Group
    counts in each metric row refer to its paired support. Jointly missing
    genre pairs are omitted; asymmetric missingness is an error. The point
    estimate subtracts summary arm means; intervals and two-sided sign flips
    instead operate on paired split-group differences. Empty support has no CI or p.
    """
    _validate_methods(methods)
    if scores.empty or set(scores.method) != set(methods) or scores.duplicated(["method", "instance_id"]).any():
        raise ValueError("Expected a unique, complete set of scored methods and instances")
    keys = ["instance_id", "mask_id", "member_set_group_id", "split_group_id"]
    if not set(keys).issubset(scores.columns) or scores[keys].isna().any().any() or scores[keys].eq("").any().any():
        raise ValueError("Missing instance, mask, member-set or split group key")
    rows = []
    for mask, frame in scores.groupby("mask_id", sort=True):
        arms = {method: _ordered_arm(frame.loc[frame.method == method]) for method in methods}
        for method_a, method_b in combinations(methods, 2):
            a, b = arms[method_a], arms[method_b]
            if not a.index.equals(b.index) or not a[keys[2:]].equals(b[keys[2:]]):
                raise ValueError("Contrasts require identical instance, member-set and split group keys")
            for metric in METRICS:
                x, y = a[metric].to_numpy(dtype=float), b[metric].to_numpy(dtype=float)
                missing = np.isnan(x)
                if (np.any(np.isinf(x) | np.isinf(y)) or not np.array_equal(missing, np.isnan(y))
                        or (metric in METRICS[:2] and missing.any())):
                    raise ValueError("Contrasts require finite values or jointly missing genre pairs")
                means_a = _arm_split_group_means(a, metric, ~missing)
                means_b = _arm_split_group_means(b, metric, ~missing)
                diff = means_a.to_numpy(dtype=float) - means_b.to_numpy(dtype=float)
                ci = (paired_user_bootstrap_ci(diff, n_resamples=N_RESAMPLES, seed=seed) if len(diff) else
                      dict.fromkeys(("se", "ci_low", "ci_high"), math.nan))
                ci["mean"] = _equal_group_mean(means_a) - _equal_group_mean(means_b)
                rows.append({"mask_id": mask, "metric": metric, "method_a": method_a, "method_b": method_b,
                             "n_instance_pairs": int((~missing).sum()), "n_missing_pairs": int(missing.sum()),
                             "n_member_set_groups": a.member_set_group_id.loc[~missing].nunique(),
                             "n_split_groups": len(diff), "n_bootstrap_resamples": N_RESAMPLES if len(diff) else 0,
                             **ci, "p_value": _two_sided_sign_flip(diff, seed) if len(diff) else math.nan})
    adjusted = holm_bonferroni([row["p_value"] for row in rows])
    for row, p_holm in zip(rows, adjusted, strict=True):
        row["p_holm"] = p_holm
    return pd.DataFrame(rows)
