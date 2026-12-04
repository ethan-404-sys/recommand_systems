"""Stage C compatibility grades, saved-slate metrics, and controlled comparisons."""

from __future__ import annotations

import copy
import math
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from time import perf_counter
from types import MappingProxyType

import numpy as np
import torch
from torch import nn

from slate_basket.calibration.workflow import calibrated_hit_probabilities, fit_fixed_temperature
from slate_basket.data.amazon_relational import CompatibilityOracle, TrainCompatibilityTable, _label_set, compare_interfaces
from slate_basket.evaluation.inference import holm_bonferroni, paired_user_bootstrap_ci
from slate_basket.evaluation.metrics import ndcg_at_k
from slate_basket.models.l3_rerank.coverage_greedy import coverage_greedy_select
from slate_basket.models.tokenizers.rq_vae import RQKMeansTokenizer

RELATION_DEFINITION = "section_7_4"


def classify_next_item_relation(anchor, target, oracle, item_leaf_map, complement_leaves_by_leaf):
    """Section 7.4 event label, independent of pair compatibility or the candidate pool.

    Leaves disambiguate dual-edge pairs. Raw oracle.relation remains available
    for diagnostics. Frozen slots should retain their own assigned relation.
    """
    source, dest = item_leaf_map.get(anchor), item_leaf_map.get(target)
    if not source or not dest or anchor == target:
        return "other"
    pair = anchor, target
    if source == dest:
        return "substitute" if pair in oracle.substitute_edges else "other"
    if (dest in complement_leaves_by_leaf.get(source, ()) and pair in oracle.complement_edges
            and oracle.specs_for(anchor) and oracle.specs_for(target)):
        return "complement"
    return "other"


@dataclass(frozen=True)
class PairGrade:
    grade: str
    mixed_parent_excluded: bool = False


class CompatibilityGrader:
    """Evaluation only. Mixed parents are not treated as negative gold pairs."""

    def __init__(self, compatibility_oracle: CompatibilityOracle):
        df = compatibility_oracle.metadata
        if not df.item_idx.is_unique:
            raise ValueError("Oracle must contain unique items")
        self._oracle = compatibility_oracle
        self._mixed = set(df.loc[df.mixed_parent, "item_idx"])

    def grade(self, anchor, candidate):
        if anchor in self._mixed or candidate in self._mixed:
            return PairGrade("unknown", mixed_parent_excluded=True)
        result = compare_interfaces(self._oracle.specs_for(anchor), self._oracle.specs_for(candidate))
        return PairGrade("unknown" if result is None else "compatible" if result else "incompatible")

    def pair_hard_interface_match(self, anchor, candidate, relation, item_leaf_map):
        """Unambiguous cross-leaf complement with known matching hard interfaces.

        Chemistry alone is not an interface. Grades exclude mixed parents and
        require all comparable dimensions to agree. This label is post-hoc.
        """
        a, b = item_leaf_map.get(anchor), item_leaf_map.get(candidate)
        if relation != "complement" or not a or not b or a == b:
            return False
        return self.grade(anchor, candidate).grade == "compatible"

    # Legacy pair-level API; never use this alias for the leaf strictness split.
    is_strict_complement = pair_hard_interface_match


@dataclass(frozen=True)
class LeafStrictnessFit:
    threshold: float | None
    strictness_by_leaf: Mapping[str, float]
    known_pairs_by_leaf: Mapping[str, int]


def fit_leaf_strictness_threshold(train_compat_table, item_leaf_map, complement_leaves_by_leaf):
    """Fit 1−pi_k over gradable train-item pairs in mapped cross-leaf slots.

    Every eligible anchor/candidate item pair has equal weight within the
    target leaf. Unknown pairs are excluded. The median weights each estimable
    target leaf once. Group identical interface signatures to avoid repeated
    comparisons without sampling or using any held-out or oracle attributes.
    """
    if not isinstance(train_compat_table, TrainCompatibilityTable):
        raise TypeError("Leaf strictness requires a train-text compatibility table")
    signatures = defaultdict(Counter)
    for item, attrs in train_compat_table.item_attributes.items():
        if attrs and (leaf := item_leaf_map.get(item)):
            signatures[leaf][tuple(sorted(attrs.items()))] += 1
    known, incompatible = Counter(), Counter()
    for source, targets in complement_leaves_by_leaf.items():
        for target in set(targets) - {source, None, ""}:
            for a, n_a in signatures.get(source, {}).items():
                a = dict(a)
                for b, n_b in signatures.get(target, {}).items():
                    match = compare_interfaces(a, dict(b))
                    if match is not None:
                        known[target] += n_a * n_b
                        incompatible[target] += n_a * n_b * (not match)
    by_leaf = {leaf: incompatible[leaf] / count for leaf, count in known.items()}
    threshold = float(np.median(list(by_leaf.values()))) if by_leaf else None
    return LeafStrictnessFit(threshold, MappingProxyType(by_leaf), MappingProxyType(dict(known)))


def strict_complement_leaf(relation, target_leaf, fit: LeafStrictnessFit):
    """Apply the frozen median split. None means a complement leaf was not estimable."""
    if relation != "complement":
        return False
    strictness = fit.strictness_by_leaf.get(target_leaf)
    return None if strictness is None or fit.threshold is None else strictness >= fit.threshold


def grade_gold_pair(compatibility_oracle, anchor_item, candidate_item) -> PairGrade:
    return CompatibilityGrader(compatibility_oracle).grade(anchor_item, candidate_item)


def _prefix(slate, k):
    if k < 1:
        raise ValueError("Compatibility metrics require positive K")
    items = list(slate[:k])
    if len(items) != len(set(items)):
        raise ValueError("Stored slate contains duplicate items")
    return items


def incompat_at_k(slate, anchor_item, grader, k=10):
    """Known-incompatible slots / K. Always read alongside Fill@K and Unknown@K."""
    return sum(grader.grade(anchor_item, i).grade == "incompatible" for i in _prefix(slate, k)) / k


def unknown_at_k(slate, anchor_item, grader, k=10):
    """Unknown occupied slots / K. Mixed-parent exclusions count as unknown; empty slots do not."""
    return sum(grader.grade(anchor_item, i).grade == "unknown" for i in _prefix(slate, k)) / k


def fill_at_k(slate, k=10):
    return len(_prefix(slate, k)) / k


def _accessory_leaves(anchor_item, item_leaf_map, complement_leaves_by_leaf):
    leaf = item_leaf_map.get(anchor_item)
    return set(complement_leaves_by_leaf.get(leaf, ())) - {leaf, None, ""}


@dataclass(frozen=True)
class StageCCandidatePools:
    native: tuple[int, ...]
    accessory_by_anchor_leaf: Mapping[str, tuple[int, ...]]

    def accessory(self, anchor, leaf_by_item):
        return self.accessory_by_anchor_leaf.get(leaf_by_item.get(anchor), ())


def freeze_stage_c_pools(item_leaf_map, complement_leaves_by_leaf, train_popularity, pool_size):
    """Distinct native recall pool and anchor-leaf accessory pools, frozen before scoring."""
    if pool_size < 1:
        raise ValueError("Stage C requires positive candidate pool size")

    def priority(i):
        return -train_popularity.get(i, 0), i

    ranked = sorted(item_leaf_map, key=priority)
    by_leaf = defaultdict(list)
    for i in ranked:
        leaf = item_leaf_map[i]
        if leaf and len(by_leaf[leaf]) < pool_size:
            by_leaf[leaf].append(i)
    anchor_pools = {
        leaf: tuple(sorted((i for accessory_leaf in set(leaves) - {leaf, "", None}
                            for i in by_leaf.get(accessory_leaf, ())), key=priority)[:pool_size])
        for leaf, leaves in complement_leaves_by_leaf.items()
    }
    return StageCCandidatePools(tuple(ranked[:pool_size]), MappingProxyType(anchor_pools))


def recommended_accessory_leaf_coverage_at_k(slate, anchor_item, item_leaf_map, complement_leaves_by_leaf, k=10):
    """Count distinct mapped leaves recommended in one slate, not multi-target hit coverage."""
    accessory_leaves = _accessory_leaves(anchor_item, item_leaf_map, complement_leaves_by_leaf)
    return len({item_leaf_map.get(i) for i in _prefix(slate, k)} & accessory_leaves)


def accessory_coverage_metric(source):
    if source == "preregistered":
        return "recommended_accessory_leaf_coverage_at_k"
    if source == "train_cross_leaf_cooc":
        return "cross_leaf_cooc_coverage_proxy"
    raise ValueError("Unknown Stage C accessory coverage source")


def score_stored_compatibility_slate(slate, anchor_item, target_item, grader, item_leaf_map,
                                     complement_leaves_by_leaf, k=10, *, coverage_source="preregistered"):
    """Evaluate one saved ordered slate across all Stage C metrics."""
    ranked = _prefix(slate, k)
    grades = [grader.grade(anchor_item, i) for i in ranked]
    return {
        "incompat_at_k": sum(g.grade == "incompatible" for g in grades) / k,
        "unknown_at_k": sum(g.grade == "unknown" for g in grades) / k,
        "fill_at_k": fill_at_k(ranked, k),
        "ndcg_at_k": ndcg_at_k(ranked, {target_item}, k),
        accessory_coverage_metric(coverage_source): recommended_accessory_leaf_coverage_at_k(
            ranked, anchor_item, item_leaf_map, complement_leaves_by_leaf, k),
        "mixed_parent_exclusions": sum(g.mixed_parent_excluded for g in grades),
    }


def r6a_excluded_items(anchor_item, candidate_pool, item_leaf_map, complement_leaves_by_leaf,
                       train_compat_table) -> set[int]:
    """Exclude only explicitly incompatible complements of the deployment-time anchor."""
    leaves = _accessory_leaves(anchor_item, item_leaf_map, complement_leaves_by_leaf)
    excluded = set()
    for i in candidate_pool:
        if item_leaf_map.get(i) not in leaves:
            continue
        known = (train_compat_table.get((anchor_item, i)) if isinstance(train_compat_table, Mapping)
                 else train_compat_table(anchor_item, i))
        if isinstance(known, (bool, np.bool_)) and not known:
            excluded.add(i)
    return excluded


@dataclass(frozen=True)
class BridgeCalibration:
    """One fixed-temperature isotonic fit, valid only for full candidate pools."""

    _fit: object

    def probabilities(self, raw_scores):
        return calibrated_hit_probabilities(self._fit, raw_scores, 0)


def fit_bridge_calibration(focal, scores, labels):
    """Use the existing workflow gate (distinct val/calibration users only)."""
    if "n_observed" not in focal or "n_target" not in focal:
        raise ValueError("Bridge calibration requires explicit next-item counts")
    if not focal.n_observed.eq(0).all() or not focal.n_target.eq(1).all():
        raise ValueError("Bridge calibration expects no observed set and one target")
    fit, report = fit_fixed_temperature(focal, scores, labels, source="Stage C")
    return BridgeCalibration(fit), report


@dataclass(frozen=True)
class BridgeArm:
    slate: tuple[int, ...]
    candidate_scores: Mapping[int, float]
    hit_probs: Mapping[int, float]
    latency_ms: float


def evaluate_r6a_cg_grid(anchor_item, candidate_pool, raw_scores, calibration: BridgeCalibration,
                         item_leaf_map, complement_leaves_by_leaf, train_compat_table, *, k=10):
    """2×2 factorial: freeze scores and calibrate once, before applying either plugin.

    Candidate input order is the common deterministic tie order, including ties
    introduced by isotonic calibration in CG. Empty filtered pools stay empty.
    No gold fields or evaluation targets are accepted by this function.
    """
    pool = list(candidate_pool)
    if len(pool) != len(set(pool)) or k < 1:
        raise ValueError("Bridge requires a unique frozen candidate pool and positive K")
    if not isinstance(calibration, BridgeCalibration):
        raise TypeError("Use a validation-only BridgeCalibration")
    if isinstance(raw_scores, Mapping):
        if set(raw_scores) != set(pool):
            raise ValueError("Raw score keys must equal the frozen candidate pool")
        raw = np.asarray([raw_scores[i] for i in pool], dtype=float)
    else:
        raw = np.asarray(raw_scores, dtype=float)
    if raw.shape != (len(pool),) or not np.isfinite(raw).all():
        raise ValueError("Every candidate needs a finite frozen raw score")
    probs = calibration.probabilities(raw) if pool else np.empty(0)
    if probs.shape != raw.shape or not np.isfinite(probs).all() or ((probs < 0) | (probs > 1)).any():
        raise ValueError("Invalid frozen calibration probabilities")
    arms = {}
    for name, r6a, cg in (("Top-K", False, False), ("CG-only", False, True),
                          ("R6a-only", True, False), ("R6a+CG", True, True)):
        start = perf_counter()
        masked = (r6a_excluded_items(anchor_item, pool, item_leaf_map, complement_leaves_by_leaf, train_compat_table)
                  if r6a else ())
        idx = [j for j, item in enumerate(pool) if item not in masked]
        if cg:
            category_ids = {}
            cats = [category_ids.setdefault(item_leaf_map.get(pool[j]), len(category_ids)) for j in idx]
            slate = tuple(coverage_greedy_select(np.asarray([pool[j] for j in idx], dtype=np.int64),
                                                 probs[idx], np.asarray(cats), k=k))
        else:
            slate = tuple(pool[j] for j in sorted(idx, key=lambda j: -raw[j])[:k])
        latency_ms = (perf_counter() - start) * 1000
        shared_scores = MappingProxyType({pool[j]: float(raw[j]) for j in idx})
        shared_probs = MappingProxyType({pool[j]: float(probs[j]) for j in idx})
        arms[name] = BridgeArm(slate, shared_scores, shared_probs, latency_ms)
    return arms


def _did_one(rows, n_resamples, seed):
    per_user = defaultdict(lambda: defaultdict(list))
    for row in rows:
        relation = row["relation"]
        if relation not in {"complement", "substitute"}:
            continue
        a, b = float(row["model"]), float(row["atomic_ref"])
        if not np.isfinite([a, b]).all():
            raise ValueError("Paired DiD requires finite outcomes")
        per_user[row["user_id"]][relation].append(a - b)
    # Per-user means inside relation strata; paired method/reference outcomes
    # never separate. A user found in both strata remains a single draw.
    users = np.asarray([(np.mean(v["complement"]) if "complement" in v else np.nan,
                         np.mean(v["substitute"]) if "substitute" in v else np.nan)
                        for v in per_user.values()], dtype=float).reshape(-1, 2)
    counts = np.isfinite(users).sum(axis=0)
    basic = {"n_users": len(users), "n_complement_users": int(counts[0]), "n_substitute_users": int(counts[1])}
    if not counts.all():
        return {**basic, "did": None, "se": None, "ci_low": None, "ci_high": None, "p_value": None}
    sums = np.nan_to_num(users)
    diff = float(np.diff(np.nanmean(users, axis=0))[0] * -1)
    groups = [np.flatnonzero(mask) for mask in
              (np.isnan(users[:, 0]), np.isnan(users[:, 1]), np.isfinite(users).all(axis=1))]
    rng = np.random.default_rng(seed)
    boot = np.empty(n_resamples)
    for start in range(0, n_resamples, 100):
        n = min(100, n_resamples - start)
        total = np.zeros((n, 2))
        for group in groups:
            if len(group):
                draws = rng.choice(group, size=(n, len(group)), replace=True)
                total += sums[draws].sum(axis=1)
        b = total / counts
        boot[start:start+n] = b[:, 0] - b[:, 1]
    if np.isfinite(users).all():
        ci = paired_user_bootstrap_ci(users[:, 0], users[:, 1], n_resamples=n_resamples, seed=seed)
    else:
        lo, hi = np.quantile(boot, [.025, .975])
        ci = {"se": float(boot.std(ddof=1)), "ci_low": float(lo), "ci_high": float(hi)}
    p = (1 + np.count_nonzero(np.abs(boot - diff) >= abs(diff))) / (n_resamples + 1)
    return {**basic, "did": diff, **{k: ci[k] for k in ("se", "ci_low", "ci_high")}, "p_value": float(p)}


def relation_difference_in_differences(contrasts, *, n_resamples=2000, seed=202602):
    """Model minus atomic-reference difference, on complements minus substitutes.

    Each mapping value supplies paired per-event records for one planned
    contrast. Bootstrap draws user clusters stratified by relation support
    (complement-only, substitute-only, both); Holm uses the full family.
    """
    if n_resamples < 2:
        raise ValueError("DiD requires at least two bootstrap resamples")
    results = {name: _did_one(rows, n_resamples, seed) for name, rows in contrasts.items()}
    adjusted = holm_bonferroni([np.nan if r["p_value"] is None else r["p_value"] for r in results.values()])
    for row, p in zip(results.values(), adjusted, strict=True):
        row["p_holm"] = None if np.isnan(p) else p
    return results


def report_h1a_native(rows, *, atomic_ref="sasrec_next", n_resamples=2000):
    """Summarize native Top-K. Leaf strictness and pair matching are independent strata."""
    by_model = defaultdict(dict)
    for row in rows:
        if row["pool"] != "native_next_item" or row["arm"] != "Top-K":
            raise ValueError("H1a accepts only native next-item Top-K slates")
        by_user = by_model[row["model"]]
        user = row["user_id"]
        if user in by_user:
            raise ValueError("Duplicate H1a user/model pair")
        by_user[user] = row
    atomic = by_model.get(atomic_ref)
    if not atomic:
        raise ValueError("H1a requires the frozen atomic reference")

    def in_group(row, group):
        if group == "pair_hard_interface_match":
            return row[group]
        if group in leaf_strata:
            return row["relation"] == "complement" and row["strict_complement_leaf"] is leaf_strata[group]
        return row["relation"] == group

    leaf_strata = {"strict_complement_leaf": True, "loose_complement_leaf": False, "unrated_complement_leaf": None}
    aligned = ("relation", "strict_complement_leaf", "pair_hard_interface_match", "target_in_pool")
    groups, contrasts = [], {}
    for model, by_user in sorted(by_model.items()):
        if by_user.keys() != atomic.keys() or any(
                any(row[key] != atomic[user][key] for key in aligned)
                for user, row in by_user.items()):
            raise ValueError("H1a requires aligned, shared-pool per-user evaluation")
        for group in ("substitute", "complement", "other", *leaf_strata, "pair_hard_interface_match"):
            selected = [r for r in by_user.values() if in_group(r, group)]
            reachable = sum(r["target_in_pool"] for r in selected)
            n = len(selected)
            groups.append({"model": model, "group": group, "n_events": n, "n_users": n,
                           "n_target_in_pool": reachable, "target_in_pool_rate": reachable / n if n else None,
                           "ndcg_at_k": sum(r["ndcg_at_k"] for r in selected) / n if n else None})
        if model != atomic_ref:
            for comp_group in ("complement", "strict_complement_leaf"):
                contrasts[f"{model}/{comp_group}_vs_substitute"] = [
                    {"user_id": user, "model": row["ndcg_at_k"], "atomic_ref": atomic[user]["ndcg_at_k"],
                     "relation": row["relation"]}
                    for user, row in by_user.items()
                    if row["relation"] == "substitute" or in_group(row, comp_group)
                ]
    return {"groups": groups, "did_reference": atomic_ref,
            "did_ndcg": relation_difference_in_differences(contrasts, n_resamples=n_resamples)}


def report_substitute_side(rows, *, n_resamples=2000):
    """Paired, same-model plug-in delta on substitutes in the native pool."""
    arms = ("Top-K", "R6a-only", "CG-only", "R6a+CG")
    by_arm = defaultdict(dict)
    models = set()
    for row in rows:
        if row["pool"] != "native_next_item" or row["arm"] not in arms:
            raise ValueError("Substitute-side control requires the native next-item grid")
        models.add(row["model"])
        if row["relation"] == "substitute":
            bucket = by_arm[row["model"], row["arm"]]
            if row["user_id"] in bucket:
                raise ValueError("Duplicate substitute-side user/model/arm")
            bucket[row["user_id"]] = row["ndcg_at_k"]
    output = []
    for model in sorted(models):
        base = by_arm[model, "Top-K"]
        for arm in arms[1:]:
            variant = by_arm[model, arm]
            if variant.keys() != base.keys():
                raise ValueError("Substitute-side comparison requires paired native slates")
            deltas = np.asarray([variant[user] - base[user] for user in base])
            ci = (paired_user_bootstrap_ci(deltas, n_resamples=n_resamples) if len(deltas)
                  else dict(mean=None, se=None, ci_low=None, ci_high=None))
            output.append({"model": model, "arm": arm, "reference_arm": "Top-K", "n_events": len(deltas),
                           "n_gains": int((deltas > 0).sum()), "n_losses": int((deltas < 0).sum()),
                           "n_ties": int((deltas == 0).sum()), **ci})
    return output


def _all_estimable(checks):
    return False if False in checks else None if not checks or None in checks else True


def assess_stage_c_scientific_acceptance(h1a, metrics, *, audit_verified,
                                         accessory_source=None, allow_cross_period_text=False, synthetic=False):
    """Evaluate preregistered gates independently of clean execution.

    Compare R6a with and without CG, within every model. Accessory-pool mean
    incompatibility must drop strictly where baseline incompatibility is
    measurable; fill must not drop for any paired request. Native substitute
    mean NDCG must not decrease. The 1e-12 floor treats floating-point noise
    as zero, not as a scientific margin or significance claim.
    """
    contrasts = list(h1a["did_ndcg"].values())
    support = defaultdict(dict)
    for row in h1a["groups"]:
        support[row["model"]][row["group"]] = row["n_target_in_pool"]
    h1a_estimable = bool(support and contrasts) and all(
        all(groups.get(key, 0) > 0 for key in ("substitute", "complement", "strict_complement_leaf"))
        for groups in support.values()
    ) and all(
        row["n_substitute_users"] > 0 and row["n_complement_users"] > 0 and row["did"] is not None
        for row in contrasts
    )
    buckets = defaultdict(dict)
    models = set()
    for row in metrics:
        model, pool, arm, user = (row[key] for key in ("model", "pool", "arm", "user_id"))
        models.add(model)
        if pool == "accessory_bridge" or (pool == "native_next_item" and row["relation"] == "substitute"):
            bucket = buckets[model, pool, arm]
            if user in bucket:
                raise ValueError("Duplicate Stage C scientific acceptance pair key")
            bucket[user] = row

    reduce_checks, fill_checks, substitute_checks = [], [], []
    for model in sorted(models):
        for base, masked in (("Top-K", "R6a-only"), ("CG-only", "R6a+CG")):
            for pool in ("accessory_bridge", "native_next_item"):
                left, right = buckets[model, pool, base], buckets[model, pool, masked]
                if left.keys() != right.keys():
                    raise ValueError("Scientific acceptance requires matched model/pool/arm requests")
                if pool == "accessory_bridge":
                    measured = any(r["incompat_at_k"] for rows in (left, right) for r in rows.values())
                    delta = math.fsum(left[u]["incompat_at_k"] - right[u]["incompat_at_k"] for u in left)
                    reduce_checks.append(delta / len(left) > 1e-12 if measured else None)
                    fill_checks.append(all(right[u]["fill_at_k"] >= left[u]["fill_at_k"] for u in left)
                                       if left else None)
                else:
                    deltas = [right[u]["ndcg_at_k"] - left[u]["ndcg_at_k"] for u in left]
                    substitute_checks.append(math.fsum(deltas) / len(deltas) >= -1e-12 if deltas else None)
    checks = {
        "h1a_estimable": h1a_estimable,
        "r6a_reduces_incompat": _all_estimable(reduce_checks),
        "r6a_preserves_fill": _all_estimable(fill_checks),
        "r6a_preserves_substitutes": _all_estimable(substitute_checks),
    }
    exploratory_reasons = [reason for blocked, reason in (
        (audit_verified is not True, "audit_not_verified"),
        (allow_cross_period_text, "cross_period_text"),
        (accessory_source != "preregistered", "accessory_leaves_not_preregistered"),
        (synthetic, "synthetic_run"),
    ) if blocked]
    passed = _all_estimable(list(checks.values())[1:]) if h1a_estimable and not exploratory_reasons else None
    return {**checks, "passed": passed, "exploratory_only": bool(exploratory_reasons),
            "exploratory_reasons": exploratory_reasons}


class FrozenDualTowerScorer:
    """Compare C(e) and Q_frz(e_hat) under an identical frozen scoring function."""

    def __init__(self, anchor_tower: nn.Module, candidate_tower: nn.Module):
        self.anchor_tower = copy.deepcopy(anchor_tower).eval().requires_grad_(False)
        self.candidate_tower = copy.deepcopy(candidate_tower).eval().requires_grad_(False)

    @torch.inference_mode()
    def score(self, anchor, candidates):
        a = self.anchor_tower(anchor)
        b = self.candidate_tower(candidates)
        return a @ b.transpose(-1, -2)

    def compare(self, anchor, candidates, reconstructed_anchor, reconstructed_candidates):
        continuous = self.score(anchor, candidates)
        quantized = self.score(reconstructed_anchor, reconstructed_candidates)
        if continuous.shape != quantized.shape or not continuous.numel():
            raise ValueError("Comparison A requires aligned, nonempty score arrays")
        if not torch.isfinite(continuous).all() or not torch.isfinite(quantized).all():
            raise FloatingPointError("Non-finite frozen relation scores")
        error = float((quantized - continuous).abs().max())
        if torch.equal(anchor, reconstructed_anchor) and torch.equal(candidates, reconstructed_candidates) and error != 0.0:
            raise AssertionError("Identity quantizer changed a frozen score")
        return {"C": continuous, "Q_frz": quantized, "max_abs_delta": error}


def residual_quantization_mse_curve(features, *, codebook_size=256, seed=13):
    """Comparison B dose diagnostic: four nested levels of one training fit."""
    tokenizer = RQKMeansTokenizer(4, codebook_size, seed=seed).fit(features)
    curve = tuple(tokenizer.training_mse_)
    if not np.isfinite(curve).all() or any(b > a for a, b in zip(curve, curve[1:])):
        raise AssertionError("Residual-training reconstruction MSE must not increase")
    return curve
