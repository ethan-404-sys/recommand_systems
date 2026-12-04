"""Controlled Stage D diagnostics; deployment effects are not compression or search losses."""

import argparse
import csv
import itertools
import json
import re
import stat
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from math import fsum, isfinite, log2
from operator import index
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import MappingProxyType


def _apportion(n, weights):
    import numpy as np

    expected = np.asarray(weights) * n / sum(weights)
    counts = np.floor(expected).astype(int)
    counts[np.argsort(-(expected - counts), kind="stable")[:n - counts.sum()]] += 1
    return counts


def _stratified_assign(strata, names, weights, rng):
    """Largest remainder inside strata, then minimum-distortion global reconciliation."""
    import numpy as np

    cohorts = [sorted(ids) for _, ids in sorted(strata.items())]
    sizes = np.asarray([len(ids) for ids in cohorts])
    expected = sizes[:, None] * np.asarray(weights) / sum(weights)
    counts = np.asarray([_apportion(size, weights) for size in sizes])
    remaining = _apportion(int(sizes.sum()), weights) - counts.sum(axis=0)
    while np.any(remaining):
        best = None
        for src in np.flatnonzero(remaining < 0):
            for dst in np.flatnonzero(remaining > 0):
                delta = (counts[:, dst] - expected[:, dst]) - (counts[:, src] - expected[:, src])
                delta[counts[:, src] == 0] = np.inf
                row = int(np.argmin(delta))
                candidate = (delta[row], row, src, dst)
                best = candidate if best is None else min(candidate, best)
        _, row, src, dst = best
        counts[row, src] -= 1
        counts[row, dst] += 1
        remaining[src] += 1
        remaining[dst] -= 1
    assignment = {}
    for ids, row in zip(cohorts, counts, strict=True):
        order = rng.permutation(ids)
        chunks = np.split(order, np.cumsum(row)[:-1])
        for name, chunk in zip(names, chunks, strict=True):
            assignment.update(dict.fromkeys(chunk, name))
    return assignment


def split_reference_parents_70_10_20(references, *, canonical_parents=None, seed=13):
    """Use canonical IDs only as grouping keys, never as columns in the model frame."""
    import numpy as np

    columns = ["leaf_category", "item_idx" if canonical_parents is not None else "parent_asin"]
    if (references.empty or any(col not in references for col in columns)
            or any(not isinstance(v, str) or not v.strip() for v in references.leaf_category)):
        raise ValueError("Reference rows require nonempty parent_asin and leaf_category")
    if canonical_parents is not None:
        parents = references.item_idx.map(canonical_parents)
    else:
        parents = references.get("oracle_parent_asin", references.parent_asin)
    if any(not isinstance(p, str) or not p.strip() for p in parents):
        raise ValueError("Every reference item requires a nonempty canonical parent")
    strata = defaultdict(list)
    for parent, leaves in references.leaf_category.groupby(parents, sort=True):
        strata[tuple(sorted(set(leaves)))].append(parent)
    rng = np.random.default_rng(seed)
    split = _stratified_assign(strata, ("train", "val", "test"), (70, 10, 20), rng)
    val_strata = {k: [p for p in v if split[p] == "val"] for k, v in strata.items()}
    val_strata = {k: v for k, v in val_strata.items() if v}
    roles = (_stratified_assign(val_strata, ("tuning", "calibration", "selection"), (40, 30, 30), rng)
             if val_strata else {})
    result = references.assign(split=parents.map(split), val_role=parents.map(lambda p: roles.get(p)))
    if (result.split.groupby(parents).nunique().max() != 1
            or (result.split.eq("val") != result.val_role.notna()).any()
            or result.val_role.groupby(parents).nunique().max() > 1):
        raise AssertionError("Parent overlap or nonexclusive validation roles")
    return result


RELATION_ENDPOINTS = ("substitute", "complement")


@dataclass(frozen=True)
class SlotPools:
    by_leaf: Mapping
    slots_by_anchor_leaf: Mapping

    def for_anchor(self, anchor, anchor_leaf):
        for relation, leaf in self.slots_by_anchor_leaf.get(anchor_leaf, ()):
            items = self.by_leaf[leaf]
            yield relation, leaf, tuple(i for i in items if i != anchor) if relation == "substitute" else items

    def as_dict(self):
        return {"by_leaf": dict(self.by_leaf), "slots_by_anchor_leaf": dict(self.slots_by_anchor_leaf)}


def freeze_ladder_slot_pools(leaves, accessory):
    """Use deployment-visible intent and only the fixed catalog/train leaf policy."""
    by_leaf = defaultdict(list)
    for item, leaf in sorted(leaves.items()):
        if isinstance(leaf, str) and leaf.strip():
            by_leaf[leaf].append(item)
    slots = {leaf: (("substitute", leaf), *(("complement", target) for target in sorted(
        set(accessory.get(leaf, ())).intersection(by_leaf).difference({leaf})))) for leaf in by_leaf}
    return SlotPools(MappingProxyType({leaf: tuple(ids) for leaf, ids in by_leaf.items()}), MappingProxyType(slots))


def _price(value):
    try:
        price = float(value)
    except (TypeError, ValueError):
        return None
    return price if isfinite(price) and price >= 0 else None


def fit_price_tiers(train_items, leaves, prices):
    """Operationalize 'tier match' as equal relative price tercile within each leaf.

    Freeze cutpoints using training items only. With missing prices or fewer
    than three distinct train prices, tier match is not evidenced.
    """
    import numpy as np

    observed = defaultdict(list)
    for item in set(train_items):
        if (price := _price(prices.get(item))) is not None:
            observed[leaves[item]].append(price)
    cuts = {leaf: tuple(map(float, np.quantile(values, [1 / 3, 2 / 3])))
            for leaf, values in observed.items() if len(set(values)) >= 3}
    return {item: int(np.searchsorted(cuts[leaf], price, side="right")) for item, leaf in leaves.items()
            if leaf in cuts and (price := _price(prices.get(item))) is not None}


class SlotGrader:
    """Evaluation-only gains: qualifying relation = 1, plus known tier match = 2."""

    def __init__(self, oracle, tiers):
        from slate_basket.evaluation.compatibility import CompatibilityGrader

        self.compatibility = CompatibilityGrader(oracle)
        self._substitutes = defaultdict(set)
        for anchor, item in oracle.substitute_edges:
            self._substitutes[anchor].add(item)
        self._tiers = tiers

    def gains(self, anchor, relation, pool):
        if relation == "substitute":
            # Substitutes use independent same-leaf graph evidence; unlike
            # accessories they need not physically mate with the reference.
            positives = (i for i in pool if i in self._substitutes.get(anchor, ()))
        elif relation == "complement":
            positives = (i for i in pool if self.compatibility.grade(anchor, i).grade == "compatible")
        else:
            raise ValueError("Unknown slot relation")
        tier = self._tiers.get(anchor)
        return {i: 1 + int(tier is not None and self._tiers.get(i) == tier) for i in positives}


def _dcg(gains, k):
    return fsum(gain / log2(rank + 2) for rank, gain in enumerate(itertools.islice(gains, k)))


def graded_slot_ndcg_at_k(slate, gains, k):
    """Normalize linear gains 0/1/2 by the best ranks in the same frozen slot."""
    ideal = _dcg(sorted(gains.values(), reverse=True), k)
    return _dcg((gains.get(i, 0) for i in slate), k) / ideal if ideal else None


@dataclass(frozen=True)
class CollisionBuckets:
    representative_sids: Mapping
    item_to_representative: Mapping
    buckets: Mapping
    collision_rate: float
    mean_bucket_size: float
    excess_item_rate: float

    def expand(self, scored_representatives, valid_pool, k):
        allowed = set(valid_pool)
        ranked = []
        for representative, score in scored_representatives:
            for item in self.buckets[representative]:
                if item in allowed:
                    ranked.append((item, score))
                    if len(ranked) == k:
                        return ranked
        return ranked[:k]


def expand_r0_collision_buckets(item_sids, *, expected_length=3):
    """Register each path once; always expand its members in ascending item_idx.

    Collision rate is the fraction of items in non-singleton buckets;
    excess_item_rate counts only items beyond each bucket's representative.
    Mean bucket size averages over all distinct paths.
    """
    if not item_sids or expected_length not in (3, 4):
        raise ValueError("Expected a nonempty catalog of three- or four-code SIDs")
    grouped = defaultdict(list)
    sids = {index(item): tuple(map(index, sid)) for item, sid in item_sids.items()}
    for item, sid in sorted(sids.items()):
        if item < 0 or len(sid) != expected_length or min(sid) < 0:
            raise ValueError(f"Expected {expected_length} codes without a disambiguation token")
        grouped[sid].append(item)
    members = {items[0]: tuple(items) for items in grouped.values()}
    reps = {item: representative for representative, items in members.items() for item in items}
    return CollisionBuckets(MappingProxyType({r: sids[r] for r in members}), MappingProxyType(reps),
                            MappingProxyType(members),
                            sum(len(g) for g in members.values() if len(g) > 1) / len(sids),
                            len(sids) / len(members), 1 - len(members) / len(sids))


def rank_candidate_buckets(backbone, request, buckets, *, k=10, beam_width=None, excluded_items=None):
    """Decode only the registered paths that still have members in the valid pool."""
    pool = request.candidate_pool
    if k < 1 or len(set(pool)) != len(pool):
        raise ValueError("Expected positive K and a duplicate-free frozen pool")
    reps = buckets.item_to_representative
    excluded = set() if excluded_items is None else set(excluded_items)
    valid = [i for i in pool if i not in excluded]
    rep_pool = sorted({reps[i] for i in valid})
    encoded = replace(request, history_items=[reps[i] for i in request.history_items], candidate_pool=rep_pool)
    if beam_width is None:
        scored = backbone.exact_score_candidates(encoded, k=k)
    else:
        scored = backbone.constrained_beam_search(encoded, k=k, beam_width=beam_width)
    return buckets.expand(scored, valid, k)


def decode_compatibility_arms(backbone, request, buckets, excluded_items, *, k=10, beam_width=20):
    """R2 untouched; R5 drops incompatible top-K items; R6a prunes before search."""
    baseline = rank_candidate_buckets(backbone, request, buckets, k=k, beam_width=beam_width)
    excluded = set(excluded_items)
    return {"R2": baseline, "R5": [row for row in baseline if row[0] not in excluded],
            "R6a": rank_candidate_buckets(backbone, request, buckets, k=k, beam_width=beam_width,
                                         excluded_items=excluded)}


COMPARISON_A_VARIANTS = ("identity", "R0", "R4_r0", "R4_r1", "R4_r2", "R4_r4")
_A_ARMS = ("C", "Q_frz", "Q_fit", "R")
_B_ARMS = ("G_exact", "G_B", "G_5B")


def diagnostic_slate_path(directory, seed, variant=None):
    stem = f"comparison_a_{seed}_{variant}" if variant is not None else f"comparison_b_{seed}"
    return directory / f"{stem}_slates.jsonl"


@dataclass(frozen=True)
class _WithoutAnchor(Sequence):
    items: tuple
    skip: int

    def __len__(self):
        return len(self.items) - 1

    def __getitem__(self, j):
        if isinstance(j, slice):
            return tuple(self[i] for i in range(*j.indices(len(self))))
        if j < 0:
            j += len(self)
        if not 0 <= j < len(self):
            raise IndexError(j)
        return self.items[j + (j >= self.skip)]


def diagnostic_slot_contexts(events, leaves, pools):
    """Enumerate all nonempty slots from the anchor and the frozen catalog policy."""
    for event in events:
        anchor = event.history[-1]
        for relation, leaf in pools.slots_by_anchor_leaf.get(leaves[anchor], ()):
            members = pools.by_leaf[leaf]
            pool = _WithoutAnchor(members, bisect_left(members, anchor)) if relation == "substitute" else members
            if pool:
                yield event, {"anchor": anchor, "candidates": pool, "relation": relation,
                              "slot_leaf": leaf, "event_id": event.user_id, "pool_id": f"diagnostic:{relation}:{leaf}"}


def diagnostic_labels(contexts, oracle, tiers, leaves, accessory):
    """Post hoc A/B cohort: never infer intent or applicability from test targets."""
    from slate_basket.evaluation.compatibility import classify_next_item_relation

    grader = SlotGrader(oracle, tiers)
    for n, (event, slot) in enumerate(contexts):
        anchor, target, relation = slot["anchor"], event.target_item, slot["relation"]
        gains = None
        if (leaves.get(target) == slot["slot_leaf"]
                and classify_next_item_relation(anchor, target, oracle, leaves, accessory) == relation
                and (relation != "complement" or grader.compatibility.pair_hard_interface_match(
                    anchor, target, relation, leaves))):
            candidate_gains = grader.gains(anchor, relation, slot["candidates"])
            if target in candidate_gains:
                gains = sorted(candidate_gains.items())
        yield {"slot": n, "gains": gains}


def read_diagnostic_labels(path):
    for n, row in enumerate(_jsonl_rows(path)):
        gains = row["gains"]
        if (row["slot"] != n or (gains is not None and (not gains
                or any(type(i) is not int or i < 0 or g not in (1, 2) for i, g in gains)
                or len(dict(gains)) != len(gains)))):
            raise ValueError("Invalid stored diagnostic relevance")
        yield None if gains is None else dict(gains)


def _slot_fields(slot):
    return {"n_candidates": len(slot["candidates"]), **{key: slot[key] for key in (
        "anchor", "relation", "event_id", "slot_leaf", "pool_id") if key in slot}}


def _load_json(text):
    def finite(value):
        result = float(value)
        if not isfinite(result):
            raise ValueError("Non-finite JSON value")
        return result

    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate JSON keys")
        return obj

    return json.loads(text, parse_constant=finite, parse_float=finite, object_pairs_hook=unique)


def _jsonl_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield _load_json(line)


def write_diagnostic_rows(path, rows):
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.writelines(json.dumps(row, allow_nan=False) + "\n" for row in rows)


def _persist_and_score(path, rows, score):
    if path is None:
        with TemporaryDirectory(prefix="stage_d_slates_") as temp:
            return _persist_and_score(Path(temp) / "slates.jsonl", rows, score)
    write_diagnostic_rows(path, rows)
    return score(path)


def _read_slate_arms(path, arm_key, arms, k):
    for expected_slot, (slot, group) in enumerate(itertools.groupby(_jsonl_rows(Path(path)), key=lambda r: r["slot"])):
        rows = list(group)
        if (slot != expected_slot or tuple(r[arm_key] for r in rows) != arms
                or any(not _valid_slate(r.get("slate"), k) for r in rows)):
            raise ValueError("Invalid, missing or duplicate stored diagnostic slate")
        yield rows


def _valid_slate(slate, k):
    return (isinstance(slate, list) and len(slate) <= k
            and all(type(item) is int and item >= 0 for item in slate) and len(slate) == len(set(slate)))


def comparison_a_slates(scorer, e, e_hat, slots, *, refitted_scorer=None, k=10, seed=13):
    import numpy as np
    import torch

    e, e_hat = torch.as_tensor(e), torch.as_tensor(e_hat)
    if e.ndim != 2 or not all(e.shape) or e.shape != e_hat.shape or k < 1:
        raise ValueError("Aligned nonempty embeddings and positive K required")
    identity = torch.equal(e, e_hat)
    rng = np.random.default_rng(seed)
    for slot_idx, slot in enumerate(slots):
        anchor, candidates = index(slot["anchor"]), list(map(index, slot["candidates"]))
        if (not candidates or len(set(candidates)) != len(candidates)
                or min(anchor, *candidates) < 0 or max(anchor, *candidates) >= len(e)):
            raise ValueError("Each Comparison A slot requires an anchor and distinct candidates")
        frozen = scorer.compare(e[anchor:anchor + 1], e[candidates], e_hat[anchor:anchor + 1], e_hat[candidates])
        scores = {key: frozen[key] for key in ("C", "Q_frz")}
        if refitted_scorer is not None:
            scores["Q_fit"] = refitted_scorer.score(e_hat[anchor:anchor + 1], e_hat[candidates])
        base = {"slot": slot_idx, **_slot_fields(slot)}
        for key, values in scores.items():
            if values.numel() != len(candidates) or not torch.isfinite(values).all():
                raise ValueError("Expected one finite score per slot candidate")
            ranking = sorted(zip(candidates, values.flatten().tolist(), strict=True), key=lambda p: (-p[1], p[0]))
            comparison = ({"identity_quantizer": identity, "max_abs_delta": frozen["max_abs_delta"]}
                          if key == "C" else {})
            yield {**base, "arm": key, "slate": [i for i, _ in ranking[:k]], **comparison}
        if refitted_scorer is not None:
            draw = rng.choice(sorted(candidates), size=min(k, len(candidates)), replace=False).tolist()
            yield {**base, "arm": "R", "slate": draw}


def score_stored_comparison_a(path, *, relevance, k=10):
    """Calculate compression loss solely from persisted ranks and graded labels."""
    rows = []
    identity = max_delta = None
    n_predicted = 0
    for arms, gains in zip(_read_slate_arms(path, "arm", _A_ARMS, k), relevance, strict=True):
        n_predicted += 1
        continuous = arms[0]
        identity = continuous["identity_quantizer"]
        if identity and (continuous["max_abs_delta"] != 0 or arms[0]["slate"] != arms[1]["slate"]):
            raise AssertionError("Identity quantization changed a stored score or ranking")
        max_delta = max(max_delta or 0, continuous["max_abs_delta"])
        if not gains or not any(gains.values()):
            continue
        metrics = {row["arm"]: graded_slot_ndcg_at_k(row["slate"], gains, k) for row in arms}
        loss = metrics["C"] - metrics["Q_frz"]
        headroom = metrics["C"] - metrics["R"]
        rows.append({**{key: continuous[key] for key in ("relation", "event_id") if key in continuous}, **metrics,
                     "absolute_loss": loss, "headroom": headroom,
                     "relative_loss": loss / headroom if headroom >= .05 else None,
                     "max_abs_delta": continuous["max_abs_delta"]})
    def summarize(subset):
        keys = ("C", "Q_frz", "Q_fit", "R", "absolute_loss", "headroom")
        averages = {key: _finite_mean(r[key] for r in subset) for key in keys}
        eligible = [r["relative_loss"] for r in subset if r["relative_loss"] is not None]
        headroom = averages["headroom"]
        return {**averages, "n_slots": len(subset), "n_low_headroom_slots": len(subset) - len(eligible),
                "relative_loss": averages["absolute_loss"] / headroom if headroom is not None and headroom >= .05 else None,
                "mean_slot_relative_loss": _finite_mean(eligible)}

    by_relation = {r: summarize([row for row in rows if row.get("relation") == r])
                   for r in sorted({row["relation"] for row in rows if "relation" in row})}
    return {**summarize(rows), "n_predicted_slots": n_predicted, "by_relation": by_relation, "identity_quantizer": identity,
            "max_abs_delta": max_delta, "slots": rows}


def evaluate_comparison_a(scorer, e, e_hat, slots, *, refitted_scorer, k=10, slate_path=None, seed=13):
    """Persist C, Q_frz, Q_fit and one seeded uniform without-replacement slate per slot."""
    slots = list(slots)
    rows = comparison_a_slates(scorer, e, e_hat, slots, refitted_scorer=refitted_scorer, k=k, seed=seed)
    return _persist_and_score(slate_path, rows, lambda path: score_stored_comparison_a(
        path, k=k, relevance=map(_slot_relevance, slots)))


def _slot_relevance(slot):
    return slot["gains"] if "gains" in slot else dict.fromkeys(slot.get("relevant") or (), 1)


CAPACITY_LENGTHS = (2, 3, 4)
CAPACITY_SIZES = (64, 128, 256, 512, 1024)
# Match the shared RQ assignment kernel's row blocks; do not lower its precision.
STAGE_D_RQ_BLOCK_ROWS = 4096


def _rq_slices(n_rows, block_rows):
    block_rows = index(block_rows)
    if n_rows < 1 or block_rows < 1:
        raise ValueError("RQ needs nonempty features and a positive row block size")
    for start in range(0, n_rows, block_rows):
        yield slice(start, min(start + block_rows, n_rows))


def fit_stage_d_rq(features, levels, size, *, seed, train_rows=None, block_rows=STAGE_D_RQ_BLOCK_ROWS):
    """Keep one float64 train residual; update and reduce it in bounded blocks.

    The sklearn fit still sees all training rows in their original order, with
    its normal private working copy. No sampled fit or float32 centroid search.
    """
    import numpy as np
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits

    from slate_basket.models.tokenizers.rq_vae import RQKMeansTokenizer

    book = RQKMeansTokenizer(levels, size, seed=seed)
    features = np.asarray(features)
    if features.ndim != 2 or not all(features.shape):
        raise ValueError("RQ-KMeans requires a finite nonempty feature matrix")
    rows = None if train_rows is None else np.asarray(train_rows, dtype=np.intp)
    n = len(features) if rows is None else len(rows)
    if n < size - 1:
        raise ValueError("Fewer training items than requested learned RQ-KMeans centroids")
    residual = np.empty((n, features.shape[1]), dtype=np.float64)
    for part in _rq_slices(n, block_rows):
        block = residual[part]
        block[:] = features[part if rows is None else rows[part]]
        if not np.isfinite(block).all():
            raise ValueError("RQ-KMeans requires a finite nonempty feature matrix")
    with threadpool_limits(limits=1):
        for level in range(levels):
            km = KMeans(n_clusters=size - 1, n_init=3, random_state=seed + level).fit(residual)
            centroids = np.vstack([np.zeros(residual.shape[1]), km.cluster_centers_])
            del km

            def updated_errors():
                for part in _rq_slices(n, block_rows):
                    block = residual[part]
                    block[:] = book._step(block, centroids)[1]
                    yield float(np.square(block).sum())

            book.codebooks_.append(centroids)
            book.training_mse_.append(fsum(updated_errors()) / residual.size)
    return book


def stage_d_rq_sids(book, features, depth, *, block_rows=STAGE_D_RQ_BLOCK_ROWS):
    """Emit integer SID tuples without materializing a full reconstruction."""
    sids = {}
    for part in _rq_slices(len(features), block_rows):
        codes, _ = book.transform(features[part], n_levels=depth)
        sids.update((i, tuple(path)) for i, path in enumerate(codes.tolist(), part.start))
    return sids


def stage_d_rq_reconstruct(book, features, depth, *, device="cpu", block_rows=STAGE_D_RQ_BLOCK_ROWS):
    """Use the shared float64 transform per block; only retain float32 on the scoring device."""
    import torch

    reconstructed = torch.empty(features.shape, dtype=torch.float32, device=device)
    for part in _rq_slices(len(features), block_rows):
        restored = book.reconstruct(features[part], n_levels=depth)
        reconstructed[part].copy_(torch.from_numpy(restored))
    return reconstructed


def stage_d_capacity_sizes(synthetic):
    return (2, 4) if synthetic else CAPACITY_SIZES


def capacity_slate_path(directory, seed, length, size):
    return diagnostic_slate_path(directory, seed, f"capacity_L{length}_K{size}")


def run_capacity_sweep(features, *, lengths=CAPACITY_LENGTHS, codebook_sizes=CAPACITY_SIZES, seed=13,
                       scorer=None, slots=None, catalog_features=None, k=10, slate_directory=None, relevance=None,
                       train_rows=None, continuous_features=None, block_rows=STAGE_D_RQ_BLOCK_ROWS):
    """Fit once per K. With no slate directory, score using slot labels after writing all ranks.

    Supplying a directory without explicit relevance is prediction-only even for labeled slots.
    """
    import numpy as np

    lengths = tuple(sorted(set(map(index, lengths))))
    sizes = tuple(sorted(set(map(index, codebook_sizes))))
    if not lengths or not sizes or not set(lengths) <= {2, 3, 4}:
        raise ValueError("Expected a nonempty L grid within {2, 3, 4} and a nonempty K grid")
    ranking = scorer is not None
    if ranking != (slots is not None) or (not ranking and any(
            value is not None for value in (slate_directory, relevance, continuous_features))):
        raise ValueError("Capacity ranking requires both a scorer and slots")
    if ranking and slate_directory is None:
        slots = list(slots)
        with TemporaryDirectory(prefix="stage_d_capacity_") as temp:
            return run_capacity_sweep(features, lengths=lengths, codebook_sizes=sizes, seed=seed, scorer=scorer,
                                      slots=slots, catalog_features=catalog_features, k=k,
                                      slate_directory=Path(temp),
                                      relevance=map(_slot_relevance, slots) if relevance is None else relevance,
                                      train_rows=train_rows, continuous_features=continuous_features, block_rows=block_rows)
    if ranking:
        import torch

        slots = list(slots)
        catalog_features = features if catalog_features is None else catalog_features
        device = next(scorer.anchor_tower.parameters(), torch.empty(0)).device
        catalog_features = np.asarray(catalog_features)
        continuous = torch.as_tensor(catalog_features if continuous_features is None else continuous_features,
                                     dtype=torch.float32, device=device)
        if continuous.shape != catalog_features.shape:
            raise ValueError("Continuous scoring tensor must align with the RQ catalog")
    records = []
    for size in sizes:
        book = fit_stage_d_rq(features, max(lengths), size, seed=seed, train_rows=train_rows, block_rows=block_rows)
        curve = book.training_mse_
        if not np.isfinite(curve).all() or any(b > a for a, b in itertools.pairwise(curve)):
            raise AssertionError("A nested RQ level increased training MSE")
        for length in lengths:
            records.append({"L": length, "K": size, "training_mse": curve[length - 1]})
            if ranking:
                reconstructed = stage_d_rq_reconstruct(book, catalog_features, length, device=device, block_rows=block_rows)
                write_diagnostic_rows(capacity_slate_path(slate_directory, seed, length, size),
                                      comparison_a_slates(scorer, continuous, reconstructed, slots, k=k))
                del reconstructed
    if relevance is not None:
        labels = list(relevance)
        score_stored_capacity_sweep(records, slate_directory, seed, lambda: iter(labels), k=k)
    return records


def score_stored_capacity_sweep(records, directory, seed, relevance, *, k=10):
    """Add endpoint compression estimates from the saved ranks and separately read labels."""
    for row in records:
        path = capacity_slate_path(directory, seed, row["L"], row["K"])
        groups = {relation: [] for relation in RELATION_ENDPOINTS}
        for arms, gains in zip(_read_slate_arms(path, "arm", _A_ARMS[:2], k), relevance(), strict=True):
            if gains and any(gains.values()):
                groups[arms[0]["relation"]].append(tuple(graded_slot_ndcg_at_k(a["slate"], gains, k) for a in arms))
        row["compression_by_relation"] = {relation: {
            "n_slots": len(values), "C": _finite_mean(c for c, _ in values),
            "Q_frz": _finite_mean(q for _, q in values), "C_minus_Q_frz": _finite_mean(c - q for c, q in values),
        } for relation, values in groups.items()}


def comparison_b_slates(backbone, requests, buckets, *, beam_width=20, k=10, slots=None):
    import torch

    if min(k, beam_width) < 1:
        raise ValueError("Expected nonempty aligned Comparison B requests and positive budgets")
    pairs = ((req, None) for req in requests) if slots is None else zip(requests, slots, strict=True)
    slot_idx = None
    for slot_idx, (req, slot) in enumerate(pairs):
        fields = {"event_id": req.order_id, "anchor": req.history_items[-1], "pool_id": req.pool_id,
                  "n_candidates": len(req.candidate_pool)}
        if slot is not None:
            expected = _slot_fields(slot)
            if (any(expected.get(key) != value for key, value in fields.items())
                    or not all(a == b for a, b in zip(req.candidate_pool, slot["candidates"], strict=True))):
                raise ValueError("Comparison B request does not match its frozen slot")
            fields = expected
        for label, width in zip(_B_ARMS, (None, beam_width, 5 * beam_width), strict=True):
            calls = [0]

            def count(_module, _args, _out, calls=calls):
                calls[0] += 1

            handles = [module.register_forward_hook(count) for module in (backbone.model.encoder, backbone.model)]
            try:
                if backbone.device.type == "cuda":
                    torch.cuda.synchronize(backbone.device)
                start = perf_counter()
                scores = rank_candidate_buckets(backbone, req, buckets, k=k, beam_width=width)
                if backbone.device.type == "cuda":
                    torch.cuda.synchronize(backbone.device)
                latency = (perf_counter() - start) * 1000
            finally:
                for handle in handles:
                    handle.remove()
            yield {"slot": slot_idx, **fields, "decoder": label, "beam_width": width,
                   "slate": [i for i, _ in scores], "scores": scores,
                   "forward_passes": calls[0], "latency_ms": latency}
    if slot_idx is None:
        raise ValueError("Expected nonempty Comparison B requests")


def score_stored_comparison_b(path, *, k=10, relevance=None):
    """Calculate search loss and missed-exact rate from the stored rankings only."""
    import numpy as np

    from slate_basket.evaluation.metrics import ndcg_at_k

    rows = []
    eligible_slots = 0
    stored = _read_slate_arms(path, "decoder", _B_ARMS, k)
    pairs = ((arms, None) for arms in stored) if relevance is None else zip(stored, relevance, strict=True)
    for arms, gains in pairs:
        exact = arms[0]
        eligible = relevance is None or bool(gains)
        eligible_slots += int(eligible)
        exact_items = set(exact["slate"])
        exact_ndcg = None
        for row in arms:
            items = row["slate"]
            if [i for i, _ in row["scores"]] != items:
                raise ValueError("Comparison B stored scores and ranks disagree")
            ndcg = (None if not gains else graded_slot_ndcg_at_k(items, gains, k) if isinstance(gains, Mapping)
                    else ndcg_at_k(items, set(gains), k))
            if row["decoder"] == "G_exact":
                exact_ndcg = ndcg
            rows.append({**row, "evaluation_eligible": eligible, "ndcg_at_k": ndcg,
                         "search_loss": exact_ndcg - ndcg if ndcg is not None else None,
                         "missed_exact_top_k_rate": len(exact_items.difference(items)) / len(exact_items)
                         if exact_items else None})
    summary = {}
    for label in _B_ARMS:
        selected = [row for row in rows if row["decoder"] == label and row["evaluation_eligible"]]
        lat = [row["latency_ms"] for row in selected]
        summary[label] = {"latency_p50_ms": float(np.quantile(lat, .50)) if lat else None,
                          "latency_p95_ms": float(np.quantile(lat, .95)) if lat else None,
                          "forward_passes": sum(row["forward_passes"] for row in selected),
                          **{key: _finite_mean(row[key] for row in selected)
                             for key in ("ndcg_at_k", "search_loss", "missed_exact_top_k_rate")}}
    return {"length_penalty": 0.0, "repetition_penalty": 1.0, "includes_eos": True,
            "n_predicted_slots": len(rows) // len(_B_ARMS), "n_slots": eligible_slots,
            "rows": rows, "summary": summary}


def evaluate_comparison_b(backbone, requests, buckets, *, beam_width=20, k=10, relevance=None, slate_path=None):
    """Persist exact, beam and wide-beam slates before scoring."""
    rows = comparison_b_slates(backbone, requests, buckets, beam_width=beam_width, k=k)
    return _persist_and_score(slate_path, rows, lambda path: score_stored_comparison_b(path, k=k, relevance=relevance))


DIAGNOSTIC_LABELS = "diagnostic_labels.jsonl"


def finish_ladder_diagnostics(args, stage, diagnostics, contexts, oracle, tiers, leaves, accessory):
    """Run only after Stage D has persisted every prediction, across all seeds and variants."""
    labels_path = stage / DIAGNOSTIC_LABELS
    write_diagnostic_rows(labels_path, diagnostic_labels(contexts, oracle, tiers, leaves, accessory))

    def relevance():
        return read_diagnostic_labels(labels_path)

    for trial in args.seeds:
        a = {}
        for variant in COMPARISON_A_VARIANTS:
            result = score_stored_comparison_a(diagnostic_slate_path(stage, trial, variant), relevance=relevance(), k=args.k)
            a[variant] = {key: value for key, value in result.items() if variant != "identity" or key != "slots"}
        diagnostics["comparison_a"][trial] = a
        diagnostics["comparison_b"][trial] = score_stored_comparison_b(
            diagnostic_slate_path(stage, trial), relevance=relevance(), k=args.k)
        score_stored_capacity_sweep(diagnostics["capacity_sweep"][trial], stage, trial, relevance, k=args.k)


def _finite_mean(values):
    values = [v for v in values if v is not None]
    return fsum(values) / len(values) if values else None


def _cluster_means(differences, parents):
    import numpy as np
    import pandas as pd

    diff = np.asarray(differences, dtype=float)
    if diff.ndim != 1 or not len(diff) or not np.isfinite(diff).all():
        raise ValueError("Expected a nonempty one-dimensional vector of finite paired differences")
    if parents is None:
        return diff
    groups = defaultdict(list)
    for cluster, score in zip(parents, diff, strict=True):
        if cluster is None or pd.isna(cluster):
            raise ValueError("Missing parent cluster")
        groups[cluster].append(score)
    return np.asarray([_finite_mean(groups[p]) for p in sorted(groups, key=str)])


def _unestimable_tost(point, n_parents, margin):
    return {"mean": point, "n_parents": n_parents, "ci90_low": None, "ci90_high": None, "p_lower": None,
            "p_upper": None, "p_equivalence": None, "p_superior": None, "p_inferior": None, "p_zero": None,
            "decision": "inconclusive", "margin": margin}


def tost_equivalence_test(differences, parents=None, *, margin=.01, n_bootstrap=2000, seed=13):
    """Parent-macro paired inference; centered-bootstrap one-sided boundary tests."""
    import numpy as np

    diff = _cluster_means(differences, parents)
    if not 0 < margin <= 1 or n_bootstrap < 2:
        raise ValueError("Expected a positive margin and at least two bootstrap draws")
    point = float(diff.mean())
    if len(diff) < 2:
        return _unestimable_tost(point, len(diff), margin)
    rng = np.random.default_rng(seed)
    draws = np.concatenate([diff[rng.integers(len(diff), size=(min(100, n_bootstrap - j), len(diff)))].mean(axis=1)
                            for j in range(0, n_bootstrap, 100)])
    centered = draws - point
    def p_ge(boundary):
        return (1 + int(np.count_nonzero(centered >= boundary))) / (n_bootstrap + 1)

    def p_le(boundary):
        return (1 + int(np.count_nonzero(centered <= boundary))) / (n_bootstrap + 1)
    lower, upper = p_ge(point + margin), p_le(point - margin)
    p_sup, p_inf = p_ge(point - margin), p_le(point + margin)
    lo, hi = map(float, np.quantile(draws, [.05, .95]))
    if -margin < lo and hi < margin and max(lower, upper) <= .05:
        decision = "equivalent"
    elif lo > margin and p_sup <= .05:
        decision = "superior"
    elif hi < -margin and p_inf <= .05:
        decision = "inferior"
    else:
        decision = "inconclusive"
    return {"mean": point, "n_parents": len(diff), "ci90_low": lo, "ci90_high": hi, "p_lower": lower, "p_upper": upper,
                "p_equivalence": max(lower, upper), "p_superior": p_sup, "p_inferior": p_inf,
                "p_zero": min(1.0, 2 * min(p_ge(point), p_le(point))), "decision": decision, "margin": margin}


DEPLOYMENT_PAIRS = (("R6a", "R0"), ("R6b", "R1_L4"), ("R6c", "R1_L4"), ("R5_5B", "R2_5B"),
                    ("R6c", "R6a"), ("R6c", "R6b"), ("R4", "R0"), ("R6a", "R4"), ("R6a", "R5"))


def evaluate_ladder_deployment_contrasts(rows, arm_metadata, *, seed=13, n_bootstrap=2000):
    """Pair frozen slots independently per relation; average repeated seeds within parents.

    Metadata keyed by (seed, arm) declares checkpoint_id, beam_width, sid_length,
    and a shared budget signature (training schedule, candidate limit, K, backbone
    architecture, other fixed decoding settings). SID length across R6c/R6a is
    the intended exception. Holm counts the complete contrast × endpoint family,
    including absent or non-estimable endpoints. Native next-item is not an endpoint.
    """
    import numpy as np

    from slate_basket.evaluation.inference import holm_bonferroni, paired_user_bootstrap_ci

    values = {relation: defaultdict(dict) for relation in RELATION_ENDPOINTS}
    for row in rows:
        trial, arm = row["seed"], row["arm"]
        endpoint = row["relation"]
        if endpoint not in values or row.get("section", "slot") != "slot":
            raise ValueError("Comparison C requires substitute/complement slot endpoints")
        parent = row.get("oracle_parent_asin")
        if not isinstance(parent, str) or not parent.strip():
            raise ValueError("Comparison C requires the canonical oracle_parent_asin used for splitting")
        key = (trial, parent, row["event_id"], row.get("slot_leaf"))
        raw = row["ndcg_at_k"]
        ndcg = float(raw) if raw is not None else None
        arm_values = values[endpoint][arm]
        if (ndcg is not None and not 0 <= ndcg <= 1) or key in arm_values:
            raise ValueError("Invalid NDCG or duplicate paired deployment observation")
        arm_values[key] = ndcg
    seeds = {s for s, _ in arm_metadata}
    if not seeds:
        raise ValueError("No deployment observations")
    required = {a for pair in DEPLOYMENT_PAIRS for a in pair} | {"R2", "R5"}
    shared = ("R0", "R2", "R5", "R6a", "R2_5B", "R5_5B")
    for trial in seeds:
        meta = {arm: arm_metadata.get((trial, arm), {}) for arm in required}
        for arm, info in meta.items():
            expect_l = 4 if arm in {"R1_L4", "R6b", "R6c"} else 3
            if (not info.get("checkpoint_id") or info.get("sid_length") != expect_l
                    or type(info.get("beam_width")) is not int or info["beam_width"] < 1 or not info.get("budget")):
                raise ValueError(f"Missing or invalid deployment budget / checkpoint for seed {trial}: {arm}")
        base = meta["R0"]["beam_width"]
        if (any(meta[arm]["checkpoint_id"] != meta["R0"]["checkpoint_id"] for arm in shared)
                or meta["R6c"]["checkpoint_id"] != meta["R6b"]["checkpoint_id"]
                or any(meta[arm]["budget"] != meta["R0"]["budget"] for arm in required)
                or any(meta[arm]["beam_width"] != base * (5 if arm.endswith("_5B") or arm == "R2" else 1)
                       for arm in required)):
            raise ValueError(f"Unmatched budget or pure-decoding checkpoint for seed {trial}")
    if not any(arms["R0"] for arms in values.values()):
        raise ValueError("All deployment arms require the same nonempty paired test rows")
    reports = []
    for endpoint, arms in values.items():
        expected = set(arms["R0"])
        if any(set(arms[arm]) != expected for arm in required):
            raise ValueError(f"All deployment arms require the same nonempty paired test rows for {endpoint}")
        events_by_seed = {s: set() for s in seeds}
        for trial, *slot in expected:
            if trial not in events_by_seed:
                raise ValueError("Deployment rows contain an undeclared seed")
            events_by_seed[trial].add(tuple(slot))
        if any(events != events_by_seed[min(seeds)] for events in events_by_seed.values()):
            raise ValueError(f"Deployment seeds must share the same evaluation slots for {endpoint}")
        keys = sorted(expected, key=str)
        evaluable = [key for key in keys if arms["R0"][key] is not None]
        for arm in required:
            if any((arms[arm][key] is None) != (arms["R0"][key] is None) for key in keys):
                raise ValueError(f"NDCG estimability must be fixed across deployment arms for {endpoint}")
        for a, b in DEPLOYMENT_PAIRS:
            diffs = [arms[a][key] - arms[b][key] for key in evaluable]
            cluster = _cluster_means(diffs, [key[1] for key in evaluable]) if diffs else []
            test = (tost_equivalence_test(cluster, margin=.01, n_bootstrap=n_bootstrap, seed=seed)
                    if len(cluster) else _unestimable_tost(None, 0, .01))
            ci = paired_user_bootstrap_ci(cluster, n_resamples=n_bootstrap, seed=seed) if len(cluster) >= 2 else {}
            by_seed = {}
            for trial in sorted(seeds):
                within = [(d, key[1]) for d, key in zip(diffs, evaluable, strict=True) if key[0] == trial]
                by_seed[str(trial)] = _finite_mean(_cluster_means(*zip(*within, strict=True))) if within else None
            reports.append({"relation": endpoint, "arm": a, "reference": b, "n_pairs": len(evaluable),
                            "n_slot_pairs": len(keys), "n_seeds": len(seeds), "seed_effects": by_seed,
                            "token_budget_matched": (a, b) != ("R6c", "R6a"), "n_bootstrap": n_bootstrap,
                            "ci95_low": ci.get("ci_low"), "ci95_high": ci.get("ci_high"), **test})
    # Equality contrasts, equivalence, and practically directional effects are
    # separately reported preregistered families (no selection of the raw p).
    for family in (("p_zero",), ("p_equivalence",), ("p_superior", "p_inferior")):
        hypotheses = [(r, p) for r in reports for p in family]
        adjusted = holm_bonferroni([r[p] if r[p] is not None else np.nan for r, p in hypotheses])
        for (row, p), value in zip(hypotheses, adjusted, strict=True):
            row[f"{p}_holm"] = float(value) if np.isfinite(value) else None
    for row in reports:
        decision = row["decision"]
        gate = {"equivalent": "p_equivalence_holm", "superior": "p_superior_holm",
                "inferior": "p_inferior_holm"}.get(decision)
        row["decision_holm"] = decision if gate and row[gate] <= .05 else "inconclusive"
    return reports


def compute_pie_at_k(anchor, ranked_items, compatibility, prices, *, k=10):
    """Observed dollar exposure (sum and mean); rates use occupied ranks, not K."""
    import numpy as np

    items = list(ranked_items[:k])
    if k < 1 or len(items) != len(set(items)):
        raise ValueError("PIE requires positive K and no duplicate ranked items")
    observed, unknown, missing_price = [], 0, 0
    for item in items:
        grade = (compatibility(anchor, item) if callable(compatibility)
                 else compatibility.get((anchor, item)))
        grade = getattr(grade, "grade", grade)
        if grade is None or isinstance(grade, (bool, np.bool_)):
            grade = "unknown" if grade is None else "compatible" if grade else "incompatible"
        if grade not in {"compatible", "incompatible", "unknown"}:
            raise ValueError("Unexpected compatibility grade")
        price = _price(prices.get(item))
        missing = price is None
        unknown += grade == "unknown"
        missing_price += missing
        if not missing and grade != "unknown":
            observed.append(price if grade == "incompatible" else 0.)
    count = len(items)
    total = fsum(observed) if observed else None
    return {"pie_at_k": total, "pie_sum_at_k": total, "pie_mean_at_k": total / len(observed) if observed else None,
            "n_ranked": count, "n_observed": len(observed), "n_unknown_spec": unknown,
            "n_missing_price": missing_price, "unknown_spec_rate": unknown / count if count else None,
            "missing_price_rate": missing_price / count if count else None}


def score_stage_d_slates(stored_rows, events, oracle, leaves, prices, parents, accessory, coverage_source, *,
                         k, pools=None, tiers=None, canonical_parents=None, leaf_strictness=None):
    """Only stored lists are scored. Native binary NDCG is not a slot endpoint."""
    from slate_basket.evaluation.compatibility import (
        classify_next_item_relation,
        score_stored_compatibility_slate,
        strict_complement_leaf,
    )

    grader = SlotGrader(oracle, {} if tiers is None else tiers)
    by_event = {e.user_id: e for e in events}
    metrics, seen = [], set()
    exposures = defaultdict(list)

    @lru_cache(maxsize=128)
    def gains(anchor, relation, leaf):
        return grader.gains(anchor, relation, (i for i in pools.by_leaf[leaf] if i != anchor))

    for stored in stored_rows:
        fields = dict(stored)
        anchor, slate = fields.pop("anchor"), fields.pop("slate")
        event = by_event[fields["event_id"]]
        leaf = fields.get("slot_leaf")
        key = (fields["seed"], fields["event_id"], fields["model"], fields["arm"], leaf)
        if (key in seen or anchor != event.history[-1] or len(slate) > k
                or len(slate) != len(set(slate)) or any(i not in leaves for i in slate)):
            raise ValueError("Invalid stored Stage D slate")
        seen.add(key)
        compat = grader.compatibility
        values = score_stored_compatibility_slate(slate, anchor, event.target_item, compat, leaves,
                                                 accessory, k, coverage_source=coverage_source)
        section = fields.get("section", "native_next_item" if pools is None else "slot")
        canonical = canonical_parents.get(anchor) if canonical_parents is not None else None
        pair_match = strict_leaf = None
        if section == "native_next_item" and leaf is None:
            target = event.target_item
            relation = classify_next_item_relation(anchor, target, oracle, leaves, accessory)
            pair_match = compat.pair_hard_interface_match(anchor, target, relation, leaves)
            strict_leaf = (strict_complement_leaf(relation, leaves.get(target), leaf_strictness)
                           if leaf_strictness is not None else False if relation != "complement" else None)
            values["n_positive_gain_candidates"] = None
        elif section == "slot" and pools is not None:
            if not isinstance(canonical, str) or not canonical.strip():
                raise ValueError("Slot evaluation requires the same canonical parent key as splitting")
            relation = fields["relation"]
            if ((relation, leaf) not in pools.slots_by_anchor_leaf.get(leaves[anchor], ())
                    or any(leaves[i] != leaf or i == anchor for i in slate)):
                raise ValueError("Stored slate violates its frozen slot pool")
            slot_gains = gains(anchor, relation, leaf)
            values["ndcg_at_k"] = graded_slot_ndcg_at_k(slate, slot_gains, k)
            values["n_positive_gain_candidates"] = len(slot_gains)
        else:
            raise ValueError("Stored slate has an invalid slot/native section")
        price = compute_pie_at_k(anchor, slate, compat.grade, prices, k=k)
        metrics.append({**fields, "section": section, "slot_leaf": leaf, "parent_asin": parents[anchor],
                        "oracle_parent_asin": canonical, "relation": relation,
                        "pair_hard_interface_match": pair_match, "strict_complement_leaf": strict_leaf,
                        **values, **price})
        if section == "slot" and relation == "complement" and fields["arm"] == "R0":
            for item in slate:
                grade = compat.grade(anchor, item).grade
                if grade != "unknown":
                    exposures[leaf].append(float(grade == "incompatible"))
    return metrics, {leaf: _finite_mean(rows) for leaf, rows in exposures.items()}


def summarize_stage_d_metrics(metrics):
    """Report denominators for native rows or per-arm slot endpoint rows."""
    import numpy as np

    groups = defaultdict(list)
    for row in metrics:
        prefix = tuple(row[k] for k in ("section", "seed", "model", "arm"))
        groups[(*prefix, row["relation"], None)].append(row)
        if row["section"] == "native_next_item":
            groups[(*prefix, "overall", None)].append(row)
            if row["relation"] == "complement":
                strata = {True: "strict_complement_leaf", False: "loose_complement_leaf", None: "unrated_complement_leaf"}
                groups[(*prefix, strata[row["strict_complement_leaf"]], None)].append(row)
                if row["pair_hard_interface_match"]:
                    groups[(*prefix, "pair_hard_interface_match", None)].append(row)
        elif row["relation"] == "complement":
            groups[(*prefix, "complement", row["slot_leaf"])].append(row)
    result = []
    for (section, seed, model, arm, relation, leaf), rows in sorted(groups.items(), key=lambda pair: str(pair[0])):
        fields = ("ndcg_at_k", "fill_at_k", "incompat_at_k", "pie_at_k", "pie_mean_at_k")
        averages = {k: _finite_mean(r[k] for r in rows) for k in fields}
        cluster_counts = {}
        if section == "slot":
            clusters = defaultdict(list)
            for row in rows:
                parent = row.get("oracle_parent_asin")
                if not isinstance(parent, str) or not parent.strip():
                    raise ValueError("Slot summaries require the canonical oracle_parent_asin used for splitting")
                clusters[parent].append(row["ndcg_at_k"])
            macro = [_finite_mean(values) for values in clusters.values()]
            cluster_counts = {"n_parent_clusters": len(clusters),
                              "n_evaluable_parent_clusters": sum(v is not None for v in macro)}
            averages["ndcg_at_k"] = _finite_mean(macro)
        pie_counts = {"n_events": len(rows), "n_unique_events": len({r["event_id"] for r in rows}),
                      "n_evaluable_pie_events": sum(r["pie_at_k"] is not None for r in rows),
                      "n_known_spec_and_priced_slots": sum(r["n_observed"] for r in rows)}
        occupied = sum(r["n_ranked"] for r in rows)
        result.append({"section": section, "seed": seed, "model": model, "arm": arm, "relation": relation,
                       "slot_leaf": leaf, **pie_counts, "n_evaluable_ndcg_events": sum(r["ndcg_at_k"] is not None for r in rows),
                       **cluster_counts, **averages,
                       "unknown_spec_rate": sum(r["n_unknown_spec"] for r in rows) / occupied if occupied else None,
                       "missing_price_rate": sum(r["n_missing_price"] for r in rows) / occupied if occupied else None,
                       **{f"latency_p{p}_ms": float(np.percentile([r["latency_ms"] for r in rows], p))
                          for p in (50, 95)}})
    return result


def paired_pie_contrasts(rows, pairs):
    """Paired observed dollar means on common query-slot events; no missing-value imputation."""
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        endpoint = row["relation"] if row["section"] == "slot" else "native_next_item"
        arms = groups[row["section"], row["seed"], row["model"], endpoint]
        slate = arms[row["arm"]]
        event = (row["event_id"], row["slot_leaf"])
        if event in slate:
            raise ValueError("Duplicate event in paired PIE contrast")
        slate[event] = row["pie_at_k"]
    result = []
    for (section, seed, model, endpoint), arms in sorted(groups.items()):
        for a, b in pairs:
            left, right = arms[a], arms[b]
            matched = left.keys() & right.keys()
            common = sorted((e for e in matched if left[e] is not None and right[e] is not None), key=str)
            result.append({"section": section, "seed": seed, "model": model, "relation": endpoint,
                           "arm": a, "reference": b, "n_paired_events": len(matched),
                           "n_common_observable_events": len(common),
                           "arm_pie_at_k": _finite_mean(left[e] for e in common),
                           "reference_pie_at_k": _finite_mean(right[e] for e in common),
                           "paired_pie_delta": _finite_mean(left[e] - right[e] for e in common)})
    return result


def parse_stage_d_args(argv, description):
    """Shared normalization for the training invocation and its batch receipt gate."""
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("--mode", choices=("ladder", "cross_model"), required=True)
    parser.add_argument("--output-dir", "--out-dir", type=Path, required=True)
    for option in ("prepared", "audit-receipt", "text-model", "lc-rec-weights", "reviews-by-leaf"):
        parser.add_argument(f"--{option}", type=Path)
    for flag in ("synthetic", "allow-synthetic-unverified", "allow-cross-period-text", "overwrite"):
        parser.add_argument(f"--{flag}", action="store_true")
    parser.add_argument("--interaction-source", choices=("2018", "2023"), default="2018")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seeds", nargs="+", type=int, help="model seeds; --seed separately binds the audit and splits")
    for name, default in (("seed", 13), ("threads", 1), ("batch-size", 128), ("pool-size", 200), ("k", 10),
                          ("lc-rec-epochs", 3), ("lc-rec-batch-size", 4), ("lc-rec-max-examples", None),
                          ("epochs", None), ("beam-width", None), ("codebook-size", None)):
        parser.add_argument(f"--{name}", type=int, default=default)
    parser.set_defaults(accessory_leaves=None, min_train_cooc_count=None)
    args = parser.parse_args(argv)
    args.epochs = args.epochs if args.epochs is not None else 2 if args.synthetic else 20
    args.codebook_size = args.codebook_size if args.codebook_size is not None else 4 if args.synthetic else 256
    args.beam_width = args.beam_width if args.beam_width is not None else 10 if args.synthetic else 20
    args.seeds = args.seeds or ([args.seed] if args.synthetic or args.mode == "cross_model" else
                              [args.seed, args.seed + 1, args.seed + 2])
    if (args.seed < 0 or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds)
            or min(args.epochs, args.codebook_size - 1, args.beam_width, args.threads,
                   args.batch_size, args.pool_size, args.k, args.lc_rec_epochs, args.lc_rec_batch_size) < 1
            or (args.lc_rec_max_examples is not None and args.lc_rec_max_examples < 1)):
        parser.error("Invalid seeds, training or decoding budget")
    if args.mode == "cross_model" and args.epochs < 2:
        parser.error("cross_model requires --epochs >= 2 for ETEGRec index/fit phases")
    if args.allow_synthetic_unverified and (not args.synthetic or args.audit_receipt or args.device != "cpu"):
        parser.error("--allow-synthetic-unverified requires synthetic CPU mode without an explicit audit receipt")
    if args.synthetic and args.device != "cpu":
        parser.error("--synthetic only runs on CPU")
    if args.lc_rec_weights and (args.mode != "cross_model" or args.synthetic or not args.lc_rec_weights.is_dir()):
        parser.error("--lc-rec-weights is optional local-only weights for non-synthetic cross_model")
    return parser, args


def lc_rec_training_budget(args):
    if not args.lc_rec_weights:
        return None
    return {"epochs": args.lc_rec_epochs, "batch_size": args.lc_rec_batch_size, "lr": 2e-4,
            "max_examples": args.lc_rec_max_examples}


def normalized_stage_d_arguments(args):
    return {key: str(value.resolve()) if isinstance(value, Path) else value
            for key, value in vars(args).items() if key not in {"output_dir", "overwrite"}}


_STAGE_D_COMPAT_RULE_SOURCE = "train_text_interface"  # Expected by the stdlib-only receipt verifier.
_STAGE_D_CSV = {
    "metrics.csv": {"seed", "event_id", "model", "arm", "section", "ndcg_at_k", "oracle_parent_asin",
                    "pair_hard_interface_match", "strict_complement_leaf"},
    "native_next_item_summary.csv": {"seed", "model", "arm", "section", "relation", "n_events", "ndcg_at_k"},
    "pie_contrasts.csv": {"seed", "model", "arm", "reference", "section", "n_common_observable_events"},
}
_LADDER_CSV = {
    "summary.csv": {"seed", "model", "arm", "section", "n_parent_clusters", "ndcg_at_k"},
    "parent_split.csv": {"item_idx", "parent_asin", "oracle_parent_asin", "split", "val_role"},
    "deployment_contrasts.csv": {"relation", "arm", "reference", "n_parents", "mean", "decision_holm"},
}


def _validate_csv_payload(name, row, seeds):
    if "seed" in row and int(row["seed"]) not in seeds:
        raise ValueError("undeclared seed in CSV row")
    for key in ("event_id", "model", "arm", "relation", "oracle_parent_asin"):
        if key in row and not row[key].strip() and not (key == "oracle_parent_asin" and row.get("section") == "native_next_item"):
            raise ValueError(f"empty CSV field: {key}")
    if "ndcg_at_k" in row and row["ndcg_at_k"] and not 0 <= float(row["ndcg_at_k"]) <= 1:
        raise ValueError("invalid NDCG in CSV row")
    for key in ("n_events", "n_parents", "n_common_observable_events", "item_idx"):
        if key in row and int(row[key]) < (1 if key == "n_events" else 0):
            raise ValueError(f"invalid CSV count/index: {key}")
    if name == "parent_split.csv" and row["split"] not in {"train", "val", "test"}:
        raise ValueError("invalid parent split")


def inspect_stage_d_artifacts(directory, args, n_slates):
    """Validate mode-specific payload content and count records without importing the ML stack."""
    if type(n_slates) is not int or n_slates < 1 or not stat.S_ISDIR(directory.lstat().st_mode):
        raise ValueError("Invalid Stage D slate count or artifact directory")
    csv_schema = {**_STAGE_D_CSV, **(_LADDER_CSV if args.mode == "ladder" else {})}
    diagnostic_files = {}
    if args.mode == "ladder":
        for seed in args.seeds:
            diagnostic_files.update({diagnostic_slate_path(directory, seed, variant).name: (seed, variant, _A_ARMS)
                                     for variant in COMPARISON_A_VARIANTS})
            diagnostic_files[diagnostic_slate_path(directory, seed).name] = (seed, None, _B_ARMS)
            for length, size in itertools.product(CAPACITY_LENGTHS, stage_d_capacity_sizes(args.synthetic)):
                path = capacity_slate_path(directory, seed, length, size)
                diagnostic_files[path.name] = (seed, (length, size), _A_ARMS[:2])
    report_sections = ({"comparison_a", "comparison_b", "comparison_c", "salience", "capacity_sweep"}
                       if args.mode == "ladder" else {"cross_model"})
    json_schema = {"diagnostics.json": report_sections | {"compat_rule_source", "leaf_strictness"}}
    if args.mode == "ladder":
        json_schema["slot_pools.json"] = {"by_leaf", "slots_by_anchor_leaf", "native_next_item"}
    expected = {"slates.jsonl", *csv_schema, *json_schema, *diagnostic_files}
    if args.mode == "ladder":
        expected.add(DIAGNOSTIC_LABELS)
    if {p.name for p in directory.iterdir()} != expected:
        raise ValueError("Stage D receipt has missing or unexpected mode-specific artifacts")
    counts, objects, slot_catalog = {}, {}, None
    n_eligible = None
    for name in sorted(expected):
        path = directory / name
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError("Stage D artifact must be a regular file: " + name)
        count = 0
        try:
            if name in csv_schema:
                with path.open(newline="", encoding="utf-8") as stream:
                    reader = csv.reader(stream, strict=True)
                    header = next(reader, [])
                    if not csv_schema[name] <= set(header) or len(header) != len(set(header)):
                        raise ValueError("invalid CSV columns")
                    for count, row in enumerate(reader, 1):
                        if len(row) != len(header) or not any(value.strip() for value in row):
                            raise ValueError("malformed CSV row")
                        _validate_csv_payload(name, dict(zip(header, row, strict=True)), args.seeds)
            elif name in json_schema:
                obj = _load_json(path.read_text(encoding="utf-8"))
                if not isinstance(obj, dict) or any(not obj.get(key) for key in json_schema[name]):
                    raise ValueError("missing or empty JSON sections")
                if name == "diagnostics.json" and obj["compat_rule_source"] != _STAGE_D_COMPAT_RULE_SOURCE:
                    raise ValueError("invalid compatibility-rule provenance")
                if name == "diagnostics.json" and args.mode == "cross_model" and not isinstance(obj["cross_model"], dict):
                    raise ValueError("invalid cross-model diagnostics")
                objects[name] = obj
                count = len(obj)
            elif name in diagnostic_files:
                _, variant, arms = diagnostic_files[name]
                fields = ("event_id", "anchor", "relation", "slot_leaf", "pool_id", "n_candidates")
                current = []
                for rows in _read_slate_arms(path, "arm" if variant is not None else "decoder", arms, args.k):
                    slot = tuple(rows[0][key] for key in fields)
                    if (slot[-1] <= 0 or any(tuple(row[key] for key in fields) != slot for row in rows)
                            or any("gains" in row for row in rows)):
                        raise ValueError("Invalid prediction-only diagnostic slot metadata")
                    current.append(slot)
                    count += len(rows)
                if slot_catalog is not None and current != slot_catalog:
                    raise ValueError("Diagnostic variants disagree on frozen slots")
                slot_catalog = current
            elif name == DIAGNOSTIC_LABELS:
                n_eligible = 0
                for count, gain in enumerate(read_diagnostic_labels(path), 1):
                    n_eligible += gain is not None
            else:
                for count, row in enumerate(_jsonl_rows(path), 1):
                    if (not isinstance(row, dict) or row.get("seed") not in args.seeds
                            or type(row.get("anchor")) is not int or row["anchor"] < 0
                            or any(not isinstance(row.get(k), str) or not row[k].strip() for k in ("event_id", "arm", "model"))
                            or not _valid_slate(row.get("slate"), args.k)):
                        raise ValueError("invalid JSONL slate row")
            if count < 1:
                raise ValueError("empty artifact")
            counts[path.stem] = count
        except (csv.Error, UnicodeError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"Invalid Stage D artifact {name}: {exc}") from exc
    if counts["slates"] != n_slates or counts["metrics"] != n_slates:
        raise ValueError("Stage D receipt slate/metrics row count mismatch")
    diag = objects["diagnostics.json"]
    if args.mode == "ladder":
        try:
            n_slots = len(slot_catalog)
            if counts[Path(DIAGNOSTIC_LABELS).stem] != n_slots:
                raise ValueError("Stage D diagnostic labels and slots must align")
            for name, (seed, variant, arms) in diagnostic_files.items():
                if variant is None:
                    report = diag["comparison_b"][str(seed)]
                    if len(report["rows"]) != n_slots * len(arms):
                        raise ValueError("Stage D Comparison B row count mismatch")
                elif isinstance(variant, tuple):
                    row, = [r for r in diag["capacity_sweep"][str(seed)] if (r["L"], r["K"]) == variant]
                    if (set(row["compression_by_relation"]) != set(RELATION_ENDPOINTS)
                            or sum(r["n_slots"] for r in row["compression_by_relation"].values()) != n_eligible):
                        raise ValueError("Stage D capacity sweep endpoint count mismatch")
                    continue
                else:
                    report = diag["comparison_a"][str(seed)][variant]
                if report["n_predicted_slots"] != n_slots or report["n_slots"] != n_eligible:
                    raise ValueError(f"Stage D diagnostic slate count mismatch: {name}")
            if counts["deployment_contrasts"] != len(diag["comparison_c"]) or len(diag["comparison_c"]) != (
                    len(RELATION_ENDPOINTS) * len(DEPLOYMENT_PAIRS)):
                raise ValueError("Stage D deployment contrast count mismatch")
        except (KeyError, TypeError) as exc:
            raise ValueError("Invalid Stage D diagnostics schema") from exc
    return counts


def verify_stage_d_receipt(receipt, args, *, dataset, protocol, job_id):
    generation = receipt.get("generation")
    if (receipt.get("status") != "ok" or receipt.get("dataset") != dataset or receipt.get("protocol") != protocol
            or receipt.get("mode") != args.mode or not isinstance(generation, str)
            or not re.fullmatch(r"run_[a-z0-9_]+", generation) or (job_id and receipt.get("slurm_job_id") != job_id)):
        raise ValueError("Stage D receipt is failed, foreign, or not from this job")
    acceptance = receipt.get("scientific_acceptance")
    if receipt.get("exploratory_only") is not True and not (
            receipt.get("exploratory_only") is False and receipt.get("stage_d_gate_verified") is True
            and isinstance(acceptance, dict) and acceptance.get("passed") is True and acceptance.get("status") == "passed"):
        raise ValueError("Formal Stage D receipt lacks verified scientific acceptance")
    if receipt.get("compat_rule_source") != _STAGE_D_COMPAT_RULE_SOURCE:
        raise ValueError("Stage D receipt has invalid compatibility-rule provenance")
    config = receipt.get("run_config")
    if (not isinstance(config, dict) or config.get("arguments") != normalized_stage_d_arguments(args)
            or config.get("lc_rec_training") != lc_rec_training_budget(args)):
        raise ValueError("Stage D receipt run configuration does not match invocation")
    directory = args.output_dir / generation
    counts = inspect_stage_d_artifacts(directory, args, receipt.get("n_slates"))
    artifacts = {p.stem: f"{generation}/{p.name}" for p in directory.iterdir()}
    if artifacts != receipt.get("artifacts") or counts != receipt.get("artifact_record_counts"):
        raise ValueError("Stage D receipt artifact names or record counts do not match")


_COMPLAINT = re.compile(
    r"\b(?:does(?:n't| not) fit|did(?:n't| not) fit|won't fit|will not fit|not compatible|"
    r"incompatible|wrong (?:mount|connector|size|adapter|voltage|thread)|returned because)\b", re.IGNORECASE,
)


def extract_incompatibility_review_signal(text):
    """Deterministic text proxy, not an observed return or a causal label."""
    return isinstance(text, str) and _COMPLAINT.search(text.replace("’", "'")) is not None


def _correlations(x, y):
    import numpy as np
    from scipy.stats import rankdata

    out = []
    for a, b in ((x, y), (rankdata(x), rankdata(y))):
        a, b = a - a.mean(), b - b.mean()
        denominator = np.linalg.norm(a) * np.linalg.norm(b)
        out.append(float(np.clip(a @ b / denominator, -1, 1)) if denominator else None)
    return out


def compute_return_proxy_correlation(exposure, reviews, *, n_bootstrap=2000, seed=13):
    """Pair item/leaf exposure and complaint rate; resample whole matched groups."""
    import numpy as np

    if n_bootstrap < 2:
        raise ValueError("Expected at least two bootstrap resamples")
    pairs = []
    for group in sorted(exposure.keys() & reviews.keys(), key=str):
        score = exposure[group]
        texts = reviews[group]
        if isinstance(texts, str):
            raise TypeError("Review groups need a sequence of review strings, not one string")
        if isinstance(texts, (int, float, np.number)):
            rate = float(texts)
            if not 0 <= rate <= 1:
                raise ValueError("Review complaint rate must be in [0, 1]")
        else:
            flags = [extract_incompatibility_review_signal(text) for text in texts
                     if isinstance(text, str) and text.strip()]
            rate = _finite_mean(flags)
        if score is not None and np.isfinite(score) and rate is not None:
            pairs.append((score, rate))
    result = {"n_groups": len(pairs), "n_exposure_groups": len(exposure), "n_review_groups": len(reviews)}
    observed, boot = [None, None], [[], []]
    if len(pairs) >= 2:
        x, y = np.asarray(pairs, dtype=float).T
        observed = _correlations(x, y)
        if all(v is not None for v in observed):
            rng = np.random.default_rng(seed)
            for _ in range(n_bootstrap):
                idx = rng.integers(len(x), size=len(x))
                for values, estimate in zip(boot, _correlations(x[idx], y[idx]), strict=True):
                    if estimate is not None:
                        values.append(estimate)
    for name, estimate, values in zip(("pearson", "spearman"), observed, boot, strict=True):
        lo, hi = map(float, np.quantile(values, [.025, .975])) if len(values) >= 2 else (None, None)
        result[name] = {"correlation": estimate, "ci_low": lo, "ci_high": hi,
                        "n_bootstrap_valid": len(values)}
    return result
