"""Data and train-only retrieval for the Steam curated-bundle control."""

from __future__ import annotations

import ast
import gzip
import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from html import unescape
from itertools import combinations
from numbers import Integral
from pathlib import Path
from random import Random

import numpy as np
import pandas as pd

from slate_basket.models.base import PredictionRequest

DOMAIN_ROLE = "external_curated_bundle_control"
INPUT_FILES = ("bundle_data.json.gz", "steam_games.json.gz")
SPLIT_MODES = ("member_set", "publisher_isolated")
MASK_MODES = ("half_bundle", "fixed_observed")
MISSING = {"", "none", "null", "nan", "n/a", "na", "unknown", "-", "not applicable"}
SPLIT_PERCENT = {"train": 70, "test": 15, "val": 15}
VAL_ROLE_PERCENT = {"tuning": 40, "calibration": 30, "selection": 30}


def _values(value):
    if isinstance(value, (list, tuple)):
        for entry in value:
            yield from _values(entry)
    elif isinstance(value, (str, int, float)) and not isinstance(value, bool):
        cleaned = unescape(str(value)).strip()
        if cleaned.casefold() not in MISSING:
            yield cleaned


def _identifier(value):
    if not isinstance(value, (str, int)) or isinstance(value, bool):
        return ""
    return next(_values(value), "")


def _steam_id(value):
    if isinstance(value, dict):
        candidates = {_steam_id(value[key]) for key in ("id", "item_id", "app_id", "bundle_id")
                      if key in value and not isinstance(value[key], dict)} - {None}
        return next(iter(candidates)) if len(candidates) == 1 else None
    if isinstance(value, float) and 0 <= value < 2**53 and value.is_integer():
        value = int(value)
    raw = _identifier(value)
    return int(raw.lstrip("0") or "0") if re.fullmatch(r"[0-9]+", raw) else None


def _genres(*fields):
    return {genre.strip().casefold() for field in fields for entry in _values(field)
            for genre in entry.split(",") if genre.strip().casefold() not in MISSING}


def _records(path):
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    row = ast.literal_eval(line)
                if not isinstance(row, dict):
                    raise ValueError("expected object")
            except (ValueError, SyntaxError, RecursionError):
                raise ValueError(f"{path.name}:{line_no}: malformed Steam record") from None
            yield row


@dataclass(frozen=True)
class SteamBundleData:
    """Canonical bundles, evaluation labels, independent ranking features, and audit."""

    bundles: pd.DataFrame
    evaluation_item_genres: dict[int, frozenset[str]]
    catalog_item_genres: dict[int, frozenset[str]]
    audit: dict


def load_steam_bundle_data(raw_dir: str | Path) -> SteamBundleData:
    """Read the two gzip JSON/Python-literal line files from an explicit directory.

    Nonempty bundles have ``bundle_id``, sorted unique integer ``items``, an
    ``item_publishers`` mapping for the last present publisher per item, and
    ``item_publisher_labels`` with every explicit game-row label per item for
    isolation. Evaluation and audit use Stage A's member + game
    genre union over bundle-linked items (empty when unknown). The independent
    ranking catalog uses only genres from ``steam_games.json.gz``. Both maps are
    built in one pass per input. Conflicting publisher evidence does not change
    Stage A display labels, field precedence, or audit denominators. Malformed
    records fail closed; bad IDs/member
    fields are counted and excluded as in Stage A.
    """
    directory = Path(raw_dir)
    bundles: dict[int, set[int]] = defaultdict(set)
    seen_bundle_ids = set()
    item_genres: dict[int, set[str]] = defaultdict(set)
    catalog_genres: dict[int, set[str]] = defaultdict(set)
    publishers = {}
    publisher_labels: dict[int, set[str]] = defaultdict(set)
    counts = Counter(n_bundle_rows=0, n_bundle_rows_missing_id=0, n_bundle_rows_invalid_items=0,
                     n_bundle_member_rows=0, n_bundle_members_missing_item_id=0,
                     n_game_rows=0, n_game_rows_missing_id=0)
    for row in _records(directory / INPUT_FILES[0]):
        counts["n_bundle_rows"] += 1
        bundle_id = _steam_id(row.get("bundle_id"))
        if bundle_id is None:
            counts["n_bundle_rows_missing_id"] += 1
            continue
        seen_bundle_ids.add(bundle_id)
        members = row.get("items")
        if not isinstance(members, list):
            counts["n_bundle_rows_invalid_items"] += 1
            continue
        for member in members:
            counts["n_bundle_member_rows"] += 1
            item = _steam_id(member.get("item_id")) if isinstance(member, dict) else None
            if item is None:
                counts["n_bundle_members_missing_item_id"] += 1
                continue
            bundles[bundle_id].add(item)
            item_genres[item].update(_genres(member.get("genre"), member.get("genres")))
    for row in _records(directory / INPUT_FILES[1]):
        counts["n_game_rows"] += 1
        item = _steam_id(row.get("id"))
        if item is None:
            item = _steam_id(row.get("item_id"))
        if item is None:
            counts["n_game_rows_missing_id"] += 1
            continue
        game_genres = _genres(row.get("genres"), row.get("genre"))
        catalog_genres[item].update(game_genres)
        if item in item_genres:
            item_genres[item].update(game_genres)
            publisher = _identifier(row.get("publisher"))
            if publisher:
                publishers[item] = publisher.casefold()
                publisher_labels[item].add(publishers[item])

    rows = []
    for bundle_id, items in sorted(bundles.items()):
        ordered = tuple(sorted(items))
        rows.append((bundle_id, ordered, {item: publishers[item] for item in ordered if item in publishers},
                     {item: frozenset(publisher_labels[item]) for item in ordered if item in publisher_labels}))
    n_items = len(item_genres)
    n_sets = len({frozenset(items) for items in bundles.values()})
    n_known = sum(bool(labels) for labels in item_genres.values())
    audit = dict(counts, domain_role=DOMAIN_ROLE, n_empty_bundles=len(seen_bundle_ids) - len(bundles),
                 n_missing_item_id=counts["n_bundle_members_missing_item_id"],
                 n_unique_bundles=len(bundles), n_unique_member_sets=n_sets,
                 n_duplicate_member_set_bundles=len(bundles) - n_sets,
                 n_unique_bundle_items=n_items, n_items_with_genres=n_known,
                 genre_coverage=n_known / n_items if n_items else None,
                 multi_label_genre_coverage=(sum(len(labels) >= 2 for labels in item_genres.values()) / n_items
                                             if n_items else None),
                 publisher_coverage=len(publishers) / n_items if n_items else None)
    return SteamBundleData(
        pd.DataFrame(rows, columns=["bundle_id", "items", "item_publishers", "item_publisher_labels"]),
        {item: frozenset(labels) for item, labels in sorted(item_genres.items())},
        {item: frozenset(labels) for item, labels in sorted(catalog_genres.items())}, audit,
    )


def load_steam_bundles(raw_dir: str | Path) -> tuple[pd.DataFrame, dict[int, frozenset[str]], dict]:
    """Return canonical bundles, merged **evaluation-only** genres, and the Stage A audit.

    Use :func:`load_steam_bundle_data` for the separate games-only ranking features.
    """
    data = load_steam_bundle_data(raw_dir)
    return data.bundles, data.evaluation_item_genres, data.audit


def _require_id(item):
    if isinstance(item, bool) or not isinstance(item, Integral) or item < 0:
        raise ValueError("Expected a nonnegative integer Steam ID")
    return int(item)


def _canonical_rows(bundles_df):
    required = ["bundle_id", "items", "item_publishers"]
    if not set(required).issubset(bundles_df.columns):
        raise ValueError("Missing canonical Steam bundle columns")
    if "item_publisher_labels" in bundles_df.columns:
        required.append("item_publisher_labels")
    rows = {}
    for bundle_id, items, publishers, *evidence in bundles_df[required].itertuples(index=False, name=None):
        bundle_id = _require_id(bundle_id)
        canonical = frozenset(_require_id(item) for item in items)
        if not canonical or bundle_id in rows:
            raise ValueError("Expected one nonempty canonical row per bundle ID")
        if not isinstance(publishers, Mapping) or any(
            _require_id(item) not in canonical or (label is not None and not isinstance(label, str))
            for item, label in publishers.items()
        ):
            raise ValueError("Expected explicit publisher labels keyed by bundle members")
        labels = {label.strip().casefold() for label in publishers.values()
                  if label is not None and label.strip().casefold() not in MISSING}
        if evidence:
            raw_labels = evidence[0]
            error = "Expected sets of known publisher evidence labels keyed by bundle members"
            if not isinstance(raw_labels, Mapping):
                raise ValueError(error)
            for item, item_labels in raw_labels.items():
                if (_require_id(item) not in canonical or not isinstance(item_labels, (set, frozenset))
                        or any(not isinstance(label, str) or label.strip().casefold() in MISSING
                               for label in item_labels)):
                    raise ValueError(error)
                labels.update(label.strip().casefold() for label in item_labels)
        rows[bundle_id] = (canonical, frozenset(labels))
    return rows


def _group_ids(rows, split_mode):
    if split_mode not in SPLIT_MODES:
        raise ValueError(f"Unknown Steam split mode: {split_mode}")
    # Equal member sets and (in isolation mode) all shared known publisher
    # labels connect bundles. The smallest bundle ID names each component.
    parent = {bundle: bundle for bundle in rows}

    def root(bundle):
        while parent[bundle] != bundle:
            parent[bundle] = parent[parent[bundle]]
            bundle = parent[bundle]
        return bundle

    def union(left, right):
        a, b = sorted((root(left), root(right)))
        parent[b] = a

    members, publishers = {}, {}
    member_ids = {}
    for bundle, (canonical, labels) in sorted(rows.items()):
        rep = members.setdefault(canonical, bundle)
        member_ids[bundle] = f"member-{rep}"
        union(bundle, rep)
        if split_mode == "publisher_isolated":
            for label in sorted(labels):
                union(bundle, publishers.setdefault(label, bundle))
    if split_mode == "member_set":
        return member_ids, member_ids
    return member_ids, {bundle: f"split-{root(bundle)}" for bundle in rows}


def _allocate(groups, percentages):
    n = len(groups)
    quotas = {label: n * percent for label, percent in percentages.items()}
    counts = {label: quota // 100 for label, quota in quotas.items()}
    priority = sorted(counts, key=lambda label: -(quotas[label] % 100))
    for label in priority[:n - sum(counts.values())]:
        counts[label] += 1
    for label in list(counts)[:n]:
        if counts[label] == 0:
            donor = max((key for key in counts if counts[key] > 1),
                        key=lambda key: 100 * counts[key] - quotas[key])
            counts[donor] -= 1
            counts[label] += 1
    offset = 0
    assignment = {}
    for label, count in counts.items():
        assignment.update(dict.fromkeys(groups[offset:offset + count], label))
        offset += count
    return assignment


def split_steam_bundles(bundles_df: pd.DataFrame, *, split_mode: str = "member_set",
                        seed: int = 13) -> pd.DataFrame:
    """Allocate shuffled components to 70/15/15 train/val/test, then 40/30/30 val roles.

    Largest remainders apply to *group counts*, not bundle counts; give each
    partition a group when at least three exist. On ties prefer train, test,
    then val; two groups go to train/test, one to train. Val role allocation
    prefers tuning then calibration then selection (in that order for ties).
    Publisher-isolated components link bundles sharing any explicit publisher
    or an identical member set, including transitive links. Unlabelled bundles
    have only member-set links. Member-set mode uses the exact member-set group
    IDs as split IDs. IDs use the minimum source bundle ID, never member IDs.
    """
    rows = _canonical_rows(bundles_df)
    member_ids, split_ids = _group_ids(rows, split_mode)
    rng = Random(_require_id(seed))
    groups = sorted(set(split_ids.values()))
    rng.shuffle(groups)
    allocation = _allocate(groups, SPLIT_PERCENT)
    val_groups = [group for group in groups if allocation[group] == "val"]
    rng.shuffle(val_groups)
    roles = _allocate(val_groups, VAL_ROLE_PERCENT)
    frame = bundles_df.copy()
    frame["member_set_group_id"] = [member_ids[b] for b in frame.bundle_id]
    frame["split_group_id"] = [split_ids[b] for b in frame.bundle_id]
    frame["split"] = [allocation[group] for group in frame.split_group_id]
    frame["val_role"] = [roles.get(group) for group in frame.split_group_id]
    return frame


def verify_steam_split_no_leakage(bundles_df: pd.DataFrame, *, split_mode: str) -> dict:
    """Rebuild groups from canonical membership and explicit labels; raise on leakage."""
    rows = _canonical_rows(bundles_df)
    member_ids, split_ids = _group_ids(rows, split_mode)
    required = ["bundle_id", "split", "val_role", "member_set_group_id", "split_group_id"]
    if not set(required).issubset(bundles_df.columns):
        raise ValueError("Missing Steam split columns")
    member_holdouts, publisher_holdouts, group_holdouts = {}, defaultdict(set), {}
    assignments = list(bundles_df[required].itertuples(index=False, name=None))
    for bundle, split, role, _, _ in assignments:
        if split not in SPLIT_PERCENT or (role not in VAL_ROLE_PERCENT if split == "val" else role is not None):
            raise ValueError("Invalid Steam split or val role")
        holdout = split, role
        canonical, labels = rows[bundle]
        if member_holdouts.setdefault(canonical, holdout) != holdout:
            raise ValueError("Canonical member set crosses splits or val roles")
        for label in labels:
            publisher_holdouts[label].add(holdout)
    publisher_overlap = sum(len(holdouts) > 1 for holdouts in publisher_holdouts.values())
    if split_mode == "publisher_isolated" and publisher_overlap:
        raise ValueError("Explicit publisher crosses splits or val roles")
    for bundle, split, role, member_id, split_id in assignments:
        holdout = split, role
        if group_holdouts.setdefault(split_ids[bundle], holdout) != holdout:
            raise ValueError("Split group crosses splits or val roles")
        if (member_id, split_id) != (member_ids[bundle], split_ids[bundle]):
            raise ValueError("Stale or inconsistent Steam group IDs")
    return {"status": "pass", "split_mode": split_mode, "member_set_overlap": 0,
            "split_group_overlap": 0, "publisher_overlap": publisher_overlap,
            "n_unlabeled_bundles": sum(not labels for _, labels in rows.values()),
            "n_member_set_groups": len(member_holdouts), "n_split_groups": len(group_holdouts),
            "groups_by_holdout": {name: sum(value == holdout for value in group_holdouts.values())
                                  for name, holdout in [("train", ("train", None)), ("test", ("test", None)),
                                                       *((role, ("val", role)) for role in VAL_ROLE_PERCENT)]}}


@dataclass(frozen=True)
class SteamBundleStats:
    """Unweighted train member-set frequencies and unordered pair counts."""

    item_counts: Mapping[int, int]
    pair_counts: Mapping[tuple[int, int], int]
    catalog: tuple[int, ...]
    n_train_member_sets: int

    def cooc_probabilities(self, request: PredictionRequest) -> dict[int, float]:
        """Mean P(candidate | anchor) across known observed neighbors, not calibrated.

        Each conditional is a pair count divided by the anchor's train count.
        With no known anchors, fall back to marginal train member-set frequency.
        Unseen candidates have probability zero. Observed items are never candidates.
        """
        anchors = sorted(set(request.observed_items) & self.item_counts.keys())
        if not anchors:
            return {item: self.item_counts.get(item, 0) / self.n_train_member_sets
                    if self.n_train_member_sets else 0.0 for item in request.candidate_pool}
        return {item: sum(self.pair_counts.get((min(item, anchor), max(item, anchor)), 0)
                          / self.item_counts[anchor] for anchor in anchors) / len(anchors)
                for item in request.candidate_pool}


def fit_steam_bundle_stats(bundles_df: pd.DataFrame) -> SteamBundleStats:
    """Fit only on train, once per canonical set so repeated listings cannot inflate counts."""
    train = {frozenset(_require_id(item) for item in items)
             for items in bundles_df.loc[bundles_df.split == "train", "items"]}
    item_counts = Counter(item for items in train for item in items)
    pair_counts = Counter(pair for items in train for pair in combinations(sorted(items), 2))
    catalog = tuple(sorted(item_counts, key=lambda item: (-item_counts[item], item)))
    return SteamBundleStats(item_counts, pair_counts, catalog, len(train))


@dataclass(frozen=True)
class SteamBundleInstance:
    """Evaluation-only labels and group keys; never passed to a ranker."""

    instance_id: str
    mask_id: str
    member_set_group_id: str
    split_group_id: str
    target_items: tuple[int, ...]
    domain_role: str = DOMAIN_ROLE


def build_steam_bundle_instances(
    bundles_df: pd.DataFrame, stats: SteamBundleStats, *, seed: int = 13,
    mask_mode: str = "half_bundle", observed_sizes: Sequence[int] = (1, 2, 3),
    min_bundle_size: int = 4, pool_size: int = 200, candidate_items: Sequence[int] | None = None,
) -> list[tuple[SteamBundleInstance, PredictionRequest]]:
    """Build eligible test instances and paired, ground-truth-free inference views.

    A seeded permutation of the sorted member set is shared by repeated listings
    and all masks. Half observes floor(size/2); fixed masks take nested prefixes
    and require min_bundle_size > max(observed_sizes) for one common cohort with
    at least one target per mask. The default pool retrieves the first N unobserved
    items by train frequency, then presents those items by ascending ID. Explicit
    independently predeclared candidates keep the caller's order.
    All unobserved members remain targets, even when absent from the pool.
    Requests use shuffled, run-local eligible-row ordinals shared across masks;
    original bundle IDs and both grouping keys stay on the evaluation side.
    """
    seed = _require_id(seed)
    if mask_mode not in MASK_MODES or min_bundle_size < 2 or pool_size < 1:
        raise ValueError("Expected a Steam mask mode, min_bundle_size >= 2 and pool_size >= 1")
    sizes = tuple(sorted(_require_id(size) for size in observed_sizes))
    if mask_mode == "fixed_observed" and (not sizes or not set(sizes) <= {1, 2, 3} or len(set(sizes)) != len(sizes)):
        raise ValueError("Fixed observed sizes must be a nonempty, distinct subset of 1, 2, 3")
    if mask_mode == "fixed_observed" and min_bundle_size <= max(sizes):
        raise ValueError("min_bundle_size must exceed the maximum fixed observed size to leave a target")
    candidates = stats.catalog if candidate_items is None else tuple(_require_id(item) for item in candidate_items)
    if len(set(candidates)) != len(candidates):
        raise ValueError("Declared candidates must be unique")
    pool_id = "train_frequency" if candidate_items is None else "independent_declared"
    result = []
    columns = ["bundle_id", "items", "member_set_group_id", "split_group_id"]
    test = bundles_df.loc[bundles_df.split == "test", columns].sort_values("bundle_id")
    eligible = [(bundle_id, canonical, member_group, split_group)
                for bundle_id, items, member_group, split_group in test.itertuples(index=False, name=None)
                if len(canonical := sorted({_require_id(item) for item in items})) >= min_bundle_size]
    ordinals = list(range(len(eligible)))
    Random(seed).shuffle(ordinals)
    for (bundle_id, canonical, member_group, split_group), ordinal in zip(eligible, ordinals, strict=True):
        request_id = f"steam-request-{ordinal}"
        rng = np.random.default_rng([seed, int(member_group.removeprefix("member-"))])
        permuted = [canonical[i] for i in rng.permutation(len(canonical))]
        for size in ((len(canonical) // 2,) if mask_mode == "half_bundle" else sizes):
            mask_id = mask_mode if mask_mode == "half_bundle" else f"fixed_observed_{size}"
            observed = permuted[:size]
            excluded = set(observed)
            pool = [item for item in candidates if item not in excluded][:pool_size]
            if candidate_items is None:
                pool.sort()
            instance = SteamBundleInstance(f"bundle-{bundle_id}:{mask_id}", mask_id, member_group, split_group,
                                           tuple(permuted[size:]))
            request = PredictionRequest("steam_bundle", request_id, request_id, mask_id,
                                        [], observed, pool, pool_id, metadata={"domain_role": DOMAIN_ROLE})
            result.append((instance, request))
    return result
