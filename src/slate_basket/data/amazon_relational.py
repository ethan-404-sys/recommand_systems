"""Stage C Amazon 2018 graph / 2023 specification join, with separate model and gold views."""

from __future__ import annotations

import ast
import csv
import gzip
import json
import math
import random
import re
import sqlite3
import tempfile
from collections import Counter, defaultdict
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal
from functools import cached_property
from html import unescape
from itertools import accumulate, groupby
from pathlib import Path
from types import MappingProxyType

import pandas as pd

from slate_basket.models.base import PredictionRequest
from slate_basket.models.l5_llm.semantic_ids import AMAZON_ALLOWED_TEXT_COLS, strict_amazon_item_texts

MODEL_COLUMNS = ("item_idx", "asin", "parent_asin", "leaf_category", "price", *AMAZON_ALLOWED_TEXT_COLS)
MISSING = {"", "none", "null", "nan", "n/a", "na", "unknown", "not applicable", "-"}

# Audited Stage A2 interface keys/patterns. Structured generic/binary values
# are not interfaces. This package does not import the frozen audit script.
INTERFACE_RULES = {
    "device": (r"compatib.*(?:devices?|models?|phones?)|(?:device|phone) models?|supported models?",
               r"\b(?:iphone\s*(?:se|x[rs]?|\d{1,2})(?:\s*(?:pro\s*max|pro|plus|mini|max))?"
               r"|galaxy\s*(?:[san]\s*\d{1,2}|note\s*\d{1,2}|z\s*(?:fold|flip)\s*\d)"
               r"(?:\s*(?:ultra|plus|fe))?|pixel\s*\d{1,2}(?:\s*(?:pro|a|xl))?)\b"),
    "mount": (r"(?:lens|camera) mount(?: type)?|mount(?:ing)? type",
              r"\b(?:canon\s*(?:ef[\s-]*s|ef[\s-]*m|ef|rf[\s-]*s|rf)|nikon\s*[fz]"
              r"|sony\s*[ea]|fuji(?:film)?\s*[xg]|leica\s*[lm]|micro\s*four\s*thirds)"
              r"(?:[ -]+mount)?\b|\b(?:ef[\s-]*[sm]|ef|rf[\s-]*s|rf|[efzxl])[- ]+mount\b"),
    "filter": (r"(?:lens )?filter (?:thread(?: size| diameter)?|size|diameter)",
               r"\b(?:\d{2,3}\s*mm(?=\s+(?:lens\s+)?(?:filter|thread))"
               r"|(?:filter(?: thread)?|thread size)[: ]+\d{2,3}\s*mm)\b"),
    "battery": (r"batter(?:y|ies)(?: (?:type|model|size|number|platform))?"
                r"|battery model number|battery cell composition",
                r"\b(?:lp[- ]?e\d{1,2}[a-z]?|np[- ]?f[a-z]?\d{2,4}|en[- ]?el\d{1,2}[a-z]?"
                r"|cr\d{3,4}|18650|21700|aaa|aa)\b"),
    "platform": (r"(?:battery|power tool|tool) platform",
                 r"\b(?:m12|m18|one\+|flexvolt|powerstack|lxt|xgt|power x.change)(?!\w)"),
    "connector": (r"(?:connector|connection|port)(?: type)?|hardware interface|"
                  r"connectivity(?: technology)?|(?:wireless|usb) standard",
                  r"\b(?:usb[ -]*(?:type[ -]*)?[ac]|micro[ -]*usb|mini[ -]*usb|lightning|"
                  r"micro[ -]*hdmi|mini[ -]*hdmi|hdmi|wi[ -]*fi\s*[4567](?:e)?"
                  r"|bluetooth(?:\s*\d(?:\.\d)?)?)\b"),
    "voltage": (r"(?:rated |input |output |battery )?voltage", r"\b\d{1,3}(?:\.\d+)?\s*(?:v|volts?)\b"),
    "shank": (r"(?:drill bit |bit )?shank(?: (?:type|size|diameter))?",
              r"\b(?:sds[ -]*(?:plus|max)|hex shank|round shank|\d+/\d+(?=[ -]+(?:in(?:ch)?[ -]+)?shank))\b"),
    "blade": (r"(?:saw )?blade (?:size|diameter|arbor(?: size)?)",
              r'\b\d+(?:[- ]\d+/\d+|\.\d+)?(?=[ -]*(?:["″]|in(?:ch)?\b)[ -]+(?:saw[ -]+)?blade)'),
    "memory": (r"(?:memory|storage|flash memory) (?:card(?: type)?|type|format)",
               r"\b(?:micro[ -]*sd(?:hc|xc)?|sdhc|sdxc|compactflash|cfexpress(?:\s+type\s+[ab])?|xqd)\b"),
    "product_model": (r"(?:item |product )?model(?: number| name)?", r"(?!)"),
}
NON_INTERFACE_VALUES = {"yes", "no", "true", "false", "included", "not included", "required", "not required"}
GENERIC_MOUNT_VALUES = {
    "wall", "wall mount", "ceiling", "deck", "tabletop", "door", "floor", "freestanding", "surface",
    "flush", "recessed", "under cabinet", "countertop", "pedestal", "clamp", "clip", "adhesive", "magnetic",
}
_KEYS = {name: re.compile(key, re.I) for name, (key, _) in INTERFACE_RULES.items() if name != "product_model"}
_TEXT = {name: re.compile(INTERFACE_RULES[name][1], re.I) for name in _KEYS}
_NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)"
_VOLTAGE = re.compile(
    rf"(?<![\w.])(?:(?P<low>{_NUMBER})\s*[-–—]\s*)?(?P<high>{_NUMBER})\s*"
    r"(?P<unit>millivolts?|mv|volts?|v)(?:[ \t]*(?P<current>ac|dc))?\b",
    re.I,
)
_CURRENT_TYPE = re.compile(r"\b(ac|dc)\b", re.I)
_VOLTAGE_ROLES = ("input_voltage", "output_voltage", "rated_voltage")
_VOLTAGE_CUE = re.compile(r"\b(input|output|rated)(?:\s+(?:ac|dc|voltage|rating|rated))*\s*[:=]?\s*(?:(?:ac|dc)\s*)?", re.I)
_FILTER = re.compile(rf"(?<![\w.])({_NUMBER})\s*(millimeters?|millimetres?|mm|centimeters?|centimetres?|cm)\b", re.I)
_CHEMISTRY = re.compile(
    r"\b(?:lithium[ -]+ion|li[ -]*ion|lithium[ -]+polymer|li[ -]*po|lithium|alkaline|"
    r"nickel[ -]+metal[ -]+hydride|ni[ -]*mh|nickel[ -]+cadmium|ni[ -]*cd|lead[ -]+acid)\b", re.I)
_KEYS["battery_chemistry"] = re.compile(r"(?:battery (?:cell )?)?(?:chemistry|composition)")
_BATTERY_MODEL = _TEXT.pop("battery")
_KEYS.pop("battery")
_KEYS["battery_model"] = re.compile(r"batter(?:y|ies)(?: (?:type|model|size|number))?|battery model number")
_KEYS["platform"] = re.compile(INTERFACE_RULES["platform"][0] + r"|battery platform", re.I)
_KEYS["voltage"] = re.compile(r"(?:battery )?voltage")
for _role in _VOLTAGE_ROLES:
    _prefix = _role.removesuffix("_voltage")
    _KEYS[_role] = re.compile(rf"(?:rated )?(?:ac |dc )?{_prefix}(?: (?:ac|dc))? voltage|{_prefix} voltage(?: ac| dc)?")
_TEXT.update(voltage=_VOLTAGE, battery_chemistry=_CHEMISTRY, battery_model=_BATTERY_MODEL)
_STRUCT = {**_TEXT, **dict.fromkeys(_VOLTAGE_ROLES, _VOLTAGE), "filter": _FILTER}
_SPEC_ALIASES = {"battery": "battery_model", "battery_type": "battery_model",
                 "battery_composition": "battery_chemistry", "battery_cell_composition": "battery_chemistry"}
_REL_ID = re.compile(r"[A-Z0-9_-]+", re.I)
_REL_URL = re.compile(r"/(?:dp|gp/product)/([a-z0-9]{10})(?:[/?#]|$)", re.I)
_ROLE_WEIGHTS = ("tuning", "calibration", "selection"), (4, 3, 3)
_EMPTY_SPECS = MappingProxyType({})
_EMPTY_LABELS = frozenset()
TRAIN_COMPAT_RULE_SOURCE = "train_text_interface"


def _values(value):
    if isinstance(value, (list, tuple, set)):
        for entry in value:
            yield from _values(entry)
    elif isinstance(value, (str, int, float)) and not isinstance(value, bool):
        cleaned = unescape(str(value)).strip()
        if cleaned.casefold() not in MISSING:
            yield cleaned


def _decode(line):
    try:
        result = json.loads(line)
    except json.JSONDecodeError:
        result = ast.literal_eval(line)
    if not isinstance(result, dict):
        raise ValueError("Amazon records must be objects")
    return result


def stream_amazon_records(path):
    """Read gzip/plain CSV or JSON-lines (also legacy Python dict literals)."""
    path = Path(path)
    compressed = path.suffix.lower() == ".gz"
    kind = path.with_suffix("").suffix.lower() if compressed else path.suffix.lower()
    with (gzip.open if compressed else open)(path, "rt", encoding="utf-8", newline="") as source:
        if kind == ".csv":
            yield from csv.DictReader(source)
        elif kind in {".json", ".jsonl"}:
            for i, line in enumerate(source, 1):
                if line.strip():
                    try:
                        yield _decode(line)
                    except (SyntaxError, ValueError, RecursionError) as exc:
                        raise ValueError(f"Malformed Amazon object at {path}:{i}") from exc
        else:
            raise ValueError(f"Unsupported Amazon file extension: {path.name}")


def _key(value):
    return re.sub(r"[^a-z0-9]+", " ", str(value).casefold()).strip()


def _voltage_range(match):
    scale = Decimal(".001") if match["unit"].startswith("m") else Decimal(1)
    high = Decimal(match["high"]) * scale
    low = Decimal(match["low"]) * scale if match["low"] is not None else high
    return low, high, match["current"]


def _normalize(dim, value, *, current_type=None):
    key = value.casefold().strip()
    if dim == "mount":
        key = re.sub(r"[- ]+mount$", "", key)
        key = re.sub(r"^(?:canon|nikon|sony|fuji(?:film)?|leica)\s+(?=(?:ef|rf))", "", key)
        key = {"e": "sony e", "f": "nikon f", "z": "nikon z", "x": "fujifilm x",
               "fuji x": "fujifilm x", "l": "leica l"}.get(key, key)
    elif dim == "filter" or dim.endswith("voltage"):
        if dim.endswith("voltage") and (match := _VOLTAGE.fullmatch(key)):
            low, high, current = _voltage_range(match)
            if low > high:
                return ""
            number = f"{low.normalize():f}-{high.normalize():f}" if low < high else f"{high.normalize():f}"
            return f"{number}v{current or current_type or ''}"
        if dim == "filter" and (match := _FILTER.search(key)):
            number, unit = match.groups()
            amount = Decimal(number) * (Decimal(10) if unit.startswith("c") else Decimal(1))
            return f"{amount.normalize():f}mm"
        return ""
    elif dim == "battery_chemistry":
        key = re.sub(r"[^a-z]", "", key)
        return {"liion": "lithiumion", "lipo": "lithiumpolymer", "nimh": "nickelmetalhydride",
                "nicd": "nickelcadmium"}.get(key, key)
    elif dim == "connector":
        key = re.sub(r"usb[ -]*type", "usb", key)
    elif dim == "shank":
        key = re.sub(r"[ -]+shank$", "", key)
    return re.sub(r"[^a-z0-9.+/]", "", key)


def _non_interface(value):
    return all(_key(part) in NON_INTERFACE_VALUES for part in value.split("/"))


def _generic_mount(value):
    return re.sub(r" (?:mount|mounted|mounting)$", "", _key(value)) in GENERIC_MOUNT_VALUES


def _voltage_labels(text, default_role="voltage", default_current=None):
    voltages = defaultdict(set)
    # Classify each mention separately. Role cues cannot cross sentence/field
    # boundaries or a previous voltage mention.
    previous_end = 0
    for match in _VOLTAGE.finditer(text):
        prefix = text[max(previous_end, match.start() - 80):match.start()]
        cues = list(_VOLTAGE_CUE.finditer(prefix))
        cue = cues[-1] if cues else None
        active_cue = cue and not prefix[cue.end():].strip()
        role = f"{cue[1].lower()}_voltage" if active_cue else default_role
        current = _CURRENT_TYPE.search(cue[0]) if active_cue else None
        if value := _normalize(role, match[0], current_type=current[1].lower() if current else default_current):
            voltages[role].add(value)
        previous_end = match.end()
    return {dim: frozenset(values) for dim, values in voltages.items()}


def extract_text_interfaces(text: str) -> dict[str, frozenset[str]]:
    found = {dim: labels for dim, pattern in _TEXT.items() if dim != "voltage"
             if (labels := frozenset(v for m in pattern.finditer(text) if (v := _normalize(dim, m[0]))))}
    return {**found, **_voltage_labels(text)}


def _structured_interfaces(row):
    """Only for the oracle: audited 2023 details and explicitly preprojected labels."""
    details = row.get("details")
    if isinstance(details, str) and details.lstrip().startswith("{"):
        details = _decode(details)
    pairs = [(_SPEC_ALIASES.get(dim, dim), value, "explicit")
             for key, value in row.items() if str(key).lower().startswith("spec__")
             for dim in (str(key)[6:].lower(),)]
    for key, val in (details.items() if isinstance(details, dict) else ()):
        key = _key(key)
        pairs.extend((dim, val, key) for dim, pattern in _KEYS.items() if pattern.fullmatch(key))
    labels = defaultdict(set)
    for dim, val, key in pairs:
        if dim not in _STRUCT:
            continue
        for entry in _values(val):
            if _non_interface(entry):
                continue
            if dim.endswith("voltage"):
                entry = entry.strip()
                current = _CURRENT_TYPE.search(key)
                voltage = entry + "v" if re.fullmatch(_NUMBER, entry) else entry
                for role, values in _voltage_labels(voltage, dim, current[1] if current else None).items():
                    labels[role].update(values)
                continue
            if dim == "battery_model":
                # A generic "Battery Type" field often contains chemistry,
                # sometimes alongside a model. Never compare the two domains.
                for match in _CHEMISTRY.finditer(entry):
                    labels["battery_chemistry"].add(_normalize("battery_chemistry", match[0]))
                entry = _CHEMISTRY.sub(" ", entry)
            tokens = [m[0] for m in _STRUCT[dim].finditer(entry)]
            if not tokens:
                if dim == "filter" and re.fullmatch(_NUMBER, entry.strip()):
                    tokens = [entry.strip() + "mm"]
                elif dim in {"filter", "battery_model"}:
                    continue
                if dim == "mount" and not (key == "explicit" or key.startswith(("lens ", "camera "))):
                    continue
                if not tokens:
                    tokens = re.split(r"[,;|]|\s+(?:and|or|/)\s+", entry, flags=re.I)
            for token in tokens:
                parts = token.split("/") if dim == "mount" else [token]
                if not any(_generic_mount(part) for part in parts):
                    parts = [token]
                for part in _values(parts):
                    if not _non_interface(part) and not (dim == "mount" and _generic_mount(part)):
                        if normalized := _normalize(dim, part):
                            labels[dim].add(normalized)
    return {dim: frozenset(v) for dim, v in labels.items()} if labels else _EMPTY_SPECS


def _asin(value):
    return next(_values(value), "").upper()


def _category_paths(raw):
    if isinstance(raw, (list, tuple)):
        paths = raw if any(isinstance(x, (list, tuple)) for x in raw) else [raw]
    else:
        paths = [raw]
    return [[v for v in _values(p) if v.casefold() not in {"see more", "show more"}] for p in paths]


def _category_path_label(paths):
    return " > ".join(min(paths, key=lambda p: (-len(p), [s.casefold() for s in p], p), default=()))


def _leaf(row):
    if direct := next(_values(row.get("leaf_category")), ""):
        return direct
    return _category_path_label(_category_paths(row.get("categories") or row.get("category")))


def normalize_department(department):
    if department is None:
        return None
    if not isinstance(department, str) or not (department := unescape(department).strip()):
        raise ValueError("Amazon department must be a nonempty category token")
    return department


def _scoped_leaf(row, department_key):
    """Resolve membership and leaf from the same department-matching paths."""
    def tokens(path):
        return [part for label in path for token in label.split(">") if (part := token.strip())]

    def matches(path):
        return any(part.casefold() == department_key for part in path)

    paths = [path for field in ("categories", "category") for labels in _category_paths(row.get(field))
             if matches(path := tokens(labels))]
    direct = next(_values(row.get("leaf_category")), "")
    explicit = tokens([direct])
    if len(explicit) == 1 and any(path[-1].casefold() == direct.casefold() for path in paths):
        return direct  # retain a stable explicit leaf, not an unrelated path or ancestor
    if matches(explicit) and (len(explicit) > 1 or not paths):
        paths.append(explicit)
    return _category_path_label(paths)


def _price(value):
    try:
        p = float(next(_values(value), "").removeprefix("$").replace(",", ""))
    except ValueError:
        return None
    return p if math.isfinite(p) and p >= 0 else None


def _model_projection(row, child, parent, *, scoped_leaf=None):
    # Explicit allowlist: never copy the raw record, and never look at specs/options/edges.
    bullets = " ".join(dict.fromkeys(_values([row.get(k) for k in ("bullet_points", "features", "feature")])))
    return (child or parent, parent, _leaf(row) if scoped_leaf is None else scoped_leaf, _price(row.get("price")),
            " ".join(_values(row.get("title"))), bullets, " ".join(_values(row.get("description"))))


def _child_variants(row):
    """Recognize explicit IDs, never infer child IDs from option text or image variants."""
    for field in ("child_asins", "variant_asins", "children", "variants", "variations"):
        raw = row.get(field)
        if isinstance(raw, dict):
            raw = [raw, *raw.values()]
        if isinstance(raw, (list, tuple)):
            for val in raw:
                if isinstance(val, dict) and (child := _asin(val.get("asin") or val.get("child_asin"))):
                    yield child, val
                elif field in {"child_asins", "variant_asins"} and isinstance(val, str) and _REL_ID.fullmatch(val):
                    yield val.upper(), {}


def _links(value):
    if isinstance(value, dict):
        for key, val in value.items():
            if str(key).casefold() in {"asin", "parent_asin", "asins", "items", "item_id", "id",
                                      "products", "product", "url", "link"}:
                yield from _links(val)
            elif re.fullmatch(r"[A-Z0-9]{10}", str(key), re.I):
                yield str(key).upper()
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _links(v)
    elif isinstance(value, str):
        if match := _REL_URL.search(value):
            yield match[1].upper()
        elif _REL_ID.fullmatch(value.strip()):
            yield value.strip().upper()
        elif value.lstrip().startswith(("[", "{")):
            yield from _links(json.loads(value))


def _edge_projection(row):
    related = row.get("related") if isinstance(row.get("related"), dict) else {}
    names = {"substitute": ("also_view", "also_viewed"),
             "complement": ("also_buy", "also_bought", "bought_together")}
    return {kind: set(_links([src.get(key) for src in (row, related) for key in keys]))
            for kind, keys in names.items()}


def _label_set(value):
    if isinstance(value, str):
        return frozenset([value]) if value else frozenset()
    return frozenset(value) if isinstance(value, (list, tuple, set, frozenset)) else frozenset()


@dataclass(frozen=True, init=False)
class CompatibilityOracle:
    metadata: pd.DataFrame
    substitute_edges: frozenset[tuple[int, int]]
    complement_edges: frozenset[tuple[int, int]]
    specs_by_item: Mapping[int, Mapping[str, frozenset[str]]]
    spec_columns: tuple[str, ...]

    def __init__(self, items, substitute_edges, complement_edges, *, specs_by_item=None, spec_columns=()):
        columns = tuple(c for c in items if c.startswith("spec__"))
        if specs_by_item is None:
            specs_by_item = {i: labels for i, *values in items[["item_idx", *columns]].itertuples(index=False, name=None)
                             if (labels := {c: v for c, val in zip(columns, values, strict=True) if (v := _label_set(val))})}
        object.__setattr__(self, "metadata", items.drop(columns=list(columns)) if columns else items)
        object.__setattr__(self, "specs_by_item", MappingProxyType(specs_by_item))
        object.__setattr__(self, "spec_columns", columns or tuple(spec_columns))
        object.__setattr__(self, "substitute_edges", substitute_edges)
        object.__setattr__(self, "complement_edges", complement_edges)

    @classmethod
    def from_item_records(cls, records, substitute_edges, complement_edges):
        specs, columns = {}, dict.fromkeys(f"spec__{dim}" for dim in _KEYS)

        def metadata():
            for row in records:
                fields, labels = {}, {}
                for col, value in row.items():
                    if col.startswith("spec__"):
                        columns[col] = None
                        if label := _label_set(value):
                            labels[col] = label
                    else:
                        fields[col] = value
                if labels:
                    specs[row["item_idx"]] = labels
                yield fields

        return cls(pd.DataFrame.from_records(metadata()), substitute_edges, complement_edges,
                   specs_by_item=specs, spec_columns=columns)

    def item_records(self):
        """Stream sparse oracle rows for the prepared cohort, not the dense legacy view."""
        for values in self.metadata.itertuples(index=False, name=None):
            row = dict(zip(self.metadata.columns, values, strict=True))
            yield {**row, **self.specs_for(row["item_idx"])}

    def specs_for(self, item):
        return self.specs_by_item.get(item, _EMPTY_SPECS)

    @cached_property
    def items(self):
        """Backwards-compatible dense view, materialized only on explicit access."""
        return self.metadata.assign(**{c: [self.specs_for(i).get(c, _EMPTY_LABELS) for i in self.metadata.item_idx]
                                       for c in self.spec_columns})

    def relation(self, anchor, target):
        sub = (anchor, target) in self.substitute_edges
        comp = (anchor, target) in self.complement_edges
        return "ambiguous" if sub and comp else "complement" if comp else "substitute" if sub else "unknown"


@dataclass(frozen=True)
class NextItemEvent:
    """Held-out labels; never pass the event object to a model."""

    user_id: str
    history: tuple[int, ...]
    target_item: int
    split: str
    val_role: str | None = None


@dataclass(frozen=True)
class TrainCompatibilityTable:
    item_attributes: dict[int, dict[str, frozenset[str]]]
    co_purchase_counts: dict[tuple[int, int], int]

    @property
    def source(self):
        return TRAIN_COMPAT_RULE_SOURCE

    def __call__(self, a, b) -> bool | None:
        return compare_interfaces(self.item_attributes.get(a, {}), self.item_attributes.get(b, {}))


def compare_interfaces(a, b):
    """Only shared hard specifications can certify compatibility or impose a veto."""
    checks = []
    chemistry_disagrees = False
    for dim in a.keys() & b.keys():
        if not (a[dim] and b[dim]):
            continue
        if dim.removeprefix("spec__") == "battery_chemistry":
            chemistry_disagrees |= not bool(a[dim] & b[dim])
            continue
        if not dim.endswith("voltage"):
            checks.append(bool(a[dim] & b[dim]))
            continue
        matches = []
        for va in a[dim]:
            for vb in b[dim]:
                ma, mb = _VOLTAGE.fullmatch(va.casefold()), _VOLTAGE.fullmatch(vb.casefold())
                if not ma or not mb:
                    matches.append(None)
                    continue
                lo_a, hi_a, ac_a = _voltage_range(ma)
                lo_b, hi_b, ac_b = _voltage_range(mb)
                if hi_a < lo_b or hi_b < lo_a or (ac_a and ac_b and ac_a != ac_b):
                    matches.append(False)
                else:
                    matches.append(True if ac_a == ac_b else None)
        checks.append(True if True in matches else None if None in matches else False)
    return False if False in checks else None if chemistry_disagrees or not checks or None in checks else True


@dataclass(frozen=True)
class AmazonModelData:
    items_model: pd.DataFrame
    train_sequences: dict[str, tuple[int, ...]]
    train_compat_table: TrainCompatibilityTable
    complement_leaves_by_leaf: dict[str, frozenset[str]]
    accessory_source: str = "train_cross_leaf_cooc"
    min_train_cooc_count: int = 2
    train_group_sizes: dict[str, tuple[int, ...]] | None = None


@dataclass(frozen=True)
class AmazonRelationalData:
    model: AmazonModelData
    compatibility_oracle: CompatibilityOracle
    validation: tuple[NextItemEvent, ...]
    test: tuple[NextItemEvent, ...]
    interaction_source: str = "2018"
    allow_cross_period_text: bool = False
    n_users_excluded_timestamp_tie: int = 0
    department: str | None = None

    @property
    def items_model(self):
        return self.model.items_model


def validate_accessory_leaves(mapping):
    """Normalize an ex-ante leaf map without consulting test events or oracle labels."""
    if mapping is None:
        return None
    if not isinstance(mapping, Mapping):
        raise ValueError("Pre-registered accessory leaves must be an anchor-leaf mapping")
    result = {}
    for anchor, targets in mapping.items():
        if (not isinstance(anchor, str) or not anchor.strip()
                or not isinstance(targets, (list, tuple, set, frozenset))
                or any(not isinstance(t, str) or not t.strip() or t == anchor for t in targets)):
            raise ValueError("Accessory leaf map needs nonempty leaf names and distinct cross-leaf targets")
        result[anchor] = frozenset(targets)
    return result


def train_group_ends(sequence, group_sizes):
    """Exclusive offsets of timestamp groups; None means all singleton groups."""
    if group_sizes is None:
        return None
    if any(type(size) is not int or size < 1 for size in group_sizes) or sum(group_sizes) != len(sequence):
        raise ValueError("Training timestamp group sizes must partition the history")
    ends = tuple(accumulate(group_sizes))
    return ends if any(size > 1 for size in group_sizes) else None


def _train_transitions(seq, ends):
    return (zip(seq, seq[1:]) if ends is None else
            ((a, b) for i, j, k in zip((0, *ends), ends, ends[1:]) for a in seq[i:j] for b in seq[j:k]))


def _count_leaf_transition(counts, leaves, a, b):
    source, target = leaves[a], leaves[b]
    if source and target and source != target:
        counts[source, target] += 1


def _cooc_accessory_leaves(counts, minimum):
    complements = defaultdict(set)
    for (anchor, target), count in counts.items():
        if count >= minimum:
            complements[anchor].add(target)
    return {a: frozenset(b) for a, b in complements.items()}


def _validate_min_train_cooc_count(minimum):
    if type(minimum) is not int or minimum < 2:
        raise ValueError("min_train_cooc_count must be an integer >= 2")


def fit_train_compatibility(items_model, train_sequences, *, accessory_leaves_by_anchor_leaf=None,
                            train_group_sizes=None,
                            min_train_cooc_count=2):
    """Compatibility from train text; directed cross-leaf proxy requires repeated train transitions."""
    _validate_min_train_cooc_count(min_train_cooc_count)
    preregistered = validate_accessory_leaves(accessory_leaves_by_anchor_leaf)
    train_items = {i for seq in train_sequences.values() for i in seq}
    eligible = items_model[items_model.item_idx.isin(train_items)]
    attrs = {i: extract_text_interfaces(text) for i, text in
             zip(eligible.item_idx, strict_amazon_item_texts(eligible), strict=True)}
    leaves = dict(zip(eligible.item_idx, eligible.leaf_category, strict=True))
    edge_counts = Counter()
    leaf_counts = Counter()
    for user, seq in train_sequences.items():
        ends = train_group_ends(seq, train_group_sizes.get(user) if train_group_sizes is not None else None)
        for a, b in _train_transitions(seq, ends):
            edge_counts[a, b] += 1
            if preregistered is None:
                _count_leaf_transition(leaf_counts, leaves, a, b)
    table = TrainCompatibilityTable(attrs, dict(edge_counts))
    return table, preregistered if preregistered is not None else _cooc_accessory_leaves(leaf_counts, min_train_cooc_count)


def _catalog(meta_2018, meta_2023, *, interaction_source, allow_cross_period_text, department=None):
    if interaction_source not in {"2018", "2023"}:
        raise ValueError("interaction_source must be '2018' or '2023'")
    period = int(interaction_source)
    department_key = department.casefold() if department is not None else None
    projections = {}
    aliases_by_year = {y: defaultdict(set) for y in (2018, 2023)}
    edge_sets = {"substitute": defaultdict(set), "complement": defaultdict(set)}
    specs, variants = defaultdict(dict), defaultdict(set)
    child_specs = defaultdict(dict)
    years = {2018: set(), 2023: set()}
    for year, path in ((2023, meta_2023), (2018, meta_2018)):
        for row in stream_amazon_records(path):
            scoped_leaf = _scoped_leaf(row, department_key) if department_key is not None else None
            if scoped_leaf == "":
                continue
            child = _asin(row.get("asin") or row.get("child_asin"))
            parent = _asin(row.get("parent_asin")) or child
            if not parent:
                raise ValueError(f"Amazon {year} metadata row missing asin/parent_asin")
            children = list(_child_variants(row))
            explicit_children = {a for a, _ in children} | ({child} if child and child != parent else set())
            explicit_children.discard(parent)
            for variant in explicit_children:
                aliases_by_year[year][variant].add(parent)
            years[year].add(parent)
            if year == period or allow_cross_period_text:
                key = year, parent
                proposal = _model_projection(row, child, parent, scoped_leaf=scoped_leaf)
                if key not in projections or _projection_key(proposal) < _projection_key(projections[key]):
                    projections[key] = proposal
            if year == 2018:
                for kind, links in _edge_projection(row).items():
                    if links:
                        edge_sets[kind][parent].update(links)
            else:
                if explicit_children:
                    variants[parent].update(explicit_children)
                for variant, record in [(child, row), *children]:
                    for dim, vals in _structured_interfaces(record).items():
                        col = f"spec__{dim}"
                        specs[parent][col] = specs[parent].get(col, _EMPTY_LABELS) | vals
                        if variant in explicit_children:
                            current = child_specs[parent, variant]
                            current[col] = current.get(col, _EMPTY_LABELS) | vals
    # Do not use future aliases to decide which items exist, assign IDs,
    # or resolve interactions. Only the oracle may join releases.
    aliases = {year: {a: next(iter(parents)) for a, parents in mapping.items()
                     if len(parents) == 1 and a not in years[year]}
               for year, mapping in aliases_by_year.items()}
    legacy_to_modern = {p: aliases[2023].get(p, p) for p in years[2018]}
    legacy_by_modern = defaultdict(list)
    for legacy_id, modern_id in sorted(legacy_to_modern.items()):
        legacy_by_modern[modern_id].append(legacy_id)
    selected = {p: projections[period, p] for p in years[period]}
    if allow_cross_period_text:
        for p, same_period in selected.items():
            if period == 2018:
                other = projections.get((2023, legacy_to_modern[p]))
            else:
                other = min((projections[2018, q] for q in legacy_by_modern.get(p, ())),
                            key=_projection_key, default=None)
            if other is not None:
                selected[p] = (*same_period[:4], *(b or a for a, b in zip(same_period[4:], other[4:], strict=True)))
    item_ids = {p: i for i, p in enumerate(sorted(selected))}
    items = pd.DataFrame.from_records(
        [(i, *selected[p]) for p, i in item_ids.items()],
        columns=MODEL_COLUMNS,
    )
    lookup = {**item_ids, **{a: item_ids[p] for a, p in aliases[period].items()}}
    oracle_rows = []
    item_specs = {}
    for p, i in item_ids.items():
        modern_id = legacy_to_modern[p] if period == 2018 else p
        labels = specs.get(modern_id, _EMPTY_SPECS)
        if labels:
            item_specs[i] = labels
        known_children = variants.get(modern_id, ())
        child_ids = {c for c in known_children if aliases[2023].get(c) == modern_id}
        hard_dims = labels.keys() - {"spec__battery_chemistry"}
        value_sets = defaultdict(set)
        child_counts = Counter()
        for child in child_ids:
            for dim, vals in child_specs.get((modern_id, child), _EMPTY_SPECS).items():
                if dim in hard_dims:
                    value_sets[dim].add(vals)
                    child_counts[dim] += 1
        # A witnessed conflict proves mixing even with incomplete data. In
        # contrast, agreement among only some children cannot certify absence.
        comparable = {dim for dim, count in child_counts.items() if count >= 2}
        confirmed_mixed = any(len(value_sets[dim]) > 1 for dim in comparable)
        complete = len(known_children) >= 2 and bool(hard_dims) and all(
            child_counts[dim] == len(known_children) for dim in hard_dims
        )
        mixed = confirmed_mixed or any(len(labels[dim]) > 1 for dim in hard_dims - comparable)
        oracle_rows.append({"item_idx": i, "leaf_category": selected[p][2], "oracle_parent_asin": modern_id,
                            "seen_2018": bool(legacy_by_modern.get(modern_id)), "seen_2023": modern_id in years[2023],
                            "n_explicit_child_ids": len(known_children),
                            "explicit_child_variant_evidence": confirmed_mixed or complete,
                            "confirmed_mixed_parent": confirmed_mixed,
                            "n_children_with_structured_evidence": sum((modern_id, c) in child_specs for c in child_ids),
                            "mixed_parent": mixed})

    def map_relation_id(asin):
        historical = aliases[2018].get(asin, asin)
        if period == 2018:
            return item_ids.get(historical)
        return item_ids.get(legacy_to_modern.get(historical, aliases[2023].get(asin, historical)))

    def mapped_edges(kind):
        return frozenset((source, target) for a, links in edge_sets[kind].items()
                         if (source := map_relation_id(a)) is not None
                         for b in links if (target := map_relation_id(b)) is not None and source != target)

    oracle = CompatibilityOracle(pd.DataFrame.from_records(oracle_rows), mapped_edges("substitute"),
                                 mapped_edges("complement"), specs_by_item=item_specs,
                                 spec_columns=(f"spec__{dim}" for dim in _KEYS))
    return items, oracle, lookup


def _projection_key(projected):
    asin, _, leaf, price, *text = projected
    return (not bool(leaf), -sum(map(bool, text)), asin, leaf, price is None, price or 0, tuple(text))


def _interaction_rows(reviews_2018, ratings_2023, lookup, interaction_source, *, scoped=False):
    if interaction_source not in {"2018", "2023"}:
        raise ValueError("interaction_source must be '2018' or '2023'")
    legacy = interaction_source == "2018"
    path = reviews_2018 if legacy else ratings_2023
    if path is None:
        raise ValueError(f"Missing Amazon {interaction_source} interaction file")
    for row in stream_amazon_records(path):
        child, parent = _asin(row.get("asin")), _asin(row.get("parent_asin"))
        item = lookup.get(parent, lookup.get(child, -1))
        if scoped and item < 0:
            continue
        user = next(_values(row.get("reviewerID" if legacy else "user_id")), "")
        timestamp = row.get("unixReviewTime" if legacy else "timestamp")
        if (not user or not (child or parent) or not re.fullmatch(r"\d{1,18}", str(timestamp))):
            raise ValueError(f"Malformed Amazon {interaction_source} interaction (user, item or timestamp)")
        yield user, int(timestamp), child or parent, item


def _ordered_user_histories(reviews_2018, ratings_2023, lookup, scratch_dir=None, *, interaction_source="2018", scoped=False):
    # External grouping/sort: ratings can greatly outnumber catalog items.
    # Exact same-identity duplicates are collapsed. Distinct items at the same
    # time form a group; file order never decides a held-out event or an anchor.
    with tempfile.TemporaryDirectory(prefix="stage_c_interactions_", dir=scratch_dir) as scratch:
        with closing(sqlite3.connect(Path(scratch) / "interactions.sqlite")) as conn:
            conn.execute("PRAGMA temp_store=FILE")
            conn.execute("""CREATE TABLE events (
                user TEXT, stamp INTEGER, identity TEXT, item INTEGER,
                PRIMARY KEY (user, stamp, identity, item)) WITHOUT ROWID""")
            conn.executemany("INSERT OR IGNORE INTO events (user, stamp, identity, item) VALUES (?, ?, ?, ?)",
                             _interaction_rows(reviews_2018, ratings_2023, lookup, interaction_source, scoped=scoped))
            conn.commit()
            rows = conn.execute("SELECT user,stamp,item FROM events ORDER BY user,stamp,identity,item")
            for user, records in groupby(rows, key=lambda r: r[0]):
                yield user, tuple(tuple(r[2] for r in group) for _, group in groupby(records, key=lambda r: r[1]))


def _split_sequence(groups):
    """Return deterministic order within train only; refuse ambiguous holdout boundaries."""
    sequence = tuple(item for group in groups for item in group)
    tied_boundary = len(sequence) >= 3 and (len(groups) < 3 or len(groups[-2]) != 1 or len(groups[-1]) != 1)
    return sequence, tied_boundary


def _test_event(user, seq):
    if len(seq) >= 3 and seq[-2] >= 0:
        return NextItemEvent(user, tuple(i for i in seq[:-1] if i >= 0), seq[-1], "test")
    return None


def _train_prefix(groups):
    known_groups = [known for group in groups[:-2] if (known := tuple(i for i in group if i >= 0))]
    return tuple(i for group in known_groups for i in group), tuple(map(len, known_groups))


def temporal_next_item_split(users, *, seed=13):
    """Per-user timestamp-grouped train prefix, penultimate val, last test.

    Unknown catalog items retain their chronological position during the cut.
    A cold target counts as a miss; an unknown immediate anchor cannot be
    evaluated in this interface and is not silently replaced by an older item.
    """
    train, group_sizes, validation, test = {}, {}, [], []
    n_tied = 0
    chronological = sorted(users.items()) if isinstance(users, Mapping) else users
    for user, groups in chronological:
        seq, tied_boundary = _split_sequence(groups)
        if tied_boundary:
            n_tied += 1
            continue
        train[user], sizes = _train_prefix(groups)
        if any(size > 1 for size in sizes):
            group_sizes[user] = sizes
        if len(seq) >= 3:
            if len(groups[-3]) == 1 and groups[-3][0] >= 0:
                validation.append((user, train[user], seq[-2]))
            if event := _test_event(user, seq):
                test.append(event)
    roles, weights = _ROLE_WEIGHTS
    counts = [len(validation) * w // 10 for w in weights]
    order = sorted(range(3), key=lambda i: (-(len(validation) * weights[i] % 10), i))
    for i in order[:len(validation) - sum(counts)]:
        counts[i] += 1
    random.Random(seed).shuffle(validation)
    assignment = [role for role, count in zip(roles, counts, strict=True) for _ in range(count)]
    val = tuple(NextItemEvent(*args, "val", role) for args, role in zip(validation, assignment, strict=True))
    return train, val, tuple(test), n_tied, group_sizes


def load_amazon_relational(meta_2018, reviews_2018, meta_2023, ratings_2023, *, seed=13, scratch_dir=None,
                           interaction_source="2018", allow_cross_period_text=False,
                           accessory_leaves_by_anchor_leaf=None, min_train_cooc_count=2, department=None):
    department = normalize_department(department)
    items, oracle, lookup = _catalog(meta_2018, meta_2023, interaction_source=interaction_source,
                                     allow_cross_period_text=allow_cross_period_text, department=department)
    if items.empty:
        raise ValueError("Empty Amazon catalog")
    train, val, test, n_tied, group_sizes = temporal_next_item_split(
        _ordered_user_histories(reviews_2018, ratings_2023, lookup, scratch_dir,
                                interaction_source=interaction_source, scoped=department is not None), seed=seed)
    compat, leaves = fit_train_compatibility(items, train, accessory_leaves_by_anchor_leaf=accessory_leaves_by_anchor_leaf,
                                            train_group_sizes=group_sizes,
                                            min_train_cooc_count=min_train_cooc_count)
    source = "train_cross_leaf_cooc" if accessory_leaves_by_anchor_leaf is None else "preregistered"
    model = AmazonModelData(items, train, compat, leaves, source, min_train_cooc_count, group_sizes)
    return AmazonRelationalData(model, oracle, val, test, interaction_source, allow_cross_period_text, n_tied, department)


def make_prediction_request(user_id, history, candidate_pool, *, candidate_categories=None, item_prices=None,
                            request_id="next", pool_id="stage_c"):
    """Build a request from deployment inputs only; no label-bearing argument."""
    if not history:
        raise ValueError("Next-item requests need a chronological anchor")
    return PredictionRequest("amazon_cross_version", str(user_id), str(request_id), "next_item",
                             list(history), [], list(candidate_pool), pool_id,
                             dict(candidate_categories or {}), dict(item_prices or {}))


def audit_amazon_cross_version_join(data: AmazonRelationalData):
    """Coverage and worst-case mixed-rate gate on the full same-period catalog."""
    counts = _collect_audit_events(data.compatibility_oracle, data.test)
    return {**_summarize_join(data.items_model, data.compatibility_oracle, data.model.complement_leaves_by_leaf, *counts),
            "n_users_excluded_timestamp_tie": data.n_users_excluded_timestamp_tie,
            "interaction_source": data.interaction_source, "allow_cross_period_text": data.allow_cross_period_text,
            "department": data.department}


def audit_amazon_cross_version_files(meta_2018, reviews_2018, meta_2023, ratings_2023, *, scratch_dir=None,
                                     interaction_source="2018", allow_cross_period_text=False, department=None,
                                     accessory_leaves_by_anchor_leaf=None, min_train_cooc_count=2):
    """Audit without retaining per-user train, validation or test tables in RAM."""
    department = normalize_department(department)
    _validate_min_train_cooc_count(min_train_cooc_count)
    preregistered = validate_accessory_leaves(accessory_leaves_by_anchor_leaf)
    items, oracle, lookup = _catalog(meta_2018, meta_2023, interaction_source=interaction_source,
                                     allow_cross_period_text=allow_cross_period_text, department=department)
    if items.empty:
        raise ValueError("Empty Amazon catalog")
    histories = _ordered_user_histories(reviews_2018, ratings_2023, lookup, scratch_dir,
                                        interaction_source=interaction_source, scoped=department is not None)
    leaves = dict(zip(items.item_idx, items.leaf_category, strict=True))
    leaf_counts = Counter()
    n_tied = 0

    def test_events():
        nonlocal n_tied
        for user, groups in histories:
            seq, tied_boundary = _split_sequence(groups)
            if tied_boundary:
                n_tied += 1
                continue
            if preregistered is None:
                train, sizes = _train_prefix(groups)
                for a, b in _train_transitions(train, train_group_ends(train, sizes)):
                    _count_leaf_transition(leaf_counts, leaves, a, b)
            if event := _test_event(user, seq):
                yield event

    counts = _collect_audit_events(oracle, test_events())
    complements = preregistered if preregistered is not None else _cooc_accessory_leaves(leaf_counts, min_train_cooc_count)
    audit = _summarize_join(items, oracle, complements, *counts)
    return {**audit, "n_users_excluded_timestamp_tie": n_tied,
            "interaction_source": interaction_source, "allow_cross_period_text": allow_cross_period_text,
            "department": department}


def _collect_audit_events(oracle, test_events):
    # Bound the streaming audit by distinct graph edges, not by number of users.
    pairs = Counter()
    n_test, n_unmapped_target = 0, 0
    for event in test_events:
        n_test += 1
        n_unmapped_target += event.target_item < 0
        pair = event.history[-1], event.target_item
        if pair in oracle.complement_edges:
            pairs[pair] += 1
    return pairs, n_test, n_unmapped_target


def _summarize_join(items_model, oracle, complement_leaves, pairs, n_test, n_unmapped_target):
    from slate_basket.evaluation.compatibility import RELATION_DEFINITION, classify_next_item_relation

    catalog = oracle.metadata
    leaf_by_item = dict(zip(items_model.item_idx, items_model.leaf_category, strict=True))
    comp_anchors = Counter()
    for (anchor, target), count in pairs.items():
        if classify_next_item_relation(anchor, target, oracle, leaf_by_item, complement_leaves) == "complement":
            comp_anchors[anchor] += count

    def audit_group(rows):
        known = sum(i in oracle.specs_by_item for i in rows.item_idx)
        # Catalog items stay historical, but an oracle parent contributes one
        # evidence unit per leaf even when many historical child ASINs join it.
        parents = rows.drop_duplicates("oracle_parent_asin")
        covered = parents.explicit_child_variant_evidence
        mixed = int(parents.mixed_parent.sum())
        evidence = int(covered.sum())
        evidenced_mixed = int(parents.loc[covered, "confirmed_mixed_parent"].sum())
        n = len(parents)
        unevidenced = n - evidence
        spec_coverage = known / len(rows) if len(rows) else None
        mixed_rate = mixed / n if n else None
        evidenced_rate = evidenced_mixed / evidence if evidence else None
        upper = (evidenced_mixed + unevidenced) / n if n else None
        mixed_gate = True if evidence and evidenced_rate <= .30 and upper <= .30 else None
        n_comp = sum(comp_anchors[i] for i in rows.item_idx)
        return {"n_items": len(rows), "n_parents": n, "n_joined": int((rows.seen_2018 & rows.seen_2023).sum()),
                "n_items_with_structured_specs": known, "structured_spec_coverage": spec_coverage,
                "spec_gate_passed": spec_coverage >= .40 if spec_coverage is not None else None,
                "n_parents_with_explicit_child_ids": int(parents.n_explicit_child_ids.gt(0).sum()),
                "n_parents_with_child_ids_and_interface_evidence": evidence,
                "n_unevidenced_parents": unevidenced, "n_mixed_evidenced_parents": evidenced_mixed,
                "n_observed_mixed_parents": mixed,
                "mixed_parent_rate": mixed_rate, "mixed_parent_rate_among_evidenced": evidenced_rate,
                "mixed_parent_rate_worst_case_upper_bound": upper, "mixed_parent_gate_passed": mixed_gate,
                "n_complement_test_events": n_comp, "complement_gate_passed": n_comp >= 2000}

    leaves = [{"leaf_category": leaf, **audit_group(frame)}
              for leaf, frame in catalog.groupby("leaf_category", sort=True) if leaf]
    total = audit_group(catalog)
    comp_n = sum(comp_anchors.values())
    qualified = [row for row in leaves if row["spec_gate_passed"] is True and row["mixed_parent_gate_passed"] is True]
    qualified_n = sum(row["n_complement_test_events"] for row in qualified)
    uncertain_n = sum(row["n_complement_test_events"] for row in leaves
                      if row["spec_gate_passed"] is True and row["mixed_parent_gate_passed"] is None)
    gate = True if qualified_n >= 2000 else None if qualified_n + uncertain_n >= 2000 else False
    # Post-hoc field-vs-text check only, never used to fit deployment attributes.
    text = items_model.set_index("item_idx")
    n_compared, n_equal = 0, 0
    compare_items = text.loc[list(oracle.specs_by_item)]
    for present, structured in zip(strict_amazon_item_texts(compare_items),
                                   oracle.specs_by_item.values(), strict=True):
        if present:
            inferred = extract_text_interfaces(present)
            n_compared += 1
            n_equal += all(inferred.get(col[6:]) == label for col, label in structured.items())
    return {**total, "relation_definition": RELATION_DEFINITION,
            "n_test_events": n_test, "n_unmapped_test_targets": n_unmapped_target,
            "n_complement_test_events": comp_n, "complement_gate_passed": comp_n >= 2000,
            "n_qualified_leaves": len(qualified), "n_complement_test_events_in_qualified_leaves": qualified_n,
            "scientific_gate_passed": gate,
            "text_spec_consistency": {"n_compared": n_compared, "n_exact_agreements": n_equal,
                                      "agreement_rate": n_equal / n_compared if n_compared else None},
            "leaves": leaves}
