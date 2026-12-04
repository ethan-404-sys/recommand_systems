"""Stage D salience and SID interfaces; only Stage C model-side text is admissible."""

import re
from collections import defaultdict
from collections.abc import Mapping
from operator import index

import numpy as np
from sklearn.linear_model import Ridge

from slate_basket.data.amazon_relational import extract_text_interfaces
from slate_basket.models.l5_llm.semantic_ids import strict_amazon_item_texts

UNK_ATTR = "<UNK_ATTR>"


def _catalog_text(items_model):
    texts = strict_amazon_item_texts(items_model)
    if "item_idx" not in items_model or not items_model.item_idx.is_unique:
        raise ValueError("Expected unique item_idx in items_model")
    return dict(zip(map(index, items_model.item_idx), texts, strict=True))


def extract_train_item_attributes(items_model, train_item_ids):
    """Use the same per-item extraction as Stage C's train-only compatibility table."""
    texts = _catalog_text(items_model)
    train = sorted(set(map(index, train_item_ids)))
    if not set(train) <= texts.keys():
        raise ValueError("Train attribute item outside items_model")
    return {i: extract_text_interfaces(texts[i]) for i in train}


def project_train_attribute_vocabulary(items_model, train_attributes):
    """Apply the frozen train vocabulary to public text without learning holdout values.

    Cold items may reuse an already-known interface value; a novel value is
    unknown to all ladder arms. The probe can separately evaluate against
    independently extracted labels that never enter the model.
    """
    texts = _catalog_text(items_model)
    vocabulary = {token for attrs in train_attributes.values() for token in _attribute_tokens(attrs)}
    result = {}
    for item, text in texts.items():
        attrs = train_attributes.get(item)
        if attrs is None:
            found = defaultdict(set)
            for dimension, value in _attribute_tokens(extract_text_interfaces(text)):
                if (dimension, value) in vocabulary:
                    found[dimension].add(value)
            attrs = {key: frozenset(values) for key, values in found.items()}
        result[item] = attrs
    return result


def _attribute_tokens(attributes):
    if not isinstance(attributes, Mapping):
        raise TypeError("Expected text interface dimensions mapped to categorical values")
    tokens = []
    for key, values in attributes.items():
        if not isinstance(key, str) or key.lower().startswith("spec_"):
            raise ValueError("Oracle specification attributes are forbidden")
        if isinstance(values, str):
            values = (values,)
        for value in values:
            if not isinstance(value, str) or not value or value == UNK_ATTR or value.lower().startswith("spec_"):
                raise ValueError("Expected non-oracle categorical interface values")
            tokens.append((key, value))
    return tuple(sorted(set(tokens)))


def primary_attribute(attributes):
    """Use the lexically first (dimension, value) whenever multiple interfaces occur."""
    tokens = _attribute_tokens(attributes)
    return tokens[0] if tokens else None


SALIENCE_DOSES = (0, 1, 2, 4)


def _salience_inputs(items_model, train_attributes):
    texts = _catalog_text(items_model)
    if not train_attributes.keys() <= texts.keys():
        raise ValueError("Train attribute lookup contains items outside items_model")
    blocks = {}
    for item, attributes in train_attributes.items():
        tokens = _attribute_tokens(attributes)
        if not set(tokens) <= set(_attribute_tokens(extract_text_interfaces(texts[item]))):
            raise ValueError("Train attribute tokens must come from the approved model text")
        blocks[item] = tuple(f"<attr:{key}={value.replace(' ', '_')}>" for key, value in tokens)
    return [(text, blocks.get(item, ())) for item, text in texts.items()]


def _dose_text(body, block, r):
    return " ".join((*block * r, body)) if body else " ".join(block * r)


def apply_attribute_salience_dose(items_model, train_attributes, r):
    """Prepend a validated model-text attribute block; zero is an unmodified baseline."""
    if isinstance(r, bool) or index(r) not in SALIENCE_DOSES:
        raise ValueError("R4 dose must be one of 0, 1, 2, 4")
    return [_dose_text(body, block, r) for body, block in _salience_inputs(items_model, train_attributes)]


def matched_attribute_salience_doses(items_model, train_attributes, *, max_tokens=512, model_path=None, tokenizer=None):
    """Reserve the maximum dose prefix, then use the exact same body at every dose.

    The real encoder uses its local tokenizer, including special tokens and
    tokenization at the prefix/body boundary. Synthetic uses the word budget.
    Only the R4(r) branch should call this; R0 keeps the original catalog text.
    """
    if max_tokens < 1 or (tokenizer is not None and model_path is not None):
        raise ValueError("Expected a positive budget and at most one tokenizer source")
    if model_path is not None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)

    def fits(texts):
        lengths = (tokenizer(texts, add_special_tokens=True, truncation=False, return_length=True,
                             verbose=False)["length"] if tokenizer is not None else [len(t.split()) for t in texts])
        return max(lengths) <= max_tokens

    result = {r: [] for r in SALIENCE_DOSES}
    for text, block in _salience_inputs(items_model, train_attributes):
        def variants(body):
            return [_dose_text(body, block, r) for r in SALIENCE_DOSES]

        rendered = variants(text)
        if not fits([*rendered, *variants("")]):
            ends = [0, *(word.end() for word in re.finditer(r"\S+", text))]
            # Keep the lexical prefix of the approved tags. Reserve at least
            # one word of the shared body when it can fit on its own.
            reserve = text[:ends[1]] if len(ends) > 1 else ""
            if not fits([reserve]):
                reserve = ""
            while block and not (fits(variants("")) and fits(variants(reserve))):
                block = block[:-1]
            if not fits(variants("")):
                raise ValueError("Encoder special tokens alone exceed the salience budget")
            lo, hi = int(bool(reserve)), len(ends)
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if fits(variants(text[:ends[mid]])):
                    lo = mid
                else:
                    hi = mid
            rendered = variants(text[:ends[lo]])
        for r, value in zip(SALIENCE_DOSES, rendered, strict=True):
            result[r].append(value)
    return result


class AttributePrependedSIDTokenizer:
    """A frozen train attribute vocabulary followed by exactly three residual codes."""

    unknown_token = UNK_ATTR
    unknown_code = 0

    def fit(self, train_attributes):
        vocabulary = {label for attrs in train_attributes.values()
                      if (label := primary_attribute(attrs)) is not None}
        self.attribute_codes_ = {label: i for i, label in enumerate(sorted(vocabulary), 1)}
        return self

    def transform(self, residual_codes, item_attributes):
        if not hasattr(self, "attribute_codes_"):
            raise RuntimeError("Fit the train attribute vocabulary before transformation")
        labels = {item: primary_attribute(attrs) for item, attrs in item_attributes.items()}
        result = {}
        for item, row in sorted(residual_codes.items()):
            codes = tuple(map(index, row))
            if len(codes) != 3 or min(codes) < 0:
                raise ValueError("Expected exactly three nonnegative residual codes")
            result[index(item)] = (self.attribute_codes_.get(labels.get(item), self.unknown_code), *codes)
        return result

    @staticmethod
    def collision_buckets(item_sids):
        buckets = defaultdict(list)
        for item, sid in sorted(item_sids.items()):
            buckets[tuple(sid)].append(item)
        return {sid: tuple(buckets[sid]) for sid in sorted(buckets)}


def attribute_variance_and_probe_diagnostics(embeddings, labels, train_indices, val_indices):
    """Held-out trace between-group/total variance and train-fit one-hot ridge probe.

    Unlabelled rows are excluded; held-out labels not observed in probe training
    count toward the variance diagnostic but not the classifier's closed-set scores.
    """
    x = np.asarray(embeddings, dtype=np.float64)
    labels = list(labels)
    train, val = list(map(index, train_indices)), list(map(index, val_indices))
    indices = train + val
    if (x.ndim != 2 or not all(x.shape) or not np.isfinite(x).all() or len(labels) != len(x)
            or not train or not val or len(set(indices)) != len(indices)
            or min(indices) < 0 or max(indices) >= len(x)):
        raise ValueError("Require aligned data with nonempty, strictly disjoint probe train and validation rows")
    train = [i for i in train if labels[i] is not None]
    val = [i for i in val if labels[i] is not None]
    groups = defaultdict(list)
    for i in val:
        groups[labels[i]].append(i)
    share = None
    if val:
        mean = x[val].mean(axis=0)
        total = float(np.square(x[val] - mean).sum())
        between = sum(len(rows) * np.square(x[rows].mean(axis=0) - mean).sum() for rows in groups.values())
        share = float(np.clip(between / total, 0, 1)) if total else None
    classes = {label: j for j, label in enumerate(dict.fromkeys(labels[i] for i in train))}
    known_val = [i for i in val if labels[i] in classes]
    r2 = accuracy = None
    if len(classes) >= 2 and known_val:
        eye = np.eye(len(classes))
        y_train = eye[[classes[labels[i]] for i in train]]
        y_val = eye[[classes[labels[i]] for i in known_val]]
        estimates = Ridge(alpha=1.0).fit(x[train], y_train).predict(x[known_val])
        total = float(np.square(y_val - y_val.mean(axis=0)).sum())
        r2 = float(1 - np.square(y_val - estimates).sum() / total) if total else None
        accuracy = float(np.mean(estimates.argmax(axis=1) == y_val.argmax(axis=1)))
    return {"between_group_variance_share": share, "probe_r2": r2, "probe_accuracy": accuracy,
            "n_train_labelled": len(train), "n_val_labelled": len(val), "n_val_unseen": len(val) - len(known_val)}
