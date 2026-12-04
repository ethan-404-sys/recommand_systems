"""L5 LLM-Cat->Item: LoRA supervision on aisles, then BCT within each aisle."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import pandas as pd
import torch

from slate_basket.data.masking import mask_single_order

from .llm_rerank import (
    DEFAULT_MODEL, _batch_rows, _bct_rank, _encode, _ensure_model, _fill, _generate,
    _history_items_with_counts, _prompt_ids, _prompt_template, _set_model, _title,
)

LORA_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass
class _SFTConfig:
    model_path: str = str(DEFAULT_MODEL)
    device: str | None = None
    bf16: bool = True
    batch_size: int = 8
    max_new_tokens: int = 96
    max_history_items: int = 25
    max_title_chars: int = 36
    max_seq_length: int = 768
    epochs: int = 1
    train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    gradient_checkpointing: bool = True
    learning_rate: float = 2e-4
    max_val_examples: int = 1000
    seed: int = 13
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    include_history_counts: bool = False


@dataclass
class LLMCatItemConfig(_SFTConfig):
    max_new_tokens: int = 160
    max_train_examples: int = 0
    max_target_categories: int = 10
    category_order: str = "popularity"  # or "random"
    enforce_min_k: bool = True


def _catalog(items, category_names=None, *, require_categories=True):
    """Use catalog names or an explicit category_id -> name taxonomy."""
    if isinstance(items, (str, Path)):
        items = pd.read_parquet(items)
    if not items["item_idx"].is_unique:
        raise ValueError("Catalog item_idx values must be unique.")
    name_cols = [c for c in ("category_name", "aisle_name", "aisle") if c in items.columns]
    titles, categories = {}, {}
    for row in items.itertuples(index=False):
        item = int(row.item_idx)
        titles[item] = "" if pd.isna(row.product_name) else _title(row.product_name)
        name = category_names.get(row.category_id) if category_names is not None else next(
            (getattr(row, c) for c in name_cols if pd.notna(getattr(row, c))), None
        )
        if pd.notna(name) and _title(name):
            categories[item] = _title(name)
        elif require_categories:
            raise ValueError(f"Missing category name for item {item}; pass category_names.")
    return titles, categories


def _basket_examples(orders, masks, users, config, max_train_examples):
    """Return sampled (history, O, T) inputs; val exclusively uses tuning users."""
    if max_train_examples < 0 or config.max_val_examples < 1:
        raise ValueError("Training example limit must be nonnegative and validation limit positive.")
    if not users["user_id"].is_unique:
        raise ValueError("User roles must be unique per user.")
    tuning_users = users.loc[users["val_role"] == "tuning", "user_id"]
    val = masks.loc[
        (masks["split"] == "val") & (masks["mask_id"] == "half_basket_main")
        & masks["user_id"].isin(tuning_users)
    ]
    if val.empty:
        raise ValueError("No tuning validation baskets; refusing to use another role.")
    if len(val) > config.max_val_examples:
        val = val.sample(config.max_val_examples, random_state=config.seed)
    val_users = set(val["user_id"])
    validation_history = {}
    train = orders.loc[orders["split"] == "train", ["user_id", "order_seq", "items"]]
    train = train.sort_values(["user_id", "order_seq"], kind="stable")
    rng = Random(config.seed)
    sampled = None
    if max_train_examples:
        eligible = [i for i, bag in enumerate(train["items"]) if len(bag) >= 2]
        sampled = set(rng.sample(eligible, min(max_train_examples, len(eligible))))

    def prompt_history(counts):
        entries = _history_items_with_counts(counts, config.max_history_items, config.include_history_counts)
        return dict(entries) if config.include_history_counts else [item for item, _ in entries]

    training = []
    user, history = None, Counter()
    for i, row in enumerate(train.itertuples(index=False)):
        if row.user_id != user:
            user, history = row.user_id, Counter()
            if user in val_users:
                validation_history[user] = history
        if (len(row.items) >= 2 if sampled is None else i in sampled):
            basket = list(dict.fromkeys(map(int, row.items)))
            if len(basket) < 2:
                raise ValueError("Training baskets must contain distinct catalog items.")
            observed, target = mask_single_order(basket, "fixed_ratio", rng.randrange(2**32))
            training.append((prompt_history(history), observed, target))
        history.update(map(int, row.items))
    validation = []
    for row in val.itertuples(index=False):
        observed, target = list(map(int, row.observed_items)), list(map(int, row.target_items))
        if not target or set(observed).intersection(target):
            raise ValueError("Invalid tuning O/T mask.")
        h = prompt_history(validation_history.get(row.user_id, {}))
        validation.append((h, observed, target))
    if not training:
        raise ValueError("No eligible training baskets.")
    return training, validation


class _TokenizedSFTDataset(torch.utils.data.Dataset):
    """Tokenize on demand to bound token storage for full-catalog/full-basket SFT."""

    def __init__(self, tokenizer, examples, max_length, target_encoder):
        self.tokenizer, self.examples = tokenizer, examples
        self.max_length, self.target_encoder = max_length, target_encoder

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        prompt, target = self.examples[index]
        prefix = _prompt_ids(self.tokenizer, prompt)
        encode_target = self.target_encoder or (lambda text: _encode(self.tokenizer, text))
        completion = encode_target(target) + [self.tokenizer.eos_token_id]
        room = self.max_length - len(completion)
        if room < 1 or not prefix:
            raise ValueError("SFT example has no room for both prompt and complete target.")
        prefix = prefix[-room:]
        return dict(input_ids=prefix + completion, labels=[-100] * len(prefix) + completion)


def _make_dataset(tokenizer, examples, max_length, target_encoder=None):
    """Teacher forcing: supervise only the assistant output and its EOS."""
    return _TokenizedSFTDataset(tokenizer, examples, max_length, target_encoder)


def _adapter(model, config, *, token_indices=None, adapt_head=False):
    from peft import LoraConfig, PeftModel, get_peft_model

    if isinstance(model, PeftModel):
        return model
    extras = {}
    if token_indices is not None:
        if "trainable_token_indices" not in LoraConfig.__dataclass_fields__:
            raise RuntimeError("LLM-SID-Gen requires PEFT with LoRA trainable_token_indices support.")
        extras["trainable_token_indices"] = token_indices
    modules = [*LORA_MODULES, *(["lm_head"] if adapt_head else [])]
    return get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=config.r, lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout, target_modules=modules, **extras,
    ))


def _train_stage(model, tokenizer, config, train, val=None, *, epochs=None):
    from transformers import Trainer, TrainingArguments

    def collate(examples):
        pad = tokenizer.pad_token_id
        width = max(len(x["input_ids"]) for x in examples)
        ids, attention, labels = [], [], []
        for x in examples:
            n = len(x["input_ids"])
            ids.append(x["input_ids"] + [pad] * (width - n))
            attention.append([1] * n + [0] * (width - n))
            labels.append(x["labels"] + [-100] * (width - n))
        return {k: torch.tensor(v) for k, v in (
            ("input_ids", ids), ("attention_mask", attention), ("labels", labels),
        )}

    # No intermediate Trainer checkpoints: only the final PEFT adapter is persisted.
    with TemporaryDirectory(prefix="slate-basket-sft-") as workdir:
        args = TrainingArguments(
            output_dir=workdir, num_train_epochs=config.epochs if epochs is None else epochs,
            per_device_train_batch_size=config.train_batch_size,
            per_device_eval_batch_size=config.train_batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            learning_rate=config.learning_rate, lr_scheduler_type="cosine", bf16=config.bf16,
            gradient_checkpointing=config.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            eval_strategy="epoch" if val is not None else "no", prediction_loss_only=True,
            save_strategy="no", logging_strategy="epoch", report_to=[], seed=config.seed,
            use_cpu=next(model.parameters()).device.type == "cpu", label_names=["labels"],
        )
        old_cache = model.config.use_cache
        model.config.use_cache = False
        try:
            trainer = Trainer(
                model=model, args=args, train_dataset=train, eval_dataset=val, data_collator=collate,
            )
            trainer.train()
            return list(trainer.state.log_history)
        finally:
            model.config.use_cache = old_cache
            model.eval()


def _save_adapter(recommender, path, **metadata):
    from peft import PeftModel

    if not isinstance(recommender.model, PeftModel):
        raise ValueError("Fit or load a LoRA adapter before saving.")
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    recommender.model.save_pretrained(path, save_embedding_layers=False)
    config = asdict(recommender.config)
    config["model_path"] = str(config["model_path"])
    (path / "slate_config.json").write_text(json.dumps(
        {"config": config, **metadata}, indent=2,
    ), encoding="utf-8")


def _load_config(path, cls, model_path, device):
    payload = json.loads((Path(path) / "slate_config.json").read_text(encoding="utf-8"))
    config = cls(**payload.pop("config"))
    if model_path is not None:
        config.model_path = str(model_path)
    if device is not None:
        config.device = device
    return config, payload


class _PrefixNode:
    def __init__(self):
        self.children = {}
        self.items = set()
        self.terminal = None

    def add(self, tokens, item):
        node = self
        node.items.add(item)
        for token in tokens:
            if token not in node.children:
                node.children[token] = _PrefixNode()
            node = node.children[token]
            node.items.add(item)
        if node.terminal is not None and node.terminal != item:
            raise ValueError("Two candidates have the same token sequence.")
        node.terminal = item


def _mask_logits(scores, allowed):
    rows, ids = [], []
    for row, choices in enumerate(allowed):
        if not choices:
            raise RuntimeError("Constrained decoding reached a prefix with no legal next token.")
        rows.extend([row] * len(choices))
        ids.extend(choices)
    rows, ids = torch.tensor(rows, device=scores.device), torch.tensor(ids, device=scores.device)
    masked = torch.full_like(scores, -torch.inf)
    masked[rows, ids] = scores[rows, ids]
    return masked


def _csv_name(name):
    return '"' + name.replace('"', '""') + '"' if "," in name or '"' in name else name


class CategoryTrieLogitsProcessor:
    """One pair of category tries per row, for first and post-comma spellings."""

    def __init__(self, tokenizer, pool_categories, *, k, prompt_width=None, token_cache=None, enforce_min_k: bool = True):
        if k < 1:
            raise ValueError("k must be positive.")
        self.k, self.prompt_width = k, prompt_width
        self.enforce_min_k = enforce_min_k
        self.eos = tokenizer.eos_token_id
        self.pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else self.eos
        (self.comma,) = _encode(tokenizer, ",")
        self.roots = []
        cache = {} if token_cache is None else token_cache
        for categories in pool_categories:
            first, subsequent = _PrefixNode(), _PrefixNode()
            for category in sorted(set(categories)):
                for after_comma, root in ((False, first), (True, subsequent)):
                    key = (category, after_comma)
                    if key not in cache:
                        cache[key] = _encode(tokenizer, (" " if after_comma else "") + _csv_name(category))
                    tokens = cache[key]
                    if not tokens or set(tokens).intersection({self.eos, self.pad}):
                        raise ValueError(f"Invalid category tokens for {category!r}.")
                    root.add(tokens, category)
            self.roots.append((first, subsequent))

    def _delimiters(self, node, seen, target_k):
        if not target_k:
            return [self.eos]
        if node.terminal is None or node.terminal in seen:
            return []
        count = len(seen) + 1
        tokens = [self.eos] if not self.enforce_min_k or count >= target_k else []
        if count < target_k:
            tokens.append(self.comma)
        return tokens

    def _state(self, row, tokens):
        first, subsequent = self.roots[row]
        target_k = min(self.k, len(first.items))
        node, names, seen, ended = first, [], set(), False
        for token in tokens:
            if ended and token == self.pad:
                continue
            if ended:
                raise RuntimeError("Unexpected token after a completed category list.")
            delimiters = self._delimiters(node, seen, target_k) if token in (self.eos, self.comma) else ()
            if token == self.eos and token in delimiters:
                if node.terminal is not None:
                    names.append(node.terminal)
                ended = True
            elif token == self.comma and token in delimiters:
                names.append(node.terminal)
                seen.add(node.terminal)
                node = subsequent
            else:
                node = node.children.get(token)
                if node is None or node.items.issubset(seen):
                    raise RuntimeError("Generated a category outside the available trie.")
        return node, names, seen, ended

    def _next(self, row, tokens):
        node, _, seen, ended = self._state(row, tokens)
        if ended:
            return [self.pad]
        target_k = min(self.k, len(self.roots[row][0].items))
        valid = [t for t, branch in node.children.items() if not branch.items.issubset(seen)]
        return valid + self._delimiters(node, seen, target_k)

    def __call__(self, input_ids, scores):
        if self.prompt_width is None:
            self.prompt_width = input_ids.shape[1]
        suffixes = input_ids[:, self.prompt_width:].tolist()
        return _mask_logits(scores, [self._next(row, s) for row, s in enumerate(suffixes)])

    def decode(self, row, tokens):
        node, names, seen, ended = self._state(row, tokens)
        if not ended and node.terminal is not None and node.terminal not in seen:
            names.append(node.terminal)
        return names


class LLMCatItemRecommender:
    def __init__(self, items, config=None, *, category_names=None, model=None, tokenizer=None):
        self.config = config or LLMCatItemConfig()
        self.titles, self.categories = _catalog(items, category_names)
        self.template = _prompt_template("llm_cat_item")
        self._category_tokens = {}
        _set_model(self, model, tokenizer)

    def format_prompt(self, history, observed, k):
        def describe(entries):
            values = []
            for item, count in entries:
                text = f"{self.categories[item]}: {_title(self.titles[item], self.config.max_title_chars)}"
                values.append(text if count is None else f"{text} (x{count})")
            return "; ".join(values) or "(none)"

        return self.template.format(
            history_aisles_and_items=describe(_history_items_with_counts(
                history, self.config.max_history_items, self.config.include_history_counts,
            )),
            observed_aisles_and_items=describe((item, None) for item in observed), k=k,
        )

    def format_target(self, target, popularity, rng=None):
        categories = sorted({self.categories[i] for i in target})
        if self.config.category_order == "popularity":
            categories.sort(key=lambda cat: (-popularity.get(cat, 0), cat))
        elif self.config.category_order == "random":
            (rng or Random(self.config.seed)).shuffle(categories)
        else:
            raise ValueError("category_order must be 'popularity' or 'random'.")
        return ", ".join(map(_csv_name, categories[:self.config.max_target_categories]))

    def build_sft_examples(self, orders, masks, users):
        train, val = _basket_examples(orders, masks, users, self.config, self.config.max_train_examples)
        popularity = Counter(
            self.categories[int(i)] for basket in orders.loc[orders["split"] == "train", "items"]
            for i in basket
        )
        rng = Random(self.config.seed)

        def format_examples(examples):
            return [(self.format_prompt(h, o, self.config.max_target_categories),
                     self.format_target(t, popularity, rng)) for h, o, t in examples]

        return format_examples(train), format_examples(val)

    def _encode_target(self, text):
        names = next(csv.reader([text], skipinitialspace=True))
        tokens = []
        for i, name in enumerate(names):
            if i:
                tokens.extend(_encode(self.tokenizer, ","))
            tokens.extend(_encode(self.tokenizer, (" " if i else "") + _csv_name(name)))
        return tokens

    def fit(self, orders, masks, users):
        train, val = self.build_sft_examples(orders, masks, users)
        _ensure_model(self)
        limit = self.config.max_seq_length
        train = _make_dataset(self.tokenizer, train, limit, self._encode_target)
        val = _make_dataset(self.tokenizer, val, limit, self._encode_target)
        self.model = _adapter(self.model, self.config)
        return _train_stage(self.model, self.tokenizer, self.config, train, val)

    def generate_slates_batch(self, histories, observed, pools, bct_scores, k=10):
        slates, _ = self.generate_slates_with_audit(histories, observed, pools, bct_scores, k)
        return slates

    def generate_slates_with_audit(self, histories, observed, pools, bct_scores, k=10):
        slates, audits = [], []
        for rows in _batch_rows(histories, observed, pools, bct_scores, k, self.config.batch_size):
            _ensure_model(self)
            rankings = [_bct_rank(p, o, s, k) for _, o, p, s in rows]
            items_by_category = []
            for ranking in rankings:
                grouped = defaultdict(list)
                for item in ranking:
                    grouped[self.categories[item]].append(item)
                items_by_category.append(grouped)
            processor = CategoryTrieLogitsProcessor(
                self.tokenizer, items_by_category, k=k, token_cache=self._category_tokens,
                enforce_min_k=self.config.enforce_min_k,
            )
            prompts = [
                _prompt_ids(self.tokenizer, self.format_prompt(h, o, min(k, len(cats))))
                [-max(1, self.config.max_seq_length - self.config.max_new_tokens):]
                for (h, o, _, _), cats in zip(rows, items_by_category, strict=True)
            ]
            outputs = _generate(self.model, self.tokenizer, prompts, self.config.max_new_tokens, processor)
            for row, (tokens, grouped, ranking) in enumerate(zip(outputs, items_by_category, rankings, strict=True)):
                selected = [grouped[cat][0] for cat in processor.decode(row, tokens)]
                if (self.config.enforce_min_k and len(selected) < min(k, len(grouped))
                        and len(tokens) != self.config.max_new_tokens):
                    raise RuntimeError("Category generation ended before its target without exhausting the token cap.")
                slates.append(_fill(selected, ranking, k))
                # Illegal or duplicate categories raise in the trie; never silently filter them.
                audits.append(dict(raw_valid_count=len(selected), invalid_or_dup_count=0,
                                   fallback_slots=k - len(selected)))
        return slates, audits

    def save(self, path):
        _save_adapter(self, path)

    @classmethod
    def load(cls, path, items, *, category_names=None, model_path=None, device=None,
             model=None, tokenizer=None):
        from peft import PeftModel

        config, _ = _load_config(path, LLMCatItemConfig, model_path, device)
        recommender = cls(items, config, category_names=category_names, model=model, tokenizer=tokenizer)
        _ensure_model(recommender)
        recommender.model = PeftModel.from_pretrained(recommender.model, path)
        return recommender
