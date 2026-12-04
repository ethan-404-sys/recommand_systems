"""L5 LLM-SID-Gen: two-stage LoRA and an order-local dynamic SID grammar."""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import torch
from slate_basket.data.masking import mask_single_order

from .llm_cat_item import (
    _PrefixNode, _SFTConfig, _adapter, _basket_examples, _catalog, _load_config, _make_dataset,
    _mask_logits, _save_adapter, _train_stage,
)
from .llm_rerank import (
    _batch_rows, _bct_rank, _encode, _ensure_model, _fill, _generate, _history_items_with_counts,
    _prompt_ids, _prompt_template, _set_model, _title,
)

_SID = re.compile(r"<s0_\d+><s1_\d+><s2_\d+><s3_\d+>")
_SID_COMPONENT = re.compile(r"<s[0-3]_\d+>")
_SID_MAPPING_FILE = "item_sid_mapping.json"
_LOG = logging.getLogger(__name__)


@dataclass
class LLMSIDGenConfig(_SFTConfig):
    max_new_tokens: int = 128
    alignment_examples: int = 0
    sft_examples: int = 0
    alignment_epochs: int = 2
    max_target_sids: int = 10
    use_alignment_stage: bool = True
    use_item_text: bool = True
    variable_mask_train: bool = False
    variable_mask_range: str = "1..B-1"


def _variable_sft_masks(examples, seed, mask_range="1..B-1"):
    """Re-mask only train examples; leave sampling and chronological histories untouched."""
    rng = Random(seed)
    if mask_range not in ("1..3", "1..B-1"):
        raise ValueError(f"Unknown SID variable mask range: {mask_range}")
    for history, observed, target in examples:
        basket = observed + target
        upper = min(3, len(basket) - 1) if mask_range == "1..3" else len(basket) - 1
        new_observed, new_target = mask_single_order(
            basket, "fixed_observed", rng.randrange(2**32),
            observed_count=rng.randint(1, upper),
        )
        yield history, new_observed, new_target


def _fit_best_tuning(model, tokenizer, cfg, train, val):
    """Use Proposal A's basket-stage tuning rule without writing intermediate adapters."""
    from transformers import Trainer, TrainerCallback, TrainingArguments

    class BestTuningAdapter(TrainerCallback):
        loss, epoch, weights = math.inf, None, None
        evaluations = 0

        def on_evaluate(self, args, state, control, metrics, model, **kwargs):
            loss = float(metrics["eval_loss"])
            if not math.isfinite(loss):
                raise ValueError("Nonfinite SID tuning loss")
            self.evaluations += 1
            if loss < self.loss:
                self.loss, self.epoch = loss, float(state.epoch)
                self.weights = {name: param.detach().to("cpu", copy=True)
                                for name, param in model.named_parameters() if param.requires_grad}
            else:
                control.should_training_stop = True
            return control

    def collate(rows):
        def pad(key, value):
            return torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(row[key]) for row in rows], batch_first=True, padding_value=value,
            )

        ids = pad("input_ids", tokenizer.pad_token_id)
        lengths = torch.tensor([len(row["input_ids"]) for row in rows])
        return {"input_ids": ids, "attention_mask": (torch.arange(ids.shape[1]) < lengths[:, None]).long(),
                "labels": pad("labels", -100)}

    best = BestTuningAdapter()
    old_cache = model.config.use_cache
    model.config.use_cache = False
    try:
        with TemporaryDirectory(prefix="slate-basket-sid-tuning-") as workdir:
            trainer = Trainer(
                model=model, train_dataset=train, eval_dataset=val, data_collator=collate, callbacks=[best],
                args=TrainingArguments(
                    output_dir=workdir, num_train_epochs=cfg.epochs, eval_strategy="epoch",
                    save_strategy="no", logging_strategy="epoch", prediction_loss_only=True, report_to=[],
                    per_device_train_batch_size=cfg.train_batch_size, per_device_eval_batch_size=cfg.train_batch_size,
                    gradient_accumulation_steps=cfg.gradient_accumulation_steps, learning_rate=cfg.learning_rate,
                    lr_scheduler_type="cosine", gradient_checkpointing=cfg.gradient_checkpointing,
                    gradient_checkpointing_kwargs={"use_reentrant": False}, bf16=cfg.bf16,
                    seed=cfg.seed, use_cpu=next(model.parameters()).device.type == "cpu", label_names=["labels"],
                ),
            )
            trainer.train()
            if not best.weights:
                raise ValueError("No SID adapter selected on tuning validation")
            with torch.no_grad():
                for name, weight in best.weights.items():
                    model.get_parameter(name).copy_(weight)
    finally:
        model.config.use_cache = old_cache
        model.eval()
    return {"best_tuning_loss": best.loss, "best_epoch": best.epoch, "epochs_run": best.evaluations,
            "n_tuning_examples": len(val), "n_train_examples": len(train)}


def _canonical_sid(sid):
    if len(sid) != 4 or any(isinstance(x, bool) or not isinstance(x, Integral) or x < 0 for x in sid):
        raise ValueError("A semantic ID must be four non-negative integer codes.")
    return "".join(f"<s{position}_{int(code)}>" for position, code in enumerate(sid))


class TokenTrieLogitsProcessor:
    """Mask all tokens except those on a path to an unused pool SID.

    SID symbols are atomic and separate SIDs are joined by one space. The prefix
    includes all left-padded prompts, so parse only tokens emitted after prompt_width.
    This processor does not use the project's offline semantic-ID or trie modules.
    """

    def __init__(self, tokenizer, pool_sid_strings, *, k=1, prompt_width=None, token_cache=None):
        if k < 1:
            raise ValueError("k must be positive.")
        self.k, self.prompt_width = k, prompt_width
        self.eos = tokenizer.eos_token_id
        self.pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else self.eos
        (self.space,) = _encode(tokenizer, " ")
        self.roots = []
        if pool_sid_strings and isinstance(pool_sid_strings[0], str):
            pool_sid_strings = [pool_sid_strings]
        cache = {} if token_cache is None else token_cache
        for pool in pool_sid_strings:
            root = _PrefixNode()
            for sid in pool:
                if sid not in cache:
                    tokens = _encode(tokenizer, sid)
                    if (not _SID.fullmatch(sid) or len(tokens) != 4
                            or set(tokens).intersection({self.eos, self.pad, self.space})):
                        raise ValueError(f"SID {sid!r} must encode to four atomic tokens.")
                    cache[sid] = tokens
                root.add(cache[sid], sid)
            if len(root.items) < k:
                raise ValueError(f"Only {len(root.items)} distinct pool SIDs for k={k}.")
            self.roots.append(root)

    def _state(self, row, tokens):
        root = node = self.roots[row]
        completed, used = [], set()
        ended = False
        for token in tokens:
            if ended and token == self.pad:
                continue
            if ended:
                raise RuntimeError("Unexpected token after EOS in SID decoding.")
            if node.terminal is not None:
                if len(completed) == self.k and token == self.eos:
                    ended = True
                elif len(completed) < self.k and token == self.space:
                    node = root
                else:
                    raise RuntimeError("Expected the SID separator, or EOS after exactly k SIDs.")
                continue
            node = node.children.get(token)
            if node is None or node.items.issubset(used):
                raise RuntimeError("SID output does not match an unused candidate-pool prefix.")
            if node.terminal is not None:
                completed.append(node.terminal)
                used.add(node.terminal)
        return node, completed, used, ended

    def _next(self, row, tokens):
        node, completed, used, ended = self._state(row, tokens)
        if ended:
            return [self.pad]
        if node.terminal is not None:
            return [self.eos if len(completed) == self.k else self.space]
        return [token for token, branch in node.children.items() if not branch.items.issubset(used)]

    def __call__(self, input_ids, scores):
        if self.prompt_width is None:
            self.prompt_width = input_ids.shape[1]
        suffixes = input_ids[:, self.prompt_width:].tolist()
        return _mask_logits(scores, [self._next(row, s) for row, s in enumerate(suffixes)])

    def decode(self, row, tokens):
        return self._state(row, tokens)[1]


class LLMSIDGenRecommender:
    def __init__(self, items, item_to_sid, config=None, *, category_names=None, model=None,
                 tokenizer=None):
        self.config = config or LLMSIDGenConfig()
        # Text is needed in stage 1 even for the no-item-text basket ablation.
        self.titles, self.categories = _catalog(
            items, category_names, require_categories=self.config.use_alignment_stage,
        )
        self.sids = {int(item): _canonical_sid(sid) for item, sid in item_to_sid.items()}
        if not self.sids or set(self.sids) - self.titles.keys():
            raise ValueError("Every configured SID item must exist in the catalog.")
        if len(self.sids) != len(set(self.sids.values())):
            raise ValueError("Semantic IDs must be unique across items.")
        self.sid_vocabulary = sorted({p for sid in self.sids.values() for p in _SID_COMPONENT.findall(sid)})
        self.template = _prompt_template("llm_sid_gen")
        self._sid_tokens = {}
        self._added_ids = None
        _set_model(self, model, tokenizer)

    def _prepare_vocabulary(self):
        """Register the SID symbols identically on the local base at fit and load."""
        _ensure_model(self)
        if self._added_ids is not None:
            return self._added_ids
        tokenizer, model = self.tokenizer, self.model
        base_pieces = [_encode(tokenizer, symbol) for symbol in self.sid_vocabulary]
        if tokenizer.add_tokens(self.sid_vocabulary, special_tokens=True) != len(self.sid_vocabulary):
            raise ValueError("Expected an untouched base tokenizer without pre-existing SID tokens.")
        indices = tokenizer.convert_tokens_to_ids(self.sid_vocabulary)
        size = model.get_input_embeddings().weight.size(0)
        if max(indices) >= size:
            model.resize_token_embeddings(max(indices) + 1, mean_resizing=False)
        # Deterministic initialization matters for the untied frozen base LM head,
        # which is not in the checkpoint. LoRA learns new output rows on top of it.
        input_weight = model.get_input_embeddings().weight
        output_weight = model.get_output_embeddings().weight
        weights = [input_weight] if input_weight.data_ptr() == output_weight.data_ptr() else [input_weight, output_weight]
        with torch.no_grad():
            for weight in weights:
                for start in range(0, len(indices), 128):
                    dst = indices[start:start + 128]
                    source = base_pieces[start:start + 128]
                    width = max(map(len, source))
                    padded = torch.tensor([p + [p[0]] * (width - len(p)) for p in source], device=weight.device)
                    mask = torch.tensor([[1] * len(p) + [0] * (width - len(p)) for p in source], device=weight.device)
                    rows = (weight[padded].float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
                    weight[dst] = rows.to(weight.dtype)
        self._added_ids = indices
        return indices

    def format_prompt(self, history, observed, k):
        def describe(entries):
            values = []
            for item, count in entries:
                text = self.sids[item]
                details = []
                if self.config.use_item_text and self.titles[item]:
                    details.append(_title(self.titles[item], self.config.max_title_chars))
                if count is not None:
                    details.append(f"x{count}")
                values.append(text + (" (" + ", ".join(details) + ")" if details else ""))
            return " ".join(values) or "(none)"

        return self.template.format(
            history_semantic_ids_and_titles=describe(_history_items_with_counts(
                history, self.config.max_history_items, self.config.include_history_counts,
            )),
            observed_semantic_ids_and_titles=describe((item, None) for item in observed), k=k,
        )

    def format_target(self, target):
        items = list(dict.fromkeys(target))[:self.config.max_target_sids]
        return " ".join(self.sids[item] for item in items)

    def build_alignment_examples(self):
        """Both directions, drawn exclusively from catalog metadata and the frozen SIDs."""
        limit = self.config.alignment_examples
        if limit < 0:
            raise ValueError("alignment_examples must be nonnegative.")
        catalog = sorted(i for i in self.sids if self.titles[i] and i in self.categories)
        if not catalog:
            raise ValueError("No catalog metadata available for SID alignment.")
        rng = Random(self.config.seed)
        sampled = rng.sample(catalog, min(len(catalog), (limit + 1) // 2)) if limit else catalog
        examples = []
        for item in sampled:
            label = f"{self.titles[item]} ({self.categories[item]})"
            sid = self.sids[item]
            examples.extend([(f"Item: {label}\nSID:", sid), (f"SID: {sid}\nItem:", label)])
        if limit:
            return examples[:limit]
        rng.shuffle(examples)
        return examples

    def build_sft_examples(self, orders, masks, users):
        train, val = _basket_examples(orders, masks, users, self.config, self.config.sft_examples)
        if self.config.variable_mask_train:
            train = _variable_sft_masks(train, self.config.seed, self.config.variable_mask_range)

        def format_examples(examples):
            return [(self.format_prompt(h, o, self.config.max_target_sids), self.format_target(t))
                    for h, o, t in examples]

        return format_examples(train), format_examples(val)

    def _encode_basket_target(self, text):
        (space,) = _encode(self.tokenizer, " ")
        tokens = []
        for sid in text.split():
            if tokens:
                tokens.append(space)
            if sid not in self._sid_tokens:
                component_ids = _encode(self.tokenizer, sid)
                if len(component_ids) != 4:
                    raise ValueError(f"SID {sid!r} must encode to four atomic tokens.")
                self._sid_tokens[sid] = component_ids
            tokens.extend(self._sid_tokens[sid])
        return tokens

    def fit(self, orders, masks, users, *, select_best_tuning=False):
        train, val = self.build_sft_examples(orders, masks, users)
        if select_best_tuning:
            from transformers import set_seed

            # Trainer seeds after PEFT initialization; seed before it as well for matched arms.
            set_seed(self.config.seed)
        token_indices = self._prepare_vocabulary()
        self.model = _adapter(self.model, self.config, token_indices=token_indices,
                              adapt_head=not self.model.config.tie_word_embeddings)
        cfg = self.config
        log = {}
        if cfg.use_alignment_stage:
            alignment = _make_dataset(self.tokenizer, self.build_alignment_examples(), cfg.max_seq_length)
            log["alignment"] = _train_stage(
                self.model, self.tokenizer, cfg, alignment, epochs=cfg.alignment_epochs,
            )
            if select_best_tuning:
                log["n_alignment_examples"] = len(alignment)
            del alignment
        train = _make_dataset(self.tokenizer, train, cfg.max_seq_length, self._encode_basket_target)
        val = _make_dataset(self.tokenizer, val, cfg.max_seq_length, self._encode_basket_target)
        log["basket"] = (_fit_best_tuning if select_best_tuning else _train_stage)(
            self.model, self.tokenizer, cfg, train, val,
        )
        return log

    def generate_slates_batch(self, histories, observed, pools, bct_scores, k=10):
        """Return (slates, audit rows); BCT is permitted only at the token cap."""
        slates, audits = [], []
        for rows in _batch_rows(histories, observed, pools, bct_scores, k, self.config.batch_size):
            _ensure_model(self)
            rankings = [_bct_rank(p, o, s, k) for _, o, p, s in rows]
            sid_to_items = [{self.sids[item]: item for item in ranking} for ranking in rankings]
            processor = TokenTrieLogitsProcessor(
                self.tokenizer, sid_to_items, k=k, token_cache=self._sid_tokens,
            )
            prompts = [
                _prompt_ids(self.tokenizer, self.format_prompt(h, o, k))
                [-max(1, self.config.max_seq_length - self.config.max_new_tokens):]
                for h, o, _, _ in rows
            ]
            outputs = _generate(self.model, self.tokenizer, prompts, self.config.max_new_tokens, processor)
            for row, (tokens, sid_to_item, ranking) in enumerate(zip(outputs, sid_to_items, rankings, strict=True)):
                selected = [sid_to_item[sid] for sid in processor.decode(row, tokens)]
                fallback = k - len(selected)
                if fallback and len(tokens) != self.config.max_new_tokens:
                    raise RuntimeError("SID generation ended before k items without exhausting the token cap.")
                slates.append(_fill(selected, ranking, k) if fallback else selected)
                audits.append(dict(constrained_generated_count=len(selected), fallback_slots=fallback))
        return slates, audits

    def save(self, path):
        if self._added_ids is None:
            raise ValueError("Fit or load the adapter to initialize its SID vocabulary.")
        _save_adapter(self, path, sid_vocabulary=self.sid_vocabulary, sid_token_ids=self._added_ids)
        (Path(path) / _SID_MAPPING_FILE).write_text(
            json.dumps(self.sids, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8",
        )

    @classmethod
    def load(cls, path, items, item_to_sid, *, category_names=None, model_path=None, device=None,
             model=None, tokenizer=None):
        config, metadata = _load_config(path, LLMSIDGenConfig, model_path, device)
        recommender = cls(
            items, item_to_sid, config, category_names=category_names, model=model, tokenizer=tokenizer,
        )
        mapping_path = Path(path) / _SID_MAPPING_FILE
        try:
            saved_mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            _LOG.warning("Legacy SID adapter at %s has no %s; item-to-SID mapping not verified.", path, _SID_MAPPING_FILE)
        else:
            if saved_mapping != {str(item): sid for item, sid in recommender.sids.items()}:
                raise ValueError("The supplied item_idx -> SID mapping does not match the checkpoint.")
        if recommender.sid_vocabulary != metadata["sid_vocabulary"]:
            raise ValueError("The supplied semantic IDs do not match the checkpoint vocabulary.")
        if recommender._prepare_vocabulary() != metadata["sid_token_ids"]:
            raise ValueError("Checkpoint SID token IDs do not match the local base tokenizer.")
        from peft import PeftModel

        recommender.model = PeftModel.from_pretrained(recommender.model, path)
        return recommender
