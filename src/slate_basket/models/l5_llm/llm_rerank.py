"""Local zero-shot L5 selector over the frozen, one-based candidate list."""

from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Mapping

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_MODEL = PROJECT_ROOT / "data" / "models" / "Qwen2.5-7B-Instruct"


@dataclass
class LLMRerankConfig:
    model_path: str = str(DEFAULT_MODEL)
    device: str | None = None
    bf16: bool = True
    batch_size: int = 8
    max_new_tokens: int = 96
    max_history_items: int = 25
    max_title_chars: int = 36
    max_prompt_tokens: int = 3600
    assistant_prefill: str = '{"slate": ['
    include_history_counts: bool = False


def _prompt_template(name):
    return (PROJECT_ROOT / "prompts" / f"{name}.txt").read_text(encoding="utf-8").strip()


def _title(text, limit=None):
    text = " ".join(str(text).split())
    if limit is None or len(text) <= limit:
        return text
    prefix = text[:limit]
    words, sep, _ = prefix.rpartition(" ")
    return words if sep and len(words) >= limit / 2 else prefix


def _history_items(history, limit):
    """Histories are item->frequency maps, or already-ranked item sequences."""
    items = (
        sorted(history, key=lambda item: (-history[item], item))
        if isinstance(history, Mapping) else dict.fromkeys(history)
    )
    return list(items)[:limit]


def _history_items_with_counts(history, limit, include_counts):
    items = _history_items(history, limit)
    counts = history if include_counts and isinstance(history, Mapping) else None
    return [(item, int(counts[item]) if counts is not None else None) for item in items]


def _encode(tokenizer, text):
    return list(tokenizer.encode(text, add_special_tokens=False))


def _prompt_ids(tokenizer, prompt):
    if getattr(tokenizer, "chat_template", None):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
    return _encode(tokenizer, prompt)


def _load_local(config):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs = dict(local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(config.model_path, **kwargs)
    device = config.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if config.bf16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(config.model_path, torch_dtype=dtype, **kwargs)
    return model.to(device), tokenizer


def _set_model(recommender, model, tokenizer):
    if (model is None) != (tokenizer is None):
        raise ValueError("Provide both model and tokenizer, or neither.")
    recommender.model, recommender.tokenizer = model, tokenizer


def _ensure_model(recommender):
    if recommender.model is None:
        recommender.model, recommender.tokenizer = _load_local(recommender.config)
    tokenizer = recommender.tokenizer
    if tokenizer.eos_token_id is None:
        raise ValueError("The tokenizer must define an EOS token.")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"


def _batch_rows(histories, observed, pools, bct_scores, k, batch_size):
    if k < 1 or batch_size < 1:
        raise ValueError("k and batch_size must be positive.")
    if not len(histories) == len(observed) == len(pools) == len(bct_scores):
        raise ValueError("Histories, observations, pools and BCT scores must align.")
    for start in range(0, len(pools), batch_size):
        yield [
            (histories[i], list(map(int, observed[i])), list(map(int, pools[i])), bct_scores[i])
            for i in range(start, min(start + batch_size, len(pools)))
        ]


def _bct_rank(pool, observed, scores, k):
    """Score vectors are aligned to pool positions (not catalog item indices)."""
    if not isinstance(scores, Mapping) and len(scores) != len(pool):
        raise ValueError("BCT score vector must align to the frozen pool.")
    observed = set(observed)
    best = {}
    for pos, item in enumerate(pool):
        if item in observed:
            continue
        score = float(scores[item] if isinstance(scores, Mapping) else scores[pos])
        if not math.isfinite(score):
            raise ValueError(f"Non-finite BCT score for candidate {item}.")
        best[item] = max(score, best.get(item, -math.inf))
    if len(best) < k:
        raise ValueError(f"Only {len(best)} distinct unobserved candidates for k={k}.")
    # Stable pool order breaks equal-score ties.
    return sorted(best, key=best.__getitem__, reverse=True)


def _fill(selected, ranking, k):
    used = set(selected)
    return (selected + [item for item in ranking if item not in used])[:k]


def _generate(model, tokenizer, prompts, max_new_tokens, processor=None):
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive.")
    width = max(map(len, prompts))
    pad = tokenizer.pad_token_id
    device = getattr(model, "device", "cpu")
    ids = torch.tensor([[pad] * (width - len(p)) + p for p in prompts], device=device)
    attention = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=device)
    kwargs = {}
    if processor is not None:
        processor.prompt_width = width
        kwargs["logits_processor"] = [processor]
    model.eval()
    with torch.inference_mode():
        output = model.generate(
            input_ids=ids, attention_mask=attention, do_sample=False, num_beams=1,
            max_new_tokens=max_new_tokens, pad_token_id=pad, eos_token_id=tokenizer.eos_token_id,
            forced_eos_token_id=None, return_dict_in_generate=False, **kwargs,
        )
    return output[:, width:].tolist()


def _raw_slate(text):
    """Prefer a slate field over an unrelated list, then accept loose integer lists."""
    decoder = json.JSONDecoder()
    arrays = []
    for match in re.finditer(r"[\[{]", text):
        try:
            value, _ = decoder.raw_decode(text[match.start():])
        except ValueError:
            continue
        if isinstance(value, dict) and "slate" in value:
            if isinstance(value["slate"], list):
                return value["slate"]
            if isinstance(value["slate"], str):
                return _raw_slate(value["slate"])
            return []
        if isinstance(value, list):
            arrays.append(value)
    loose = r"[+-]?\d+(?:(?:\s*,\s*|\s+)\s*[+-]?\d+)*\s*,?"
    field = re.search(r"""['"]?\bslate\b['"]?\s*:\s*\[([^\[\]]*)(\]|\Z)""", text, re.I)
    if field:
        if not field[2]:
            # At the token cap, keep only the leading, clearly delimited integers.
            prefix = []
            for part in field[1].split(","):
                value = part.strip()
                if not re.fullmatch(r"[+-]?\d+", value):
                    break
                prefix.append(value)
            return prefix
        try:
            return ast.literal_eval(f"[{field[1]}]")
        except (ValueError, SyntaxError):
            if re.fullmatch(loose, field[1].strip()):
                return re.findall(r"[+-]?\d+", field[1])
    if arrays:
        return arrays[0]
    for segment in re.findall(r"\[([^\[\]]*)\]", text) + [text]:
        segment = re.sub(r"\A\s*```(?:json|text)?\s*|\s*```\s*\Z", "", segment.strip(), flags=re.I)
        if re.fullmatch(loose, segment.strip()):
            return re.findall(r"[+-]?\d+", segment)
    return []


def _index(value):
    if type(value) is int:
        return value
    if isinstance(value, str) and re.fullmatch(r"[+-]?\d{1,12}", value.strip()):
        return int(value)
    return None


def _valid_indices(values, pool, observed):
    observed = set(observed)
    valid, seen = [], set()
    for value in values:
        idx = _index(value)
        if idx is not None and 1 <= idx <= len(pool):
            item = pool[idx - 1]
            if item not in observed and item not in seen:
                seen.add(item)
                valid.append(idx)
    return valid


def extract_slate_indices(raw_text: str, pool_size: int, k: int) -> list[int]:
    """Extract up to k distinct, valid one-based indices from a free-form response."""
    return _valid_indices(_raw_slate(raw_text), range(pool_size), ())[:max(0, k)]


class LLMRerankRecommender:
    def __init__(self, item_titles: Mapping[int, str], config=None, *, model=None, tokenizer=None):
        self.config = config or LLMRerankConfig()
        self.item_titles = item_titles
        self.template = _prompt_template("llm_rerank")
        _set_model(self, model, tokenizer)

    def format_prompt(self, history, observed, pool, k, *, title_chars=None):
        limit = self.config.max_title_chars if title_chars is None else title_chars

        def title(item):
            return _title(self.item_titles[item], limit) or "(untitled)"

        history_entries = [
            title(item) if count is None else f"{title(item)} (x{count})"
            for item, count in _history_items_with_counts(
                history, self.config.max_history_items, self.config.include_history_counts,
            )
        ]
        return self.template.format(
            history_titles="; ".join(history_entries) or "(none)",
            observed_titles="; ".join(map(title, observed)) or "(none)",
            pool_size=len(pool), k=k,
            candidate_list="\n".join(f"{i}. {title(item)}" for i, item in enumerate(pool, 1)),
        )

    def _compact_prompt_ids(self, history, observed, pool, k):
        prefill_ids = _encode(self.tokenizer, self.config.assistant_prefill) if self.config.assistant_prefill else []
        limit = self.config.max_title_chars
        while limit >= 1:
            tokens = _prompt_ids(
                self.tokenizer, self.format_prompt(history, observed, pool, k, title_chars=limit)
            )
            if len(tokens) + len(prefill_ids) <= self.config.max_prompt_tokens:
                return tokens + prefill_ids
            limit = min(limit - 1, int(limit * 0.75))
        raise ValueError("Prompt token budget cannot fit all numbered candidates.")

    def generate_slates_batch(self, histories, observed, pools, bct_scores, k=10):
        """Return (item slates, audits); latency is amortized batch ms per order.

        Counts cover every parsed entry before clipping to k. An unparseable response
        has zero parsed entries, so the full deficit appears in fallback_slots.
        """
        slates, audits = [], []
        for rows in _batch_rows(histories, observed, pools, bct_scores, k, self.config.batch_size):
            _ensure_model(self)
            started = perf_counter()
            ranks = [_bct_rank(p, o, s, k) for _, o, p, s in rows]
            prompts = [self._compact_prompt_ids(h, o, p, k) for h, o, p, _ in rows]
            outputs = _generate(self.model, self.tokenizer, prompts, self.config.max_new_tokens)
            for (_, obs, pool, _), tokens, ranking in zip(rows, outputs, ranks, strict=True):
                cont = self.tokenizer.decode(tokens, skip_special_tokens=True)
                values = _raw_slate(self.config.assistant_prefill + cont)
                valid = _valid_indices(values, pool, obs)
                selected = [pool[index - 1] for index in valid[:k]]
                slates.append(_fill(selected, ranking, k))
                audits.append(dict(
                    raw_valid_count=len(valid), invalid_or_dup_count=len(values) - len(valid),
                    fallback_slots=k - len(selected),
                ))
            latency = (perf_counter() - started) * 1000 / len(rows)
            for audit in audits[-len(rows):]:
                audit["latency_ms"] = latency
        return slates, audits
