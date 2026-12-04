"""Coverage-reward GRPO over the SFT model's order-local SID grammar."""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import asdict, dataclass
from heapq import merge
from inspect import signature
from pathlib import Path
from random import Random

import pandas as pd
import torch

from slate_basket.data.masking import mask_single_order
from slate_basket.evaluation.metrics import catcov_at_k, recall_at_k

from .llm_cat_item import _load_config, _save_adapter
from .llm_rerank import _prompt_ids
from .llm_sid_gen import LLMSIDGenConfig, LLMSIDGenRecommender, TokenTrieLogitsProcessor


@dataclass
class LLMCovRLConfig(LLMSIDGenConfig):
    rl_train_examples: int = 2000
    max_val_examples: int = 128
    num_generations: int = 4
    learning_rate: float = 5e-6
    policy_updates: int = 2
    kl_beta: float = 0.04
    clip_epsilon: float = 0.2
    temperature: float = 0.8
    top_p: float = 1.0
    reward: str = "covered_categories_count"


@dataclass(frozen=True)
class RolloutBasket:
    user_id: object
    order_id: object
    history: dict[int, int]
    observed: list[int]
    target: list[int]
    pool: list[int]


def covered_categories_count(slate, target, item_to_category):
    """Count C(S) ∩ C(T), including same-category non-target items.

    This is the RL reward, not Table 5 CatCov, which requires item hits.
    """
    return len({item_to_category[i] for i in slate} & {item_to_category[i] for i in target})


def group_advantages(rewards):
    rewards = torch.as_tensor(rewards, dtype=torch.float32)
    return (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-6)


def _rank_counts(counts):
    return sorted(counts, key=lambda i: (-counts[i], i))


def build_rollout_baskets(orders, masks, users, sid_items, *, k=10, pool_size=200,
                          max_train=2000, max_tuning=128, seed=13):
    """Use leave-user-out train popularity and strictly preceding user history.

    There is no common cross-user timestamp in the processed schema. The global
    ranking uses only other users' training orders, so it cannot read the focal
    user's current or later purchases. Train pools seed the order's own masked
    targets, then history, then that ranking; tuning uses full train history and
    ordinary train popularity without target injection.
    """
    if not (1 <= k <= pool_size and max_train >= 0 and max_tuning >= 1):
        raise ValueError("Invalid slate, pool or example budget.")
    if not users["user_id"].is_unique:
        raise ValueError("Expected unique user roles.")
    train = orders.loc[orders["split"].eq("train")].sort_values(["user_id", "order_seq"])
    if train.duplicated(["user_id", "order_seq"]).any():
        raise ValueError("Ambiguous training purchase history.")
    tuning_users = users.loc[users["val_role"].eq("tuning"), "user_id"]
    val = masks.loc[masks["split"].eq("val") & masks["mask_id"].eq("half_basket_main")
                    & masks["user_id"].isin(tuning_users)].sort_values(["user_id", "order_id"])
    if val.empty or not val["user_id"].is_unique:
        raise ValueError("Expected one focal tuning mask per tuning user represented.")
    if len(val) > max_tuning:
        val = val.sample(max_tuning, random_state=seed).sort_values(["user_id", "order_id"])
    val_users = set(val["user_id"])

    sid_items = set(sid_items)
    popularity = Counter()
    eligible = []
    for idx, items in enumerate(train["items"]):
        basket = set(map(int, items))
        if basket - sid_items:
            raise ValueError("Training basket contains an item without a checkpoint SID.")
        popularity.update(basket)
        if len(basket) >= 2:
            eligible.append(idx)
    if not eligible:
        raise ValueError("No eligible training baskets.")
    ranking = _rank_counts(popularity)
    rng = Random(seed)
    selected = set(rng.sample(eligible, min(max_train, len(eligible))) if max_train else eligible)
    selected_users = set(train.iloc[sorted(selected)]["user_id"])
    user_counts = {}
    for row in train.loc[train["user_id"].isin(selected_users), ["user_id", "items"]].itertuples(index=False):
        user_counts.setdefault(row.user_id, Counter()).update(set(map(int, row.items)))

    def make(row, history, observed, target, *, training):
        blocked = set(observed)
        if not target or blocked.intersection(target) or (blocked | set(target)) - sid_items:
            raise ValueError("Invalid O/T mask or missing SID.")
        pool = []
        seen = set(blocked)
        # Targets are usable by the sampler only in training. No target enters a prompt.
        fallback = ranking
        if training:
            own = user_counts[row.user_id]

            def rank_key(item):
                return own[item] - popularity[item], item

            adjusted = sorted((i for i in own if popularity[i] > own[i]), key=rank_key)
            fallback = merge((i for i in ranking if i not in own), adjusted, key=rank_key)
        for source in (sorted(set(target)) if training else (), _rank_counts(history), fallback):
            for item in source:
                if item not in seen:
                    seen.add(item)
                    pool.append(item)
                    if len(pool) == pool_size:
                        return RolloutBasket(row.user_id, row.order_id, dict(history), observed, target, pool)
        raise ValueError(f"Not enough distinct unobserved training items for a pool of {pool_size}.")

    examples, val_history = [], {}
    current_user, history = None, Counter()
    for idx, row in enumerate(train.itertuples(index=False)):
        if row.user_id != current_user:
            current_user, history = row.user_id, Counter()
            if current_user in val_users:
                val_history[current_user] = history
        basket = list(dict.fromkeys(map(int, row.items)))
        if idx in selected:
            observed, target = mask_single_order(basket, "fixed_ratio", rng.randrange(2**32))
            examples.append(make(row, history, observed, target, training=True))
        history.update(basket)
    tuning = [make(row, val_history.get(row.user_id, {}), list(map(int, row.observed_items)),
                   list(map(int, row.target_items)), training=False) for row in val.itertuples(index=False)]
    return examples, tuning


@dataclass
class _Rollout:
    ids: torch.Tensor
    allowed: torch.Tensor
    selected: torch.Tensor
    old_logprobs: torch.Tensor
    slates: list[list[int]]


class LLMCovRLRecommender(LLMSIDGenRecommender):
    config: LLMCovRLConfig

    def __init__(self, items, item_to_sid, config=None, *, category_names=None, model=None, tokenizer=None):
        if isinstance(items, (str, Path)):
            items = pd.read_parquet(items)
        if items["category_id"].isna().any():
            raise ValueError("CovRL requires catalog category IDs.")
        super().__init__(items, item_to_sid, config or LLMCovRLConfig(), category_names=category_names,
                         model=model, tokenizer=tokenizer)
        self.item_to_category = items.set_index("item_idx")["category_id"].to_dict()
        self.sft_parent = None
        self._can_fit = False

    def _load_sid_adapter(self, path, metadata, *, trainable):
        from peft import PeftModel

        if self.sid_vocabulary != metadata["sid_vocabulary"]:
            raise ValueError("The supplied semantic IDs do not match the checkpoint vocabulary.")
        if self._prepare_vocabulary() != metadata["sid_token_ids"]:
            raise ValueError("Checkpoint SID token IDs do not match the local base tokenizer.")
        self.model = PeftModel.from_pretrained(self.model, path, is_trainable=trainable)
        self.model.eval()

    @classmethod
    def from_sft(cls, path, items, item_to_sid, *, category_names=None, model_path=None, device=None,
                 model=None, tokenizer=None, **rl_options):
        mutable = {"batch_size", "seed", "epochs", "rl_train_examples", "max_val_examples", "num_generations",
                   "policy_updates", "learning_rate", "kl_beta", "clip_epsilon", "temperature", "top_p", "reward"}
        if unknown := rl_options.keys() - mutable:
            raise ValueError(f"Cannot override SFT prompt/adapter settings: {sorted(unknown)}")
        sft, metadata = _load_config(path, LLMSIDGenConfig, None, device)
        if model_path is not None:
            if Path(sft.model_path).resolve() != Path(model_path).resolve():
                raise ValueError("CovRL must use the same base model directory as the SFT parent.")
            sft.model_path = str(model_path)
        cfg = LLMCovRLConfig(**{**asdict(sft), "epochs": 1, "learning_rate": 5e-6,
                                "max_val_examples": 128, **rl_options})
        rec = cls(items, item_to_sid, cfg, category_names=category_names, model=model, tokenizer=tokenizer)
        rec._load_sid_adapter(path, metadata, trainable=True)
        rec.sft_parent = str(Path(path).resolve())
        rec._can_fit = True
        return rec

    def save(self, path):
        if not self.sft_parent or self._added_ids is None:
            raise ValueError("CovRL requires an initialized SFT parent.")
        if Path(path).resolve() == Path(self.sft_parent):
            raise ValueError("Refusing to overwrite the SFT parent.")
        _save_adapter(self, path, sid_vocabulary=self.sid_vocabulary, sid_token_ids=self._added_ids,
                      sft_parent=self.sft_parent)

    @classmethod
    def load(cls, path, items, item_to_sid, *, category_names=None, model_path=None, device=None,
             model=None, tokenizer=None):
        config, metadata = _load_config(path, LLMCovRLConfig, model_path, device)
        rec = cls(items, item_to_sid, config, category_names=category_names, model=model, tokenizer=tokenizer)
        rec._load_sid_adapter(path, metadata, trainable=False)
        rec.sft_parent = metadata["sft_parent"]
        return rec

    @torch.no_grad()
    def _sample_group(self, basket, k):
        from transformers import GenerationConfig

        cfg = self.config
        mapping = {self.sids[item]: item for item in basket.pool}
        prompt = _prompt_ids(self.tokenizer, self.format_prompt(basket.history, basket.observed, k))
        if not prompt or cfg.max_seq_length <= cfg.max_new_tokens or cfg.max_new_tokens < 5 * k:
            raise ValueError("The parent prompt and token budget must fit a complete K-SID slate.")
        prompt = prompt[-(cfg.max_seq_length - cfg.max_new_tokens):]
        processor = TokenTrieLogitsProcessor(self.tokenizer, [mapping] * cfg.num_generations, k=k,
                                             prompt_width=len(prompt), token_cache=self._sid_tokens)
        ids = torch.tensor([prompt] * cfg.num_generations, device=self.model.device)
        # Fresh config: don't inherit Qwen's top-k, special-token suppression, etc.
        base_generate = self.model.get_base_model().generate
        legacy = {"use_model_defaults": False} if "use_model_defaults" in signature(base_generate).parameters else {}
        output = self.model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), logits_processor=[processor],
            generation_config=GenerationConfig(
                do_sample=True, temperature=cfg.temperature, top_p=cfg.top_p, top_k=0,
                max_new_tokens=5 * k, eos_token_id=processor.eos, pad_token_id=processor.pad,
                num_beams=1, repetition_penalty=1.0, suppress_tokens=[], begin_suppress_tokens=[],
                use_cache=True, return_dict_in_generate=True, output_scores=True,
            ), **legacy,
        )
        sequences = output.sequences
        tokens = sequences[:, len(prompt):].tolist()
        if len(tokens) != cfg.num_generations or any(len(suffix) != 5 * k or suffix[-1] != processor.eos
                                                    for suffix in tokens):
            raise RuntimeError("Constrained rollout did not terminate after K complete SIDs.")
        slates, support, columns = [], [], []
        for row, suffix in enumerate(tokens):
            slate = [mapping[sid] for sid in processor.decode(row, suffix)]
            if len(slate) != k or len(set(slate)) != k or not set(slate).isdisjoint(basket.observed):
                raise RuntimeError("Invalid constrained rollout; no fallback is permitted during GRPO.")
            slates.append(slate)
            support.append([processor._next(row, suffix[:i]) for i in range(len(suffix))])
        if cfg.top_p < 1:
            # Freeze the sampled nucleus support for old/current/reference replay.
            # The default (top_p=1) uses the entire legal trie support at each prefix.
            for i, scores in enumerate(output.scores):
                legal = [choices[i] for choices in support]
                rows = [row for row, choices in enumerate(legal) for _ in choices]
                keep = torch.isfinite(scores[rows, [token for choices in legal for token in choices]]).tolist()
                offset = 0
                for row, choices in enumerate(legal):
                    support[row][i] = [token for token, ok in zip(choices, keep[offset:offset + len(choices)]) if ok]
                    offset += len(choices)
        width = max(len(choices) for row in support for choices in row)
        for suffix, row in zip(tokens, support, strict=True):
            columns.append([choices.index(token) for choices, token in zip(row, suffix, strict=True)])
        allowed = torch.tensor([[choices + [-1] * (width - len(choices)) for choices in row] for row in support],
                               device=ids.device)
        selected = torch.tensor(columns, device=ids.device)
        # Use actual post-processor sampling scores for π_old (cached decoding
        # can round differently from a full-prefix forward in mixed precision).
        sampled = torch.stack([scores.gather(-1, allowed[:, i].clamp_min(0))
                               for i, scores in enumerate(output.scores)], dim=1).float()
        old = self._selected_logprobs(sampled, allowed, selected)
        if not torch.isfinite(old).all():
            raise RuntimeError("Nonfinite behavior log-probabilities in constrained rollout.")
        return _Rollout(sequences, allowed, selected, old, slates)

    @staticmethod
    def _selected_logprobs(logits, allowed, selected):
        logits = logits.masked_fill(allowed.lt(0), -torch.inf)
        return logits.log_softmax(-1).gather(-1, selected.unsqueeze(-1)).squeeze(-1)

    def _logprobs(self, rollout):
        length = rollout.allowed.shape[1]
        # Qwen can omit the prompt LM-head projection. The token before the
        # completion predicts its first token; the very last logit is unused.
        forward = self.model.get_base_model().forward
        kwargs = {"logits_to_keep": length + 1} if "logits_to_keep" in signature(forward).parameters else {}
        logits = self.model(input_ids=rollout.ids, use_cache=False, **kwargs).logits[:, -length - 1:-1]
        legal = logits.gather(-1, rollout.allowed.clamp_min(0)).float() / self.config.temperature
        return self._selected_logprobs(legal, rollout.allowed, rollout.selected)

    @staticmethod
    @torch.no_grad()
    def _restore(params, snapshot):
        for param, saved in zip(params, snapshot, strict=True):
            param.copy_(saved)

    @torch.no_grad()
    def _reference_logprobs(self, rollout, params, sft_snapshot):
        # Same frozen base, *initial SFT* LoRA AND learned SID embedding rows.
        # Swap only outside any live autograd graph; the optimizer keeps its parameters.
        current = [param.detach().clone() for param in params]
        try:
            self._restore(params, sft_snapshot)
            return self._logprobs(rollout)
        finally:
            self._restore(params, current)

    def _tuning_metrics(self, tuning, k):
        slates, audits = self.generate_slates_batch(
            [b.history for b in tuning], [b.observed for b in tuning], [b.pool for b in tuning],
            [[0.0] * len(b.pool) for b in tuning], k=k,
        )
        if any(row["fallback_slots"] for row in audits):
            raise RuntimeError("Tuning decoder did not generate a complete K-SID slate.")
        return {
            "catcov": sum(catcov_at_k(s, set(b.target), self.item_to_category, k)
                          for s, b in zip(slates, tuning, strict=True)) / len(tuning),
            "recall": sum(recall_at_k(s, set(b.target), k)
                          for s, b in zip(slates, tuning, strict=True)) / len(tuning),
        }

    def fit(self, orders, masks, users, *, k=10, pool_size=200):
        cfg = self.config
        if not self._can_fit:
            raise ValueError("Initialize from the original SFT adapter before fitting CovRL.")
        if (cfg.num_generations < 2 or cfg.epochs < 1 or cfg.policy_updates < 1
                or not all(map(math.isfinite, (cfg.learning_rate, cfg.kl_beta, cfg.temperature)))
                or not (cfg.learning_rate > 0 and cfg.kl_beta >= 0 and cfg.temperature > 0
                        and 0 < cfg.clip_epsilon < 1 and 0 < cfg.top_p <= 1)
                or cfg.reward != "covered_categories_count"):
            raise ValueError("Invalid CovRL hyperparameters.")
        self._can_fit = False
        start = time.perf_counter()
        train, tuning = build_rollout_baskets(
            orders, masks, users, self.sids, k=k, pool_size=pool_size, max_train=cfg.rl_train_examples,
            max_tuning=cfg.max_val_examples, seed=cfg.seed,
        )
        # Keep dropout off in both policy and reference, including PPO replay.
        self.model.eval()
        params = [p for p in self.model.parameters() if p.requires_grad]
        if not params:
            raise ValueError("No trainable SFT adapter parameters.")
        sft_snapshot = [p.detach().clone() for p in params]
        optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=0.0)
        best = best_key = None
        logs = []
        rng = Random(cfg.seed)
        torch.manual_seed(cfg.seed)
        for epoch in range(1, cfg.epochs + 1):
            rng.shuffle(train)
            zero_groups = steps = 0
            reward_sum = 0.0
            for index, basket in enumerate(train, 1):
                if index % 100 == 0:
                    print(f"CovRL epoch {epoch}: {index}/{len(train)} groups; {steps} updates", flush=True)
                rollout = self._sample_group(basket, k)
                rewards = [covered_categories_count(s, basket.target, self.item_to_category) for s in rollout.slates]
                reward_sum += sum(rewards)
                if min(rewards) == max(rewards):
                    zero_groups += 1
                    continue
                advantages = group_advantages(rewards).to(rollout.ids.device)[:, None]
                old = rollout.old_logprobs
                ref = self._reference_logprobs(rollout, params, sft_snapshot)
                for _ in range(cfg.policy_updates):
                    optimizer.zero_grad(set_to_none=True)
                    policy = self._logprobs(rollout)
                    ratio = (policy - old).exp()
                    clipped = ratio.clamp(1 - cfg.clip_epsilon, 1 + cfg.clip_epsilon)
                    delta = ref - policy
                    kl = torch.expm1(delta) - delta  # k3, stable near 0
                    loss = (-torch.minimum(ratio * advantages, clipped * advantages) + cfg.kl_beta * kl).mean()
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite GRPO loss.")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    steps += 1
                    del loss, policy, ratio, clipped, delta, kl
            optimizer.zero_grad(set_to_none=True)
            tuning_metrics = self._tuning_metrics(tuning, k)
            key = tuning_metrics["catcov"], tuning_metrics["recall"]
            if best_key is None or key > best_key:
                best_key = key
                best = [p.detach().to("cpu", copy=True) for p in params]
                best_epoch = epoch
            logs.append(dict(epoch=epoch, tuning=tuning_metrics, updates=steps, zero_variance_groups=zero_groups,
                             mean_reward=reward_sum / (len(train) * cfg.num_generations)))
            print(f"CovRL: {logs[-1]}", flush=True)
        self._restore(params, best)
        return dict(epochs=logs, best_epoch=best_epoch, val_role="tuning", n_tuning=len(tuning), n_train=len(train),
                    train_pool_size=pool_size, sft_parent=self.sft_parent, training_seconds=time.perf_counter() - start)
