"""LC-Rec core-three alignment: local causal LM, LoRA, and balanced four-level SIDs."""

from array import array
from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from inspect import signature
from math import isfinite
from operator import index
from pathlib import Path
from random import Random

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer

from slate_basket.models.base import PredictionRequest
from slate_basket.models.l4_generative.etegrec import _atomic_torch_save, _distance_logits
from slate_basket.models.l4_generative.t5_sid_backbone import SIDTrie
from slate_basket.models.l4_generative.tiger import NextItemFitConfig, _prepare_sequences
from slate_basket.models.l5_llm.semantic_ids import strict_amazon_item_texts
from slate_basket.models.tokenizers.rq_vae import RQVAEConfig, RQVAETokenizer, disambiguate_codes


@torch.no_grad()
def sinkhorn_knopp_assign(logits, *, temperature=0.25, iterations=50):
    """Uniform-marginal Sinkhorn in log space, then deterministic quota rounding."""
    if (logits.ndim != 2 or not all(logits.shape) or not torch.isfinite(logits).all()
            or iterations < 1 or not 0 < temperature < float("inf")):
        raise ValueError("Sinkhorn needs a finite item-by-code matrix and positive budget")
    n, k = logits.shape
    plan = logits.float() / temperature
    log_marginal = torch.tensor(n / k, device=plan.device).log()
    for _ in range(iterations):
        plan = plan - plan.logsumexp(1, keepdim=True)
        plan = plan - plan.logsumexp(0, keepdim=True) + log_marginal
    plan = plan - plan.logsumexp(1, keepdim=True)
    if k == 1:
        return torch.zeros(n, device=logits.device, dtype=torch.long)
    ranked = plan.argsort(dim=1, descending=True, stable=True).cpu()
    best_two = plan.topk(2, dim=1).values
    order = (best_two[:, 0] - best_two[:, 1]).argsort(descending=True, stable=True).tolist()
    floor, remainder = divmod(n, k)
    quota = [floor] * k
    # When n < k, allocate the n available slots by transport affinity rather
    # than arbitrarily restricting assignment to the first n code indices.
    for j in plan.amax(0).argsort(descending=True, stable=True)[:remainder].tolist():
        quota[j] += 1
    assignments = [0] * n
    for row in order:
        code = next(j for j in ranked[row].tolist() if quota[j])
        quota[code] -= 1
        assignments[row] = code
    return torch.tensor(assignments, device=logits.device, dtype=torch.long)


class LCRecRQVAETokenizer(RQVAETokenizer):
    def __init__(self, config, *, sinkhorn_temperature=0.25, sinkhorn_iterations=50):
        if config.n_levels != 4:
            raise ValueError("LC-Rec uses exactly four residual-quantization levels")
        super().__init__(config)
        self.sinkhorn_temperature = sinkhorn_temperature
        self.sinkhorn_iterations = sinkhorn_iterations

    @torch.no_grad()
    def balanced_codes(self, features, *, batch_size=1024):
        """Nearest-neighbor RQ, then balance only duplicate SIDs within their prefix."""
        device = next(self.parameters()).device
        features = torch.as_tensor(features, dtype=torch.float32)
        if (features.ndim != 2 or not len(features) or features.shape[1] != self.config.input_dim or batch_size < 1
                or not torch.isfinite(features).all()):
            raise ValueError("LC-Rec balanced assignment requires finite item embeddings")
        nearest, final_residuals = [], []
        final_book = self.codebooks[-1].weight
        for batch in features.split(batch_size):
            residual = self.encoder(batch.to(device))
            prefix = []
            for book in self.codebooks[:-1]:
                ids = _distance_logits(residual, book.weight).argmax(-1)
                residual = residual - book(ids)
                prefix.append(ids)
            fourth = _distance_logits(residual, final_book).argmax(-1)
            nearest.append(torch.stack((*prefix, fourth), dim=-1))
            final_residuals.append(residual)
        codes = torch.cat(nearest)
        residuals = torch.cat(final_residuals)
        groups = defaultdict(list)
        for row, (a, b, c, d) in enumerate(codes.tolist()):
            groups[a, b, c].append((row, d))
        for group in groups.values():
            if len(group) < 2:
                continue
            counts = Counter(d for _, d in group)
            collisions = [row for row, d in group if counts[d] > 1]
            if not collisions:
                continue
            # A unique full SID is reserved even when its three-code prefix
            # is also shared by a different set of genuinely colliding rows.
            available = torch.tensor([d for d in range(len(final_book)) if counts[d] != 1], device=device)
            logits = _distance_logits(residuals[collisions], final_book[available])
            fourth = sinkhorn_knopp_assign(logits, temperature=self.sinkhorn_temperature,
                                          iterations=self.sinkhorn_iterations)
            codes[collisions, -1] = available[fourth]
        return codes

    def _epoch_context(self, *, balance_features):
        return self.balanced_codes(balance_features)[:, -1].cpu()

    def fit(self, x, **kwargs):
        features = torch.as_tensor(x, dtype=torch.float32).detach().cpu()
        return super().fit(features, balance_features=features, **kwargs)

    def _batch_loss(self, batch, indices, context):
        residual = z = self.encoder(batch)
        quantization = []
        vectors = []
        for level, book in enumerate(self.codebooks):
            codes = (context[indices].to(z.device) if level == 3 else
                     _distance_logits(residual.detach(), book.weight.detach()).argmax(-1))
            chosen = book(codes)
            quantization.append(F.mse_loss(chosen, residual.detach())
                                + self.config.beta * F.mse_loss(residual, chosen.detach()))
            vectors.append(chosen)
            residual = residual - chosen.detach()
        reconstructed = self.decoder(torch.stack(vectors).sum(0).detach() + (z - z.detach()))
        return F.mse_loss(reconstructed, batch) + torch.stack(quantization).mean()

    def item_sids(self, features, item_indices):
        ids = list(map(index, item_indices))
        if len(ids) != len(features) or len(set(ids)) != len(ids):
            raise ValueError("LC-Rec item indices must align to unique feature rows")
        order = sorted(range(len(ids)), key=ids.__getitem__)
        # Resolve equal-cost Sinkhorn rows independently of input table order.
        ranked = disambiguate_codes(self.balanced_codes(torch.as_tensor(features)[order]).tolist(),
                                    [ids[j] for j in order])
        # Keep four tokens: only colliding rows beyond the first need an
        # extended level-three token, outside the learned codebook range.
        # Distinct original last-level codes may collide under the same
        # three-token prefix; number all their overflow rows together.
        next_code, result = {}, {}
        for i, (a, b, c, d, rank) in ranked.items():
            prefix = (a, b, c)
            if rank:
                d = next_code.get(prefix, self.config.codebook_size)
                next_code[prefix] = d + 1
            result[i] = (*prefix, d)
        return result


@dataclass(frozen=True)
class LCRecExample:
    task: str
    prompt: str
    response: str


def _checked_sids(item_sids):
    mapping = {index(i): tuple(map(index, sid)) for i, sid in item_sids.items()}
    if (not mapping or any(len(s) != 4 or min(s) < 0 for s in mapping.values())
            or len(set(mapping.values())) != len(mapping)):
        raise ValueError("LC-Rec needs a bijective catalog of four-code SIDs")
    return mapping


def _sid_token(level, code):
    return f"<s{level}_{code}>"


def _sid_text(sid):
    return "".join(_sid_token(level, code) for level, code in enumerate(sid))


def _sequential_prompt(history):
    return f"Predict the next item index. Item index history: {' '.join(history)}\nNext item index:"


def _strict_text_map(items_df):
    texts = strict_amazon_item_texts(items_df)
    ids = list(map(index, items_df["item_idx"]))
    if len(ids) != len(set(ids)) or any("spec__" in t.casefold() for t in texts):
        raise ValueError("LC-Rec requires unique item indices and no oracle spec__ markers in model text")
    return dict(zip(ids, texts, strict=True))


class LCRecMultitaskDataset(Sequence):
    """Store (task, item or sequence row, target offset) triples, not rendered prompts."""

    def __init__(self, texts, sids, seqs, *, max_history, max_examples, seed):
        if max_history < 1 or (max_examples is not None and max_examples < 1):
            raise ValueError("max_history and max_examples must be positive")
        if texts.keys() != sids.keys():
            raise ValueError("LC-Rec SIDs must align to the approved item catalog")
        self.texts, self.sids, self.seqs, self.max_history = texts, sids, seqs, max_history
        self.refs = array("q")
        rng = Random(seed)
        for seen, ref in enumerate(self._references()):
            if max_examples is None or seen < max_examples:
                self.refs.extend(ref)
            elif (chosen := rng.randrange(seen + 1)) < max_examples:
                self.refs[3 * chosen:3 * chosen + 3] = array("q", ref)

    def _references(self):
        for item in sorted({i for _, seq, _ in self.seqs for i in seq}):
            if self.texts[item]:
                yield 0, item, 0
                yield 1, item, 0
        for row, (_, seq, ends) in enumerate(self.seqs):
            for offset in range(ends[0] if ends else 1, len(seq)):
                start, stop = self._bounds(ends, offset)
                yield 2, row, offset
                if all(self.texts[seq[j]] for j in range(start, stop)):
                    yield 3, row, offset
                if self.texts[seq[offset]]:
                    yield 4, row, offset

    def _bounds(self, ends, offset):
        stop = ends[bisect_right(ends, offset) - 1] if ends else offset
        return max(0, stop - self.max_history), stop

    def __len__(self):
        return len(self.refs) // 3

    def __getitem__(self, j):
        if isinstance(j, slice):
            return [self[i] for i in range(*j.indices(len(self)))]
        j = index(j)
        if j < 0:
            j += len(self)
        if not 0 <= j < len(self):
            raise IndexError(j)
        task, row, offset = self.refs[3 * j:3 * j + 3]
        if task == 0:
            return LCRecExample("index_text", f"Give the title and description for index {_sid_text(self.sids[row])}.",
                                self.texts[row])
        if task == 1:
            return LCRecExample("index_text", f"Give the item index for this text: {self.texts[row]}",
                                _sid_text(self.sids[row]))
        _, seq, ends = self.seqs[row]
        start, stop = self._bounds(ends, offset)
        target = seq[offset]
        if task == 3:
            prompt = "Predict the next item index. Text history: " + "\n".join(self.texts[seq[i]] for i in range(start, stop))
            return LCRecExample("asymmetric", prompt, _sid_text(self.sids[target]))
        history = [_sid_text(self.sids[seq[i]]) for i in range(start, stop)]
        if task == 2:
            return LCRecExample("sequential", _sequential_prompt(history), _sid_text(self.sids[target]))
        return LCRecExample("asymmetric", "Predict the next item's title and description. "
                            f"Item index history: {' '.join(history)}", self.texts[target])


def build_lc_rec_multitask_examples(items_df, item_sids, train_sequences, *, train_group_sizes=None,
                                     max_history=20, max_examples=None, seed=13):
    """Index the three core tasks from approved catalog text and train-only edges."""
    texts, sids = _strict_text_map(items_df), _checked_sids(item_sids)
    seqs = _prepare_sequences(train_sequences, sids, train_group_sizes)
    return LCRecMultitaskDataset(texts, sids, seqs, max_history=max_history, max_examples=max_examples, seed=seed)


@dataclass(frozen=True)
class LCRecConfig:
    max_history: int = 20
    max_prompt_tokens: int = 768
    max_response_tokens: int = 256
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    lora_targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    epochs: int = 3
    batch_size: int = 8
    lr: float = 2e-4
    max_examples: int | None = None

    def __post_init__(self):
        if (min(self.max_history, self.max_prompt_tokens, self.lora_rank, self.lora_alpha,
                self.epochs, self.batch_size) < 1 or self.max_response_tokens < 4 or not self.lora_targets
                or not 0 <= self.lora_dropout < 1 or not isfinite(self.lr) or self.lr <= 0
                or (self.max_examples is not None and self.max_examples < 1)):
            raise ValueError("Invalid LC-Rec configuration")


class _SIDInputEmbedding(nn.Module):
    def __init__(self, base, token_ids, rows):
        super().__init__()
        self.base, self.sid_rows = base, rows
        lookup = torch.full((base.weight.shape[0],), -1, dtype=torch.long, device=rows.device)
        lookup[token_ids] = torch.arange(len(token_ids), device=rows.device)
        self.register_buffer("lookup", lookup, persistent=False)

    @property
    def weight(self):
        return self.base.weight

    def forward(self, ids):
        row_ids = self.lookup[ids]
        adapted = F.embedding(row_ids.clamp_min(0), self.sid_rows)
        return torch.where(row_ids.unsqueeze(-1) >= 0, adapted, self.base(ids))


class _SIDOutputProjection(nn.Module):
    def __init__(self, base, token_ids, rows):
        super().__init__()
        self.base, self.sid_rows = base, rows
        self.register_buffer("token_ids", token_ids, persistent=False)

    @property
    def weight(self):
        return self.base.weight

    def forward(self, hidden):
        bias = getattr(self.base, "bias", None)
        rows = F.linear(hidden, self.sid_rows, None if bias is None else bias[self.token_ids])
        return self.base(hidden).index_copy(-1, self.token_ids, rows)


class LCRecRecommender:
    model_id = "lc_rec_qwen15_lora_next"
    variant = variant_tag = "qwen15_lora_core3"

    def __init__(self, item_sids=None, *, model_path=None, model=None, tokenizer=None,
                 config: LCRecConfig | None = None, device="cpu"):
        if (model is None) != (tokenizer is None):
            raise ValueError("Supply both a mock/local causal LM and tokenizer, or a local checkpoint path")
        self.config = config or LCRecConfig()
        self.device = torch.device(device)
        self.model_path = None if model_path is None else str(model_path)
        if model is None:
            if model_path is None or not Path(model_path).is_dir():
                raise ValueError("LC-Rec requires a directory containing local Qwen weights")
            tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True)
        self.tokenizer = tokenizer
        self._base = model.to(self.device)
        forward_parameters = signature(model.forward).parameters
        self._only_last_logits = "logits_to_keep" in forward_parameters
        self._cache_argument = "cache" if "cache" in forward_parameters else "past_key_values"
        self.model = None
        self.eos = tokenizer.eos_token_id
        self.pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else self.eos
        if self.eos is None:
            raise ValueError("LC-Rec tokenizer needs an assistant-end/EOS token")
        if item_sids is not None:
            self._install_sids(item_sids)

    def _install_sids(self, mapping):
        if self.model is not None:
            raise RuntimeError("A trained LC-Rec vocabulary cannot be replaced")
        self.item_sids = _checked_sids(mapping)
        codes = sorted({(level, c) for sid in self.item_sids.values() for level, c in enumerate(sid)})
        names = [_sid_token(*pair) for pair in codes]
        if self.tokenizer.add_tokens(names, special_tokens=True) != len(names):
            raise ValueError("LC-Rec requires a base tokenizer without pre-existing SID tokens")
        self._sid_token_ids = [self.tokenizer.convert_tokens_to_ids(name) for name in names]
        if any(self.tokenizer.encode(n, add_special_tokens=False) != [i]
               for n, i in zip(names, self._sid_token_ids, strict=True)):
            raise ValueError("SID tokens must be atomic in the causal LM tokenizer")
        self._tokens = {item: tuple(self.tokenizer.convert_tokens_to_ids(_sid_token(j, c))
                                   for j, c in enumerate(sid)) for item, sid in self.item_sids.items()}
        size = max(len(self.tokenizer), self._base.get_input_embeddings().weight.shape[0])
        if size != self._base.get_input_embeddings().weight.shape[0]:
            self._base.resize_token_embeddings(size, mean_resizing=False)
        self._base_vocab_size = size
        c = self.config
        self.model = get_peft_model(self._base, LoraConfig(task_type="CAUSAL_LM", r=c.lora_rank,
                                    lora_alpha=c.lora_alpha, lora_dropout=c.lora_dropout,
                                    target_modules=list(c.lora_targets)))
        input_base = self._base.get_input_embeddings()
        output_base = self._base.get_output_embeddings()
        self._tied = input_base.weight is output_base.weight
        ids = torch.tensor(self._sid_token_ids, device=self.device)
        sid_input = nn.Parameter(input_base.weight[ids].detach().clone())
        sid_output = sid_input if self._tied else nn.Parameter(output_base.weight[ids].detach().clone())
        # These adapters own only SID rows. Original rows never get gradients
        # or weight decay, and tied weights share a single trainable Parameter.
        self._base.set_input_embeddings(_SIDInputEmbedding(input_base, ids, sid_input))
        self._base.set_output_embeddings(_SIDOutputProjection(output_base, ids, sid_output))

    @property
    def sid_input_rows(self):
        return self._base.get_input_embeddings().sid_rows

    @property
    def sid_output_rows(self):
        return self._base.get_output_embeddings().sid_rows

    def _prompt_ids(self, prompt):
        if getattr(self.tokenizer, "chat_template", None):
            prompt = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                        tokenize=False, add_generation_prompt=True)
        else:
            prompt = f"User: {prompt}\nAssistant:"
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)[-self.config.max_prompt_tokens:]
        if not ids:
            raise ValueError("Empty LC-Rec causal prompt")
        return ids

    def encode_example(self, example):
        prompt = self._prompt_ids(example.prompt)
        response = self.tokenizer.encode(example.response, add_special_tokens=False)[:self.config.max_response_tokens]
        # Tokenize segments separately so BPE merging cannot move the loss
        # boundary into the user or assistant-prefix prompt.
        return [*prompt, *response, self.eos], [-100] * len(prompt) + [*response, self.eos]

    def training_loss(self, examples):
        encoded = [self.encode_example(e) for e in examples]
        inputs, labels = zip(*encoded, strict=True)

        def rows(values, pad):
            return pad_sequence([torch.tensor(v, device=self.device) for v in values],
                                batch_first=True, padding_value=pad)

        ids, y = rows(inputs, self.pad), rows(labels, -100)
        mask = torch.arange(ids.shape[1], device=self.device) < torch.tensor(
            [len(r) for r in inputs], device=self.device)[:, None]
        return self.model(input_ids=ids, attention_mask=mask, labels=y, use_cache=False).loss

    def fit_next_item_sequences(self, train_sequences, item_features=None, *, items_df, train_group_sizes=None,
                                rqvae_config=None, tokenizer_fit=None, seed=13):
        texts = _strict_text_map(items_df)
        train = _prepare_sequences(train_sequences, texts, train_group_sizes)
        torch.manual_seed(seed)
        if self.model is None:
            if item_features is None:
                raise ValueError("LC-Rec RQ-VAE fitting needs embeddings aligned to approved item text")
            f = torch.as_tensor(item_features, dtype=torch.float32).detach().cpu()
            if f.ndim != 2 or not f.shape[1] or len(f) != len(texts) or not torch.isfinite(f).all():
                raise ValueError("LC-Rec needs finite, catalog-aligned item embeddings")
            train_items = {i for _, seq, _ in train for i in seq}
            f_train = f[[j for j, item in enumerate(texts) if item in train_items]]
            cfg = rqvae_config or RQVAEConfig(input_dim=f.shape[1], n_levels=4, latent_dim=128)
            if cfg.input_dim != f.shape[1]:
                raise ValueError("LC-Rec RQ-VAE input dimension must match the item embeddings")
            self.quantizer = LCRecRQVAETokenizer(cfg).to(self.device)
            self.quantizer.initialize_codebooks(f_train, seed=seed)
            budget = tokenizer_fit or NextItemFitConfig()
            self.quantizer.fit(f_train, epochs=budget.epochs, batch_size=budget.batch_size, lr=budget.lr,
                               seed=seed)
            # Public catalog features can be indexed without using any held-out interactions.
            self._install_sids(self.quantizer.item_sids(f, list(texts)))
        c = self.config
        examples = LCRecMultitaskDataset(texts, self.item_sids, train, max_history=c.max_history,
                                        max_examples=c.max_examples, seed=seed)
        optimizer = torch.optim.AdamW((p for p in self.model.parameters() if p.requires_grad), lr=c.lr)
        rng = np.random.default_rng(seed)
        losses = []
        self.model.train()
        for _ in range(c.epochs):
            total = 0.
            indices = rng.permutation(len(examples))
            for j in range(0, len(indices), c.batch_size):
                batch = [examples[i] for i in indices[j:j + c.batch_size]]
                optimizer.zero_grad(set_to_none=True)
                loss = self.training_loss(batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite LC-Rec instruction loss")
                loss.backward()
                optimizer.step()
                total += loss.item() * len(batch)
            losses.append(total / len(examples))
        self.model.eval()
        return losses

    def target_tokens(self, item):
        return (*self._tokens[item], self.eos)

    def _request(self, request, excluded_items):
        if self.model is None:
            raise RuntimeError("Fit or load LC-Rec SIDs before inference")
        if not isinstance(request, PredictionRequest) or request.observed_items or not request.history_items:
            raise ValueError("LC-Rec inference requires a GT-free next-item request")
        pool = list(map(index, request.candidate_pool))
        excluded = set() if excluded_items is None else set(excluded_items)
        valid = [i for i in pool if i not in excluded]
        if len(pool) != len(set(pool)) or any(i not in self.item_sids for i in (*request.history_items, *valid)):
            raise ValueError("Unknown LC-Rec catalog item or duplicate frozen-pool item")
        history = [_sid_text(self.item_sids[i]) for i in request.history_items[-self.config.max_history:]]
        return self._prompt_ids(_sequential_prompt(history)), valid

    @staticmethod
    def _select_cache(cache, parents):
        if hasattr(cache, "batch_select_indices"):
            cache.batch_select_indices(parents)
            return cache
        if isinstance(cache, tuple):
            return tuple(tuple(state.index_select(0, parents) for state in layer) for layer in cache)
        raise TypeError("LC-Rec decoding needs a cache-capable causal LM")

    def _decode(self, prompt, items, width):
        self.model.eval()
        beam = [(SIDTrie(self, items).root, 0.)]
        ids = torch.tensor([prompt], device=self.device)
        cache = None
        kwargs = {"logits_to_keep": 1} if self._only_last_logits else {}
        for step in range(5):  # Four SID edges and one assistant-end/EOS edge.
            cache_arg = {} if cache is None else {self._cache_argument: cache}
            out = self.model(input_ids=ids, use_cache=True, **cache_arg, **kwargs)
            lp = out.logits[:, -1].float().log_softmax(-1)
            parent_ids, token_ids, children = [], [], []
            for parent, (node, _) in enumerate(beam):
                for token, child in node.children.items():
                    parent_ids.append(parent)
                    token_ids.append(token)
                    children.append(child)
            increments = lp[parent_ids, token_ids].tolist()
            expanded = [(child, beam[parent][1] + value, parent, token)
                        for child, value, parent, token in zip(children, increments, parent_ids, token_ids, strict=True)]
            selected = sorted(expanded, key=lambda row: (-row[1], row[0].min_item))[:width]
            beam = [(node, score) for node, score, _, _ in selected]
            if step != 4:
                parents = torch.tensor([parent for _, _, parent, _ in selected], device=self.device)
                cache = self._select_cache(out.past_key_values, parents)
                ids = torch.tensor([[token] for _, _, _, token in selected], device=self.device)
        return [(node.item, score) for node, score in beam]

    @torch.inference_mode()
    def score_next_item_request(self, request: PredictionRequest, excluded_items=None):
        prompt, items = self._request(request, excluded_items)
        return dict(self._decode(prompt, items, len(items))) if items else {}

    @torch.inference_mode()
    def constrained_beam_search(self, request: PredictionRequest, k=10, *, beam_width=20, excluded_items=None):
        if k < 0 or beam_width < 1:
            raise ValueError("Expected nonnegative k and positive beam width")
        prompt, items = self._request(request, excluded_items)
        return self._decode(prompt, items, beam_width)[:k] if items and k else []

    def recommend_next_item(self, request, k=10, *, beam_width=20, excluded_items=None):
        return self.constrained_beam_search(request, k, beam_width=beam_width, excluded_items=excluded_items)

    recommend_next = recommend_next_item

    def save_checkpoint(self, path):
        if self.model is None:
            raise RuntimeError("LC-Rec has no fitted SID vocabulary")
        _atomic_torch_save({"variant": self.variant, "item_sids": self.item_sids, "config": asdict(self.config),
                            "model_path": self.model_path, "token_ids": self._sid_token_ids,
                            "vocab_size": self._base_vocab_size, "tied": self._tied,
                            "lora": get_peft_model_state_dict(self.model, save_embedding_layers=False),
                            "sid_input_rows": self.sid_input_rows.detach(),
                            "sid_output_rows": None if self._tied else self.sid_output_rows.detach()}, path)

    @classmethod
    def load_checkpoint(cls, path, *, model_path=None, model=None, tokenizer=None, device="cpu"):
        """Restore adapters into the same unmodified base model/tokenizer revision."""
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state["variant"] != cls.variant:
            raise ValueError("Not an LC-Rec core-three checkpoint")
        result = cls(state["item_sids"], model_path=model_path or state["model_path"], model=model, tokenizer=tokenizer,
                     config=LCRecConfig(**state["config"]), device=device)
        if (result._sid_token_ids != state["token_ids"] or result._tied != state["tied"]
                or result._base_vocab_size != state["vocab_size"]):
            raise ValueError("LC-Rec checkpoint does not match the base model or tokenizer vocabulary")
        expected = get_peft_model_state_dict(result.model, save_embedding_layers=False)
        if expected.keys() != state["lora"].keys():
            raise ValueError("LC-Rec checkpoint does not match the base adapter layout")
        set_peft_model_state_dict(result.model, state["lora"])
        with torch.no_grad():
            result.sid_input_rows.copy_(state["sid_input_rows"])
            if not result._tied:
                result.sid_output_rows.copy_(state["sid_output_rows"])
        result.model.eval()
        return result
