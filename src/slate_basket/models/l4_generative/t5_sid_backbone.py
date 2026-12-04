"""Random-init T5 with item-level SID scoring and full-vocabulary beam search."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from operator import index
from zlib import crc32

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import T5Config, T5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput

from slate_basket.models.base import PredictionRequest


@dataclass(frozen=True)
class T5SIDConfig:
    d_model: int = 128
    d_ff: int = 1024
    n_heads: int = 6
    d_kv: int = 64
    n_encoder_layers: int = 4
    n_decoder_layers: int = 4
    dropout: float = 0.1
    user_buckets: int = 2000
    max_history: int = 20
    score_batch_size: int = 128

    def __post_init__(self):
        if (min(self.d_model, self.d_ff, self.n_heads, self.d_kv, self.n_encoder_layers,
                self.n_decoder_layers, self.user_buckets, self.max_history, self.score_batch_size) < 1
                or not 0 <= self.dropout < 1):
            raise ValueError("Invalid T5 SID configuration")


class SIDVocabulary:
    pad = 0
    bos = 1
    eos = 2

    def __init__(self, item_sids: Mapping[int, Sequence[int]], user_buckets: int, level_sizes=None):
        sids = {index(i): tuple(index(c) for c in sid) for i, sid in item_sids.items()}
        if (not sids or any(not sid or min(sid) < 0 for sid in sids.values())
                or len(set(sids.values())) != len(sids) or user_buckets < 1):
            raise ValueError("SID vocabulary requires a nonempty bijective item-to-code mapping")
        self.user_buckets = user_buckets
        length = max(map(len, sids.values()))
        minima = [0] * length
        for sid in sids.values():
            for j, c in enumerate(sid):
                minima[j] = max(minima[j], c + 1)
        sizes = tuple(minima if level_sizes is None else map(index, level_sizes))
        if len(sizes) != length or any(a < b for a, b in zip(sizes, minima)):
            raise ValueError("SID position vocabulary cannot encode the catalog codes")
        self.offsets = []
        start = 3 + user_buckets
        for size in sizes:
            self.offsets.append(start)
            start += size
        self.size = start
        self.tokens = {i: tuple(self.offsets[j] + c for j, c in enumerate(sid)) for i, sid in sids.items()}

    def user_token(self, user_id):
        return 3 + crc32(str(user_id).encode("utf-8")) % self.user_buckets

    def encoder_tokens(self, user, history, max_history):
        tokens = [self.user_token(user)]
        for item in history[-max_history:]:
            tokens.extend(self.tokens[item])
        return [*tokens, self.eos]

    def target_tokens(self, item):
        return (*self.tokens[item], self.eos)


@dataclass
class _TrieNode:
    children: dict[int, "_TrieNode"] = field(default_factory=dict)
    item: int | None = None
    min_item: int | None = None


class SIDTrie:
    """Trie of valid complete item paths. EOS labels terminal edges explicitly."""

    def __init__(self, vocabulary, items):
        self.root = _TrieNode()
        for item in sorted(items):
            node = self.root
            for tok in vocabulary.target_tokens(item):
                node = node.children.setdefault(tok, _TrieNode())
                if node.min_item is None:
                    node.min_item = item
            node.item = item


class T5SIDBackbone(nn.Module):
    def __init__(self, item_sids, config: T5SIDConfig | None = None, *, level_sizes=None):
        super().__init__()
        self.config = config or T5SIDConfig()
        c = self.config
        self.vocab = SIDVocabulary(item_sids, c.user_buckets, level_sizes=level_sizes)
        self.model = T5ForConditionalGeneration(T5Config(
            vocab_size=self.vocab.size, d_model=c.d_model, d_ff=c.d_ff, num_heads=c.n_heads, d_kv=c.d_kv,
            num_layers=c.n_encoder_layers, num_decoder_layers=c.n_decoder_layers, dropout_rate=c.dropout,
            pad_token_id=self.vocab.pad, bos_token_id=self.vocab.bos, eos_token_id=self.vocab.eos,
            decoder_start_token_id=self.vocab.bos, use_cache=False,
        ))

    @property
    def device(self):
        return self.model.device

    def _padded(self, rows, padding):
        return pad_sequence([torch.tensor(r, dtype=torch.long) for r in rows], batch_first=True,
                            padding_value=padding).to(self.device)

    def training_loss(self, users, histories, targets, *, temperature=1.0):
        """Ranking-guided token CE: full-vocabulary logits scaled before softmax."""
        if not 0 < temperature < float("inf"):
            raise ValueError("Token temperature must be finite and positive")
        encoder = self._padded([self.vocab.encoder_tokens(u, h, self.config.max_history)
                                for u, h in zip(users, histories, strict=True)], self.vocab.pad)
        labels = self._padded([self.vocab.target_tokens(i) for i in targets], -100)
        decoder = self._shift(labels)
        logits = self.model(input_ids=encoder, attention_mask=encoder.ne(self.vocab.pad),
                            decoder_input_ids=decoder, decoder_attention_mask=decoder.ne(self.vocab.pad)).logits
        return F.cross_entropy(logits.float().flatten(0, 1) / temperature, labels.flatten(), ignore_index=-100)

    def _shift(self, labels):
        return F.pad(labels[:, :-1].masked_fill(labels[:, :-1] == -100, self.vocab.pad),
                     (1, 0), value=self.vocab.bos)

    def _context(self, request):
        if not isinstance(request, PredictionRequest) or request.observed_items or not request.history_items:
            raise ValueError("SID inference requires a GT-free next-item request with a known history")
        source = torch.tensor([self.vocab.encoder_tokens(
            request.user_id, request.history_items, self.config.max_history)], device=self.device)
        return self.model.encoder(input_ids=source, return_dict=True).last_hidden_state

    def _pool(self, request, excluded_items):
        if not isinstance(request, PredictionRequest):
            raise TypeError("Expected PredictionRequest")
        pool = [index(item) for item in request.candidate_pool]
        if len(pool) != len(set(pool)):
            raise ValueError("Frozen candidate pools cannot contain duplicate items")
        excl = set() if excluded_items is None else set(excluded_items)
        items = sorted(i for i in pool if i not in excl)
        if any(i not in self.vocab.tokens for i in items):
            raise ValueError("Candidate item without a registered SID")
        return items

    def _logits(self, encoded, decoder):
        memory = BaseModelOutput(last_hidden_state=encoded.expand(len(decoder), -1, -1))
        return self.model(encoder_outputs=memory, decoder_input_ids=decoder, use_cache=False).logits

    @staticmethod
    def _ordered(pairs, k):
        return sorted(pairs, key=lambda pair: (-pair[1], pair[0]))[:k]

    def _exact(self, encoded, items):
        for offset in range(0, len(items), self.config.score_batch_size):
            batch = items[offset:offset + self.config.score_batch_size]
            labels = self._padded([self.vocab.target_tokens(i) for i in batch], -100)
            logits = self._logits(encoded, self._shift(labels))
            valid = labels.ne(-100)
            values = logits.float().log_softmax(-1).gather(
                -1, labels.masked_fill(~valid, 0).unsqueeze(-1)).squeeze(-1).masked_fill(~valid, 0)
            # Accumulate in float64 to avoid reductions depending on path length/batching.
            yield from zip(batch, values.double().sum(dim=1).tolist(), strict=True)

    @torch.inference_mode()
    def exact_score_candidates(self, request: PredictionRequest, k: int | None = None, *, excluded_items=None):
        """Return (item, full-vocabulary SID log-probability including EOS), ranked."""
        items = self._pool(request, excluded_items)
        k = len(items) if k is None else index(k)
        if k < 0:
            raise ValueError("k cannot be negative")
        if not items or k == 0:
            return []
        self.eval()
        return self._ordered(self._exact(self._context(request), items), k)

    @torch.inference_mode()
    def constrained_beam_search(self, request: PredictionRequest, k: int = 10, *, beam_width: int = 20,
                                excluded_items=None):
        """Search valid SID prefixes without masking or renormalizing T5 logits.

        Finished paths compete for beam slots. Complete surviving paths are
        scored with the same teacher-forced kernel for deterministic final ties
        (prefix and teacher-forced kernels can differ by roundoff).
        """
        items = self._pool(request, excluded_items)
        if k < 0 or beam_width < 1:
            raise ValueError("Expected nonnegative k and positive beam width")
        if not items or k == 0:
            return []
        self.eval()
        encoded = self._context(request)
        root = SIDTrie(self.vocab, items).root
        beam = [((), root, 0.0)]
        while any(node.item is None for _, node, _ in beam):
            next_beam = [(p, node, s) for p, node, s in beam if node.item is not None]
            live = [(p, node, s) for p, node, s in beam if node.item is None]
            for offset in range(0, len(live), self.config.score_batch_size):
                block = live[offset:offset + self.config.score_batch_size]
                decoder = self._padded([(self.vocab.bos, *p) for p, _, _ in block], self.vocab.pad)
                lp = self._logits(encoded, decoder)[:, -1, :].float().log_softmax(-1)
                parent_indices, tokens = [], []
                for j, (_, node, _) in enumerate(block):
                    parent_indices.extend([j] * len(node.children))
                    tokens.extend(node.children)
                for j, tok, increment in zip(parent_indices, tokens, lp[parent_indices, tokens].tolist(), strict=True):
                    prefix, node, score = block[j]
                    next_beam.append(((*prefix, tok), node.children[tok], score + increment))
            beam = sorted(next_beam, key=lambda row: (-row[2], row[1].min_item))[:beam_width]
        return self._ordered(self._exact(encoded, sorted(node.item for _, node, _ in beam)), k)
