"""Frozen-backbone RQ5 decoders. Static SID likelihood and sampling are distinct.

Beam/Exact4Tok use full-vocabulary likelihood (the trie prunes paths only).
Autoregressive/speculative slates instead sample from valid unused trie edges.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from operator import index

import numpy as np
import torch

from slate_basket.models.l3_rerank.coverage_greedy import coverage_greedy_select
from slate_basket.models.l5_llm.trie_decoder import PackedCandidatePoolTrie

SID_LEN = 4


class SIDTrie:
    """One order's packed trie, with CPU edge intervals for search and sampling."""

    def __init__(self, pool, item_tokens):
        self.pool = tuple(map(index, pool))
        self.pool_rank = {item: i for i, item in enumerate(self.pool)}
        if not self.pool or len(self.pool_rank) != len(self.pool):
            raise ValueError("Expected a nonempty, distinct candidate pool")
        pairs = sorted((tuple(map(index, item_tokens[item])), item) for item in self.pool)
        self.codes = tuple(code for code, _ in pairs)
        if (len(set(self.codes)) != len(pairs)
                or any(len(code) != SID_LEN or min(code) < 0 for code in self.codes)):
            raise ValueError("Expected distinct four-token SIDs with nonnegative token IDs")
        self.items = tuple(item for _, item in pairs)
        self.code_by_item = dict(zip(self.items, self.codes, strict=True))
        self.leaf = {seq: j for j, seq in enumerate(self.codes)}
        self.packed = PackedCandidatePoolTrie.from_sorted_sids(torch.tensor([self.codes], device="cpu"))
        first, end = self.packed.first[0].tolist(), self.packed.end[0].tolist()
        self.edges = {}
        for depth, (starts, ends) in enumerate(zip(first, end, strict=True)):
            for j, is_first in enumerate(starts):
                if is_first:
                    token = self.codes[j][depth]
                    self.edges.setdefault(self.codes[j][:depth], {})[token] = (j, ends[j])

    def children(self, prefix, active=None):
        edges = self.edges[prefix]
        if active is None:
            return tuple(edges)
        return tuple(t for t, (lo, hi) in edges.items() if active[lo:hi].any())

    def item(self, tokens):
        return self.items[self.leaf[tokens]]

    def draft_logits(self, scores):
        if set(scores) != self.pool_rank.keys():
            raise ValueError("Draft scores must align to the entire trie pool")
        values = np.asarray([scores[i] for i in self.items], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite draft logits")
        return values


@dataclass(frozen=True)
class ScoredItem:
    item: int
    logp: float


def _rank_scores(trie, pairs):
    ranked = [ScoredItem(int(item), float(value)) for item, value in pairs]
    if not all(math.isfinite(x.logp) for x in ranked):
        raise ValueError("Nonfinite SID log-probability")
    return sorted(ranked, key=lambda x: (-x.logp, trie.pool_rank[x.item]))


def constrained_beam(trie, edge_logprobs, width):
    """Keep at most width prefixes per depth. Returned scores are not renormalized.

    edge_logprobs(prefixes, children) returns full-vocabulary log P(child | prefix),
    in the same ragged order as children. At width >= N no prefix can be pruned.
    """
    if width < 1:
        raise ValueError("Beam width must be positive")
    frontier = [((), 0.0)]
    for depth in range(SID_LEN):
        prefixes, scores = zip(*frontier, strict=True)
        children = [trie.children(p) for p in prefixes]
        expanded = [
            (p + (token,), prev + float(logp))
            for p, prev, tokens, row in zip(
                prefixes, scores, children, edge_logprobs(prefixes, children), strict=True,
            )
            for token, logp in zip(tokens, row, strict=True)
        ]
        if not all(math.isfinite(value) for _, value in expanded):
            raise ValueError("Nonfinite edge log-probability")
        if depth == SID_LEN - 1:
            return _rank_scores(trie, ((trie.item(p), score) for p, score in expanded))[:width]
        frontier = sorted(expanded, key=lambda entry: (-entry[1], entry[0]))[:width]


def exact4tok(trie, score_paths, *, chunk_size=32):
    """Score every leaf under the same static prompt; chunking is memory-only."""
    if chunk_size < 1:
        raise ValueError("Exact4Tok chunk size must be positive")
    values = []
    for start in range(0, len(trie.pool), chunk_size):
        paths = trie.codes[start:start + chunk_size]
        chunk = list(score_paths(paths))
        if len(chunk) != len(paths):
            raise ValueError("Exact4Tok scorer did not return one score per SID")
        values.extend(chunk)
    return _rank_scores(trie, zip(trie.items, values, strict=True))


def shortlist_candidates(pool, draft_scores, size, k=10, *, tie_priority=None):
    """Select exactly M (or the whole pool if smaller); ties use the stated prior."""
    pool = tuple(pool)
    if (k < 1 or min(size, len(pool)) < k or len(set(pool)) != len(pool)
            or set(draft_scores) != set(pool) or not all(map(math.isfinite, draft_scores.values()))):
        raise ValueError("Invalid shortlist, distinct pool, or aligned draft scores")
    if tie_priority is None:
        return sorted(pool, key=lambda i: -draft_scores[i])[:size]
    return sorted(pool, key=lambda i: (-draft_scores[i], -tie_priority[i], i))[:size]


def coverage_slate(scored, categories, calibrate, k=10):
    if len(scored) < k:
        raise ValueError("Coverage-Greedy requires at least K scored candidates")
    ordered = sorted(scored, key=lambda x: (-x.logp, x.item))
    pool = np.array([row.item for row in ordered], dtype=np.int64)
    probs = np.asarray(calibrate([row.logp for row in ordered]))
    if probs.shape != pool.shape or not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any():
        raise ValueError("Expected finite, aligned calibrated probabilities")
    return coverage_greedy_select(pool, probs, np.array([categories[i] for i in pool]), k=k)


def shortlist_exact_cg(pool, draft_scores, size, item_tokens, score_paths, categories,
                       calibrate, k=10, *, tie_priority=None):
    """One batched Exact4Tok branch call over the shortlisted SIDs, then CG."""
    subset = shortlist_candidates(pool, draft_scores, size, k, tie_priority=tie_priority)
    scored = exact4tok(SIDTrie(subset, item_tokens), score_paths, chunk_size=len(subset))
    return coverage_slate(scored, categories, calibrate, k), scored


def _softmax(logits, temperature):
    z = np.asarray(logits, dtype=np.float64)
    if not len(z) or not np.isfinite(z).all() or not math.isfinite(temperature) or temperature < 0:
        raise ValueError("Expected finite logits and a nonnegative temperature")
    if temperature == 0:
        result = np.zeros(len(z))
        result[z.argmax()] = 1
        return result
    mass = np.exp((z - z.max()) / temperature)
    return mass / mass.sum()


def _valid_logits(logits, children):
    if isinstance(logits, torch.Tensor):
        return logits[list(children)].float().cpu().numpy()
    return np.asarray(logits)[list(children)]


def _verified_distributions(first, verified_logits, proposals, temperature):
    rows = [first, *verified_logits[:SID_LEN - 1]]
    if isinstance(first, torch.Tensor):
        # Move only legal logits (all four positions) to the sampler, in one
        # transfer. Verification should not synchronize after every token.
        parts = [row[list(c)] for row, (c, _, _) in zip(rows, proposals, strict=True)]
        sizes = np.cumsum([len(p) for p in parts])[:-1]
        masked = np.split(torch.cat(parts).float().cpu().numpy(), sizes)
    else:
        masked = [_valid_logits(row, c) for row, (c, _, _) in zip(rows, proposals, strict=True)]
    return [_softmax(row, temperature) for row in masked]


def _draft_distribution(trie, prefix, children, active, leaf_logits, temperature):
    # Conditioning one leaf softmax on a prefix cancels its global normalizer.
    # Segment logsumexp on each active child interval preserves the exact marginal.
    intervals = [trie.edges[prefix][token] for token in children]
    leaves = [leaf_logits[lo:hi][active[lo:hi]] for lo, hi in intervals]
    peak = max(float(v.max()) for v in leaves)
    log_mass = [np.logaddexp.reduce((v - peak) / temperature) for v in leaves]
    mass = np.exp(log_mass)
    return mass / mass.sum()


def _draw(rng, probabilities):
    return int(rng.choice(len(probabilities), p=probabilities))


@dataclass(frozen=True)
class ItemSample:
    item: int
    state: object
    accepted_tokens: int


def speculative_decode_item(trie, target, state, leaf_logits, active, rng, *,
                            temperature=1.0, draft_temperature=1.0, continuation=()):
    """Advance one item, with exact accept/residual sampling on legal children.

    target.extend(state, tokens) returns (new state, logits after each token)
    without mutating state. state.logits predicts the first token. Optional fixed
    continuation (e.g. the SID separator) is committed with the accepted item.
    """
    if not math.isfinite(draft_temperature) or draft_temperature <= 0:
        raise ValueError("Draft temperature must be positive")
    prefix, proposals = (), []
    for _ in range(SID_LEN):
        children = trie.children(prefix, active)
        q = _draft_distribution(trie, prefix, children, active, leaf_logits, draft_temperature)
        j = _draw(rng, q)
        proposals.append((children, q, j))
        prefix += (children[j],)

    # Four draft tokens verified in one causal call. A deterministic separator
    # can ride on this call; its logits are ignored unless the entire draft passes.
    verified, logits = target.extend(state, prefix + tuple(continuation))
    p_rows = _verified_distributions(state.logits, logits, proposals, temperature)
    for t, ((children, q, j), p) in enumerate(zip(proposals, p_rows, strict=True)):
        if rng.random() < min(1.0, p[j] / q[j]):
            continue
        residual = np.maximum(0.0, p - q)
        residual_sum = float(residual.sum())
        # A rejection has positive residual mass in exact arithmetic.
        token = children[_draw(rng, residual / residual_sum if residual_sum > 0 else p)]
        corrected = prefix[:t] + (token,)
        if len(corrected) == SID_LEN:
            result, _ = target.extend(state, corrected + tuple(continuation))
        else:
            result, _ = target.extend(state, corrected)
            corrected, result = _complete_item(
                trie, target, result, corrected, active, rng, temperature, tuple(continuation),
            )
        return ItemSample(trie.item(corrected), result, t)
    return ItemSample(trie.item(prefix), verified, SID_LEN)


def _complete_item(trie, target, state, prefix, active, rng, temperature, continuation):
    while len(prefix) < SID_LEN:
        children = trie.children(prefix, active)
        if len(children) == 1:
            token = children[0]
        else:
            p = _softmax(_valid_logits(state.logits, children), temperature)
            token = children[int(p.argmax()) if temperature == 0 else _draw(rng, p)]
        prefix += (token,)
        suffix = continuation if len(prefix) == SID_LEN else ()
        state, _ = target.extend(state, (token,) + suffix)
    return prefix, state


def _decode_slate(trie, target, k, separator, rng, temperature, leaf_logits=None,
                  draft_temperature=1.0):
    if not 0 < k <= len(trie.pool):
        raise ValueError("Insufficient distinct candidates for the requested slate")
    state, active = target.root, np.ones(len(trie.pool), dtype=bool)
    slate, accepted, full = [], 0, 0
    for slot in range(k):
        after = (separator,) if slot < k - 1 else ()
        if leaf_logits is None:
            path, state = _complete_item(trie, target, state, (), active, rng, temperature, after)
            item = trie.item(path)
        else:
            result = speculative_decode_item(trie, target, state, leaf_logits, active, rng,
                                             temperature=temperature, draft_temperature=draft_temperature,
                                             continuation=after)
            item, state = result.item, result.state
            accepted += result.accepted_tokens
            full += result.accepted_tokens == SID_LEN
        slate.append(item)
        # SIDs are unique. Disabling the leaf masks exactly the now-empty edges.
        active[trie.leaf[trie.code_by_item[item]]] = False
    audit = {} if leaf_logits is None else dict(
        accepted_tokens=accepted, proposed_tokens=SID_LEN * k, accepted_items=full, proposed_items=k,
    )
    return slate, audit


def speculative_decode_sid_slate(trie, target, draft_scores, k, separator, rng, *,
                                 temperature=1.0, draft_temperature=1.0):
    return _decode_slate(trie, target, k, separator, rng, temperature, trie.draft_logits(draft_scores),
                         draft_temperature)


def target_decode_sid_slate(trie, target, k, separator, rng, *, temperature=0.0):
    """Matched target-only path. Temperature zero is constrained greedy (B=1)."""
    return _decode_slate(trie, target, k, separator, rng, temperature)


@dataclass(frozen=True)
class KVState:
    cache: object
    length: int
    logits: torch.Tensor


def _branch_cache(cache, batch, length):
    def expand(tensor):
        if tensor.shape[0] != 1 or tensor.shape[-2] != length:
            raise ValueError("Expected a complete single-order KV cache")
        return tensor.expand(batch, *tensor.shape[1:])

    if isinstance(cache, tuple):
        return tuple((expand(k), expand(v)) for k, v in cache)
    if not getattr(cache, "layers", None):
        raise ValueError("Expected Qwen DynamicCache or legacy tuple cache")
    fork = copy.copy(cache)
    fork.layers = []
    for layer in cache.layers:
        branch = copy.copy(layer)
        branch.keys, branch.values = expand(layer.keys), expand(layer.values)
        fork.layers.append(branch)
    return fork


class CausalSIDTarget:
    """HF causal target for one order. Forked append-only caches share the prefill."""

    def __init__(self, model, prompt_ids, *, beam_batch=32):
        if not prompt_ids or beam_batch < 1:
            raise ValueError("A nonempty prompt and positive beam batch are required")
        self.model, self.beam_batch, self.forward_passes = model, beam_batch, 0
        cache, logits = self._run([prompt_ids], None, keep=1)
        self.root = KVState(cache, len(prompt_ids), logits[0, -1])

    @torch.inference_mode()
    def _run(self, rows, state, *, keep):
        ids = torch.tensor(rows, dtype=torch.long, device=self.model.device)
        length = ids.shape[1] + (0 if state is None else state.length)
        prior = {} if state is None else {"past_key_values": _branch_cache(state.cache, len(rows), state.length)}
        output = self.model(input_ids=ids, attention_mask=ids.new_ones((len(rows), length)),
                            use_cache=True, logits_to_keep=keep, **prior)
        self.forward_passes += 1
        return output.past_key_values, output.logits

    def extend(self, state, tokens):
        cache, logits = self._run([tokens], state, keep=len(tokens))
        return KVState(cache, state.length + len(tokens), logits[0, -1]), logits[0]

    @torch.inference_mode()
    def edge_logprobs(self, prefixes, children):
        result = []
        for start in range(0, len(prefixes), self.beam_batch):
            paths = prefixes[start:start + self.beam_batch]
            options = children[start:start + self.beam_batch]
            if paths[0]:
                cache, logits = self._run(paths, self.root, keep=1)
                del cache  # No candidate KV is retained across depths.
                rows = logits[:, -1].float()
            else:
                rows = self.root.logits[None, :].float()
            # One device-to-host transfer per chunk, not per active beam.
            sizes = [len(ts) for ts in options]
            row_ids = [i for i, n in enumerate(sizes) for _ in range(n)]
            token_ids = [t for ts in options for t in ts]
            values = (rows[row_ids, token_ids] - rows.logsumexp(-1)[row_ids]).tolist()
            offset = 0
            for n in sizes:
                result.append(values[offset:offset + n])
                offset += n
        return result

    @torch.inference_mode()
    def score_paths(self, paths):
        cache, logits = self._run([row[:3] for row in paths], self.root, keep=3)
        del cache
        tokens = torch.tensor(paths, device=logits.device)
        logits = logits.float()
        rest = logits.gather(-1, tokens[:, 1:, None]).squeeze(-1) - logits.logsumexp(-1)
        root = self.root.logits.float()
        first = root[tokens[:, 0]] - root.logsumexp(-1)
        return (first.double() + rest.double().sum(-1)).tolist()


class PromptBudgetExceeded(ValueError):
    """The full numbered candidate list cannot fit, even with compact titles."""


def _rotations(pool, count):
    for r in range(count):
        shift = r * len(pool) // count
        yield pool[shift:] + pool[:shift]


def _reciprocal_consensus(pool, run, k, presentations):
    scores = dict.fromkeys(pool, 0.0)
    copied = valid = 0
    for shown in presentations:
        raw = run(shown, k)
        indices, seen = [], set()
        for slot, i in enumerate(map(_valid_index, raw), 1):
            if not 1 <= i <= len(shown) or i in seen:
                continue
            seen.add(i)
            indices.append(i)
            copied += slot <= k and slot == i
        valid += len(indices)
        for rank, i in enumerate(indices[:k], 1):
            scores[shown[i - 1]] += 1.0 / rank
    return {i: v / len(presentations) for i, v in scores.items()}, (valid, copied)


def _valid_index(value):
    try:
        return 0 if isinstance(value, (bool, np.bool_)) else index(value)
    except TypeError:
        return 0


@dataclass(frozen=True)
class RerankResult:
    slate: list[int]
    scores: dict[int, float]
    raw_valid_count: int
    raw_copied_slots: int
    raw_slots: int
    fallback_slots: int
    prompt_calls: int
    tournament: bool
    shown_copy_rate: float
    pool_head_coverage_fraction: float


def position_consensus(pool, run, *, k=10, rotations=4, fallback=None, fits=None, chunk_size=None, rng=None):
    """Fixed-pass reciprocal-rank consensus, or an explicit full-head-coverage tournament.

    run only receives an anonymized presentation order and a requested length;
    it returns raw, 1-based indices with no fallback. Each tournament bracket
    uses enough evenly spaced rotations for every member to visit a top-k slot.
    Only model nominations advance; the cheap fallback is used at the end.
    """
    pool = tuple(pool)
    default_fallback = fallback is None
    fallback = pool if default_fallback else tuple(fallback)
    if (k < 1 or rotations < 1 or len(set(pool)) != len(pool) or len(pool) < k
            or len(fallback) != len(pool) or set(fallback) != set(pool)
            or (chunk_size is not None and chunk_size < 2 * k)):
        raise ValueError("Invalid pool, fallback, or tournament dimensions")
    rng = np.random.default_rng(0) if rng is None else rng
    tie_rank = {pool[j]: r for r, j in enumerate(rng.permutation(len(pool)))}
    if (rotations > 1 or chunk_size is not None) and default_fallback:
        fallback = sorted(pool, key=tie_rank.__getitem__)
    fits = fits or (lambda shown, slots: True)
    raw_valid = copied = slots = 0
    presented_heads = []
    tournament = chunk_size is not None

    def presentations(group):
        count = (len(group) + k - 1) // k if tournament else min(rotations, len(group))
        return tuple(_rotations(group, count))

    def rank(group):
        nonlocal raw_valid, copied, slots
        take = min(k, len(group))
        passes = presentations(group)
        scores, (valid_count, copies) = _reciprocal_consensus(group, run, take, passes)
        raw_valid += valid_count
        copied += copies
        slots += len(passes) * take
        presented_heads.extend(shown[:take] for shown in passes)
        winners = sorted((i for i, score in scores.items() if score > 0),
                         key=lambda i: (-scores[i], tie_rank[i]))
        return winners[:take], scores

    def group_fits(group):
        if tournament and len(group) > chunk_size:
            return False
        return all(fits(shown, min(k, len(group))) for shown in presentations(group))

    remaining = pool
    if not tournament and not group_fits(remaining):
        raise PromptBudgetExceeded("All fixed-pass prompts must fit the complete numbered pool")
    while remaining and not group_fits(remaining):
        # Even contiguous brackets; use smaller ones if a presentation will not fit.
        minimum_groups = max(2, (len(remaining) + chunk_size - 1) // chunk_size)
        for groups in range(minimum_groups, len(remaining) + 1):
            chunks = [remaining[j * len(remaining) // groups:(j + 1) * len(remaining) // groups]
                      for j in range(groups)]
            if all(group_fits(chunk) for chunk in chunks):
                break
        else:
            raise PromptBudgetExceeded("A singleton candidate cannot fit the prompt budget")
        winners = {i for chunk in chunks for i in rank(chunk)[0]}
        if len(winners) == len(remaining):
            raise PromptBudgetExceeded("Prompt budget cannot fit a tournament that reduces the field")
        remaining = tuple(i for i in remaining if i in winners)
    selected, scores = rank(remaining) if remaining else ([], {})
    used = set(selected)
    filled = selected + [i for i in fallback if i not in used][:k - len(selected)]
    coverage = len({i for head in presented_heads for i in head}) / len(pool)
    shown_copy = sum(sum(a == b for a, b in zip(filled, head)) / len(head)
                     for head in presented_heads) / len(presented_heads)
    return RerankResult(filled, {i: scores.get(i, 0.0) for i in pool}, raw_valid, copied,
                        slots, k - len(selected), len(presented_heads), tournament, shown_copy, coverage)
