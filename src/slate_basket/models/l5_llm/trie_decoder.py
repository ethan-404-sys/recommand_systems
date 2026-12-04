"""Frozen-pool constraints for semantic codes and HuggingFace token IDs."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from operator import index

import torch
from torch.nn import functional as F

from slate_basket.models.l5_llm.semantic_ids import SID, _validate_sid


class CandidatePoolTrie:
    """Item-aware four-level trie. Missing or ambiguous SIDs are contract errors."""

    def __init__(self, pool_items: Sequence[int], item_to_sid: Mapping[int, SID]) -> None:
        self._items_by_sid: dict[SID, int] = {}
        self._edges: dict[tuple[int, ...], dict[int, set[int]]] = defaultdict(
            lambda: defaultdict(set),
        )
        self._items = set(map(index, pool_items))
        for item in self._items:
            sid = _validate_sid(item_to_sid[item])
            if sid in self._items_by_sid:
                raise ValueError("candidate items must have unique Semantic IDs")
            self._items_by_sid[sid] = item
            for level, code in enumerate(sid):
                self._edges[sid[:level]][code].add(item)

    def allowed_next_codes(
        self, prefix: tuple[int, ...], excluded_items: set[int] | None = None,
    ) -> list[int]:
        return sorted(
            code for code, descendants in self._edges.get(prefix, {}).items()
            if not excluded_items or not descendants.issubset(excluded_items)
        )

    def resolve(self, sid: SID) -> int:
        return self._items_by_sid[sid]

    def remaining_count(self, excluded_items: set[int] | None = None) -> int:
        return len(self._items) if not excluded_items else len(self._items - excluded_items)


@dataclass
class PackedCandidatePoolTrie:
    """Tensor form of CandidatePoolTrie for lexicographically sorted SID rows.

    Every edge is represented once, by its first leaf column. Leaves below
    each edge form a contiguous interval, so an active-leaf prefix sum tells
    whether the edge is legal. Padded leaves must stay inactive.
    """

    first: torch.Tensor
    end: torch.Tensor
    parent: torch.Tensor
    lengths: torch.Tensor

    @classmethod
    def from_sorted_sids(cls, codes: torch.Tensor) -> PackedCandidatePoolTrie:
        """Build for (batch, pool_width, 4), with any padding sorted at the end."""
        codes = codes.transpose(1, 2)
        b, _, width = codes.shape
        first = F.pad((codes[..., 1:] != codes[..., :-1]).cumsum(dim=1).bool(), (1, 0), value=True)
        columns = torch.arange(width, device=codes.device)
        boundaries = torch.where(first[..., 1:], columns[1:], width)
        end = F.pad(boundaries.flip(-1).cummin(-1).values.flip(-1), (0, 1), value=width)
        root = columns.expand(b, 1, width) == 0
        parent = torch.cat((root, first[:, :-1]), dim=1).cumsum(-1) - 1
        lengths = torch.zeros_like(parent).scatter_add_(-1, parent, torch.ones_like(parent))
        return cls(first, end, parent, lengths)

    def leaf_log_probs(self, edge_logits: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        """Sum masked sibling log-softmax values along each active leaf's path."""
        scan = F.pad(active.cumsum(-1), (1, 0)).unsqueeze(1).expand(-1, 4, -1)
        live = self.first & (scan.gather(-1, self.end) > scan[..., :-1])
        logits = edge_logits.float()
        peak = torch.segment_reduce(
            logits.masked_fill(~live, -torch.inf), "max", lengths=self.lengths,
            axis=-1, unsafe=True,
        ).gather(-1, self.parent)
        centered = logits - peak.masked_fill(peak == -torch.inf, 0)
        mass = centered.masked_fill(~live, -torch.inf).exp()
        denom = torch.segment_reduce(mass, "sum", lengths=self.lengths, axis=-1, unsafe=True)
        log_z = denom.clamp_min(1).log().gather(-1, self.parent)
        return (centered - log_z).sum(dim=1).masked_fill(~active, -torch.inf)


def build_token_trie_from_ids(token_sequences: list[list[int]]) -> dict:
    """Build nested token-ID dictionaries with a None key marking a complete item."""
    trie: dict = {}
    for sequence in token_sequences:
        if not len(sequence):
            raise ValueError("item token sequences must be nonempty")
        node = trie
        for token in sequence:
            token = index(token)
            if token < 0:
                raise ValueError("token IDs must be nonnegative")
            node = node.setdefault(token, {})
        node[None] = {}
    return trie


class PoolTrieLogitsProcessor:
    """HF LogitsProcessor-compatible callable for distinct, complete pool items.

    Pass one trie for all rows or one trie per logical input (HF groups beams
    and expanded samples consecutively). `prompt_length` is the padded input
    width, or widths per logical input, before generation. Items are
    concatenated unless `separator_token_ids` is set. Set min_items=max_items
    to enforce an exact length and allow EOS only after that many items.
    """

    def __init__(
        self,
        trie: dict | Sequence[dict],
        prompt_length: int | Sequence[int],
        eos_token_id: int | Sequence[int],
        *,
        min_items: int = 1,
        max_items: int | None = None,
        separator_token_ids: Sequence[int] = (),
        pad_token_id: int | None = None,
    ) -> None:
        self.tries = [trie] if isinstance(trie, dict) else list(trie)
        self.prompt_lengths = [prompt_length] if isinstance(prompt_length, int) else list(prompt_length)
        self.eos = {eos_token_id} if isinstance(eos_token_id, int) else set(eos_token_id)
        self.sep = tuple(separator_token_ids)
        self.finished_ids = self.eos | ({pad_token_id} if pad_token_id is not None else set())
        self.min_items = min_items
        self.max_items = max_items
        if (
            not self.tries or not self.prompt_lengths or min(self.prompt_lengths) < 0
            or not self.eos or min(self.finished_ids | set(self.sep)) < 0
            or set(self.sep) & self.eos
            or min_items < 0 or (max_items is not None and max_items < min_items)
        ):
            raise ValueError("invalid trie, prompt widths, token IDs or item-count bounds")

        def check(node: dict) -> int:
            leaves = int(None in node)
            for token, child in node.items():
                if token is not None:
                    if token in self.eos:
                        raise ValueError("item sequences must not contain EOS")
                    leaves += check(child)
            return leaves

        for root in self.tries:
            if check(root) < min_items:
                raise ValueError("token trie contains fewer than min_items distinct sequences")

    def _allowed(self, root: dict, suffix: tuple[int, ...]) -> set[int]:
        allowed: set[int] = set()
        visited: set[tuple[int, frozenset[tuple[int, ...]]]] = set()
        size = len(suffix)

        def unused(node: dict, path: tuple[int, ...], used: frozenset) -> bool:
            return (None in node and path not in used) or any(
                unused(child, (*path, token), used)
                for token, child in node.items() if token is not None
            )

        # Multiple parses are possible when one item's tokens prefix another's.
        # Keep the union of legal continuations over all valid segmentations.
        def visit(pos: int, used: frozenset[tuple[int, ...]]) -> None:
            state = (pos, used)
            if state in visited:
                return
            visited.add(state)
            if len(used) >= self.min_items:
                if pos == size:
                    allowed.update(self.eos)
                elif suffix[pos] in self.eos and all(t in self.finished_ids for t in suffix[pos:]):
                    allowed.update(self.finished_ids)
                    return
            if self.max_items is not None and len(used) >= self.max_items:
                return
            if used and self.sep:
                for token in self.sep:
                    if pos == size:
                        if unused(root, (), used):
                            allowed.add(token)
                        return
                    if suffix[pos] != token:
                        return
                    pos += 1
            node = root
            start = pos
            while pos < size:
                child = node.get(suffix[pos])
                if child is None:
                    return
                node = child
                pos += 1
                if None in node:
                    path = suffix[start:pos]
                    if path not in used:
                        visit(pos, used | {path})
            path = suffix[start:pos]
            allowed.update(
                token for token, child in node.items() if token is not None
                and unused(child, (*path, token), used)
            )

        visit(0, frozenset())
        return allowed

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        rows = scores.shape[0]
        inputs = max(len(self.tries), len(self.prompt_lengths))
        if (
            input_ids.shape[0] != rows or rows % inputs
            or len(self.tries) not in (1, inputs) or len(self.prompt_lengths) not in (1, inputs)
            or max(self.prompt_lengths) > input_ids.shape[1]
        ):
            raise ValueError("logits rows, padded prompt lengths and pool tries do not align")
        suffixes = input_ids[:, min(self.prompt_lengths):].tolist()
        row_ids: list[int] = []
        token_ids: list[int] = []
        for row, suffix in enumerate(suffixes):
            logical = row // (rows // inputs)
            trie = self.tries[0 if len(self.tries) == 1 else logical]
            width = self.prompt_lengths[0 if len(self.prompt_lengths) == 1 else logical]
            allowed = sorted(self._allowed(trie, tuple(suffix[width - min(self.prompt_lengths):])))
            if not allowed:
                raise ValueError(f"row {row}: generated prefix has no valid pool continuation")
            if allowed[-1] >= scores.shape[1]:
                raise ValueError(f"row {row}: trie token ID exceeds the model vocabulary")
            row_ids.extend([row] * len(allowed))
            token_ids.extend(allowed)
        result = torch.full_like(scores, -torch.inf)
        indices = (torch.tensor(row_ids, device=scores.device, dtype=torch.long),
                   torch.tensor(token_ids, device=scores.device, dtype=torch.long))
        result[indices] = scores[indices]
        return result
