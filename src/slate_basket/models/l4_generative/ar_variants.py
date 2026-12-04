"""Step 9 ablations of the frozen AR-Gen architecture and constrained decoder."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from slate_basket.models.l4_generative.ar_gen import (
    ARGenConfig, ARGenModule, ARGenRecommender, _pad_rows,
)

VARIANTS = {
    "ar_cat": "AR-Cat", "ar_no_o": "AR-noO", "ar_no_h": "AR-noH", "ar_fixed": "AR-fixed",
}


@dataclass(frozen=True)
class CategoryFallback:
    slot: int
    predicted_category: int
    chosen_item: int
    reason: str = "predicted_category_exhausted"


class ARVariant(ARGenRecommender):
    """Item ablations retain AR-Gen's exact vocabulary and all model weights' shapes.

    AR-Cat retains item tokens in H/O. A disjoint category vocabulary is used
    in the generated segment and tied output head (plus EOS, never PAD).
    Categories can repeat: distinct items in the same category occupy distinct
    slots, including if that category is represented in O.
    """

    def __init__(
        self, n_items: int, variant: str, config: ARGenConfig | None = None,
        device: str | None = None, item_to_category: Mapping[int, int] | None = None,
    ) -> None:
        if n_items < 1 or variant not in VARIANTS:
            raise ValueError("invalid catalog size or AR variant")
        self.variant, self.name = variant, VARIANTS[variant]
        self.categories: tuple[int, ...] = ()
        cat_indices: list[int] = []
        if variant == "ar_cat":
            if item_to_category is None or set(item_to_category) != set(range(n_items)):
                raise ValueError("AR-Cat requires one category per catalog item")
            self.categories = tuple(sorted({int(c) for c in item_to_category.values()}))
            index = {cat: i for i, cat in enumerate(self.categories)}
            cat_indices = [index[item_to_category[item]] for item in range(n_items)]
        super().__init__(n_items + len(self.categories), config, device)
        self.n_items = n_items  # Pool IDs and H/O are still catalog items.
        self._item_categories = cat_indices
        self._category_tensor = torch.tensor(cat_indices, dtype=torch.long, device=self.device)

    @staticmethod
    def fixed_prefix(prefix, remaining, eos):
        """Canonical teacher-forced single-next-item order after the original random H/O mask."""
        order = sorted([*prefix, *(item for item in remaining if item != eos)])
        step = len(prefix)
        return order[:step], ([order[step]] if step < len(order) else [eos])

    def _context(self, histories, observed):
        if self.variant == "ar_no_o":
            observed = [()] * len(observed)
        if self.variant == "ar_no_h":
            histories = [{}] * len(histories)
        return super()._context(histories, observed)

    def _pool_parameters(self, ids, histories):
        if self.categories:
            raise ValueError("AR-Cat uses decode_categories, not the item-level AR decoder")
        if self.variant == "ar_no_h":
            histories = [{}] * len(histories)
        return super()._pool_parameters(ids, histories)

    def _category_bias(self, hist_ids, hist_counts):
        # Preserve the repeat mechanism in the category output space: frequency
        # is the sum over retained history items in each category.
        counts = hist_counts.new_zeros((len(hist_ids), len(self.categories)))
        indices = self._category_tensor[hist_ids.clamp(max=self.n_items - 1)]
        counts.scatter_add_(1, indices, hist_counts)
        ids = torch.arange(self.n_items, self.eos_id, device=self.device)[None, :]
        bonus = self.model.history_residual(ids, counts)
        return F.pad(bonus, (0, 1)) + self.model.output_bias[self.n_items:]

    def _prefix_loss(self, histories, observed, prefixes, positives):
        if self.variant == "ar_fixed":
            pairs = [self.fixed_prefix(p, t, self.eos_id) for p, t in zip(prefixes, positives, strict=True)]
            prefixes, positives = zip(*pairs, strict=True)
        if self.variant == "ar_no_o":
            observed = [()] * len(observed)
        if self.variant == "ar_no_h":
            histories = [{}] * len(histories)
        if not self.categories:
            return super()._prefix_loss(histories, observed, prefixes, positives)

        def cat_token(item):
            return self.eos_id if item == self.eos_id else self.n_items + self._item_categories[item]

        prefix = _pad_rows([[cat_token(i) for i in p] for p in prefixes], self.pad_id).to(self.device)
        labels = _pad_rows([[cat_token(i) - self.n_items for i in t] for t in positives],
                           len(self.categories) + 1).to(self.device)
        prepared = [self._prepare_history(h, max(self.cfg.max_hist_res, self.cfg.max_hist + len(o)))
                    if isinstance(h, Mapping) else h for h, o in zip(histories, observed, strict=True)]
        base = self._context(prepared, observed)
        hist_ids, hist_counts = self._residual_tensors(prepared)
        with self._amp():
            ctx = self.model.encode_prefix(base, prefix)
            weights = self.model.item_emb.weight[self.n_items:self.eos_id + 1]
            logits = F.linear(ctx, weights).float() + self._category_bias(hist_ids, hist_counts)
        valid = labels <= len(self.categories)
        positive = logits.gather(1, labels.clamp(max=len(self.categories))).masked_fill(~valid, 0.0)
        return (logits.logsumexp(dim=1) - positive.sum(dim=1) / valid.sum(dim=1)).mean()

    def fit(self, train_data, val_data=None, seed=13, *, val_role="tuning"):
        if val_data is None or val_role != "tuning":
            raise ValueError("Step 9 training requires val_role == 'tuning' and tuning data")
        if not self.categories:
            # Reuse the base training loop/RNG exactly for the item variants.
            return super().fit(train_data, val_data, seed, val_role=val_role)
        self._fit_categories(train_data, val_data, seed)

    def _tuning_loss(self, val_data):
        loss = super()._tuning_loss(val_data)
        if not math.isfinite(loss):
            raise ValueError(f"{self.name} produced a nonfinite tuning loss")
        return loss

    def _fit_categories(self, train_data, val_data, seed):
        """AR-Gen's training loop with a different target alphabet; masks stay item-level."""
        cfg = self.cfg
        h, o, t = val_data
        if not len(o) or len(h) != len(o) or len(t) != len(o):
            raise ValueError("unaligned or empty tuning data")
        if any(not targets.isdisjoint(obs) or any(not 0 <= i < self.n_items for i in (*obs, *targets))
               for obs, targets in zip(o, t, strict=True)):
            raise ValueError("invalid tuning mask")
        baskets = [np.asarray(list(dict.fromkeys(b)), dtype=np.int64) for _, b in train_data]
        if not baskets or min(cfg.batch_size, cfg.epochs, cfg.patience) < 1:
            raise ValueError("empty data or invalid training budget")
        if any(len(b) and (b.min() < 0 or b.max() >= self.n_items) for b in baskets):
            raise ValueError("invalid training item")

        def prepare(hist, basket):
            return self._prepare_history(hist, max(cfg.max_hist_res, cfg.max_hist + len(basket)))

        val = ([prepare(row, obs) for row, obs in zip(h, o, strict=True)], o, t)
        histories = [prepare(hist, b) for (hist, _), b in zip(train_data, baskets, strict=True)]
        self.seed = seed
        torch.manual_seed(seed)
        self.model = ARGenModule(self.eos_id, cfg).to(self.device)
        rng = np.random.default_rng(seed)
        n = len(baskets)
        count = min(n, cfg.max_train_samples_per_epoch) if cfg.max_train_samples_per_epoch > 0 else n
        opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=math.ceil(count / cfg.batch_size) * cfg.epochs, eta_min=0.05 * cfg.lr,
        )
        best, stale, state = float("inf"), 0, None
        for epoch in range(1, cfg.epochs + 1):
            self.model.train()
            indices = rng.permutation(n) if count == n else rng.choice(n, count, replace=False)
            total = torch.zeros((), device=self.device)
            for start in range(0, count, cfg.batch_size):
                hs, observed, prefixes, labels = [], [], [], []
                for i in indices[start:start + cfg.batch_size]:
                    basket = rng.permutation(baskets[i]).tolist()
                    m = int(rng.integers(1, len(basket))) if len(basket) >= 2 else len(basket)
                    s = int(rng.integers(m + 1))
                    hs.append(histories[i])
                    observed.append(basket[m:])
                    prefixes.append(basket[:s])
                    labels.append(basket[s:m] or [self.eos_id])
                opt.zero_grad(set_to_none=True)
                loss = self._prefix_loss(hs, observed, prefixes, labels)
                loss = loss + cfg.hist_weight_decay * (
                    self.model.hist_logfreq_weight.square() + self.model.hist_present_weight.square()
                )
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                schedule.step()
                total += loss.detach() * len(hs)
            loss_val = self._tuning_loss(val)
            print(f"  [{self.name} seed={seed}] epoch {epoch}/{cfg.epochs} | "
                  f"loss={total.item()/count:.4f} | val_tuning_NLL={loss_val:.4f}", flush=True)
            if loss_val < best - 1e-4:
                best, stale = loss_val, 0
                state = {k: v.detach().to("cpu", copy=True) for k, v in self.model.state_dict().items()}
            else:
                stale += 1
            if stale >= cfg.patience:
                break
        if state is None:
            raise ValueError("AR-Cat did not produce a finite tuning checkpoint")
        self.model.load_state_dict(state)
        self.model.eval()

    @torch.no_grad()
    def decode_categories(
        self, history, observed, pool: Sequence[int], bct_scores: Sequence[float], k: int = 10,
    ) -> tuple[list[int], list[CategoryFallback]]:
        if not self.categories or k < 0 or len(bct_scores) != len(pool) or not np.isfinite(bct_scores).all():
            raise ValueError("AR-Cat requires aligned finite BCT scores and a nonnegative k")
        self.model.eval()
        ids = self._pool_ids([observed], [pool], min_items=k)[0].tolist()
        legal_rank = [i for i in sorted(range(len(pool)), key=lambda i: -bct_scores[i]) if ids[i] != self.pad_id]
        if k == 0:
            return [], []
        available_categories = {self._item_categories[ids[i]] for i in legal_rank}
        # Learn the category sequence from H/O and the category prefix, not from
        # BCT's realization of those categories or availability in this pool.
        embeddings = self.model.item_emb.weight[self.n_items:self.eos_id][None, ...]
        hist = self._prepare_history(history, self.cfg.max_hist_res)
        bias = self._category_bias(*self._residual_tensors([hist]))[:, :-1]
        base = self._context([history], [observed])
        prefix = self._category_tensor.new_empty((1, 1, 0))
        for _ in range(k):
            col = self._pool_logits(base, prefix, embeddings, bias).argmax(-1)
            prefix = torch.cat((prefix, (col + self.n_items).unsqueeze(-1)), dim=-1)

        slate, audit, picked = [], [], set()
        for slot, token in enumerate(prefix[0, 0].tolist(), 1):
            cat = token - self.n_items
            available = [ids[i] for i in legal_rank if ids[i] not in picked]
            choice = next((i for i in available if self._item_categories[i] == cat), None)
            if choice is None:
                choice = available[0]
                reason = ("predicted_category_exhausted" if cat in available_categories
                          else "predicted_category_absent_from_legal_pool")
                audit.append(CategoryFallback(slot, self.categories[cat], choice, reason))
            slate.append(choice)
            picked.add(choice)
        return slate, audit

    def save(self, path: Path) -> None:
        if path.parent.name != "step9" or path.name != f"{self.variant}_seed{self.seed}.pt":
            raise ValueError("variant checkpoint must use its own step9 path")
        path.parent.mkdir(parents=True, exist_ok=True)
        stage = path.with_suffix(f".{os.getpid()}.tmp")
        torch.save({"variant": self.variant, "n_items": self.n_items, "cfg": asdict(self.cfg),
                    "seed": self.seed, "item_categories": self._item_categories,
                    "categories": self.categories, "state_dict": self.model.state_dict()}, stage)
        stage.replace(path)

    @classmethod
    def load(cls, path: Path, device: str | None = None) -> ARVariant:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        mapping = {i: ckpt["categories"][c] for i, c in enumerate(ckpt["item_categories"])}
        rec = cls(ckpt["n_items"], ckpt["variant"], ARGenConfig(**ckpt["cfg"]), device, mapping)
        rec.seed = ckpt["seed"]
        rec.model.load_state_dict(ckpt["state_dict"])
        rec.model.eval()
        return rec


@torch.no_grad()
def constrained_decode(
    rec: ARGenRecommender, history, observed, pool, item_to_category, *,
    k: int = 10, beam: int = 1, alpha: float = 0.0, omit_observed: bool = False,
) -> list[int]:
    """Use frozen decode at alpha=0, otherwise add a bonus for slate-new categories.

    O is removed from the legal pool even when withheld from the encoder. The
    coverage bonus concerns the generated slate, not the categories in O.
    """
    if k < 0 or beam not in (1, 2, 4) or not math.isfinite(alpha) or alpha < 0 or (alpha and beam != 1):
        raise ValueError("expected k>=0, beam in {1,2,4}, and alpha>=0 (positive only for beam=1)")
    if omit_observed:
        illegal = set(observed)
        pool = [i for i in pool if i not in illegal]
        observed = ()
    if not alpha:
        return rec.generate_slates_batch([history], [observed], [pool], k=k, beam_width=beam, batch_size=1)[0][0]
    rec.model.eval()
    cols = rec._pool_ids([observed], [pool], min_items=k)
    cat_values = [item_to_category[i] if i != rec.pad_id else None for i in cols[0].tolist()]
    cats = {c: j for j, c in enumerate(dict.fromkeys(cat_values))}
    ids, emb, bias = rec._pool_parameters(cols, [history])
    category = ids.new_tensor([cats[c] for c in cat_values])
    covered = torch.zeros(len(cats), device=rec.device, dtype=torch.bool)
    blocked = (ids == rec.pad_id).unsqueeze(1)
    prefix = ids.new_empty((1, 1, 0))
    base = rec._context([history], [observed])
    for _ in range(k):
        logits = rec._pool_logits(base, prefix, emb, bias).masked_fill_(blocked, -torch.inf)
        score = logits.log_softmax(dim=-1) + alpha * (~covered[category])
        col = score.argmax(dim=-1)
        prefix = torch.cat((prefix, ids.gather(1, col).unsqueeze(-1)), dim=-1)
        blocked.scatter_(2, col.unsqueeze(-1), True)
        covered.scatter_(0, category.gather(0, col.flatten()), True)
    return prefix[0, 0].tolist()
