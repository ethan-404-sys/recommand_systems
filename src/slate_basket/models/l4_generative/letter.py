"""LETTER-TIGER: frozen collaborative teacher, learned SIDs, then ranking-guided T5."""

import math

import torch

from slate_basket.models.l4_generative.tiger import OriginalTIGERRecommender
from slate_basket.models.tokenizers.letter_tokenizer import LETTERConfig, LETTERTokenizer


def select_letter_regularization(tuning_events, weight_grid, fit_candidate, measure_candidate):
    """Fit on the caller's fixed train data; select by distinct val/tuning users only."""
    events = tuple(tuning_events)
    if (not events or any(e.split != "val" or e.val_role != "tuning" for e in events)
            or len({e.user_id for e in events}) != len(events)):
        raise ValueError("LETTER weight selection requires distinct val/tuning users")
    grid = [tuple(float(w) for w in pair) for pair in weight_grid]
    if not grid or any(len(p) != 2 or any(not math.isfinite(w) or w < 0 for w in p) for p in grid):
        raise ValueError("LETTER weight grid must contain finite nonnegative (cf_weight, div_weight) pairs")
    best, best_score, report = None, -math.inf, []
    for cf, div in grid:
        candidate = fit_candidate(cf, div)
        ndcg = float(measure_candidate(candidate, events))
        if not 0 <= ndcg <= 1:
            raise ValueError("Invalid LETTER tuning NDCG")
        report.append({"cf_weight": cf, "div_weight": div, "ndcg_at_k": ndcg})
        if ndcg > best_score:  # preregistered grid order resolves ties
            best, best_score = candidate, ndcg
    return best, report


class LETTERTIGERRecommender(OriginalTIGERRecommender):
    model_id = "letter_tiger_next"

    def __init__(self, *, tokenizer_config: LETTERConfig, ranking_temperature: float = 0.1, **kwargs):
        super().__init__(tokenizer_type="rq_vae", tokenizer_config=tokenizer_config, **kwargs)
        if not 0 < ranking_temperature < float("inf"):
            raise ValueError("LETTER ranking temperature must be finite and positive")
        self.token_temperature = ranking_temperature

    def _fit_tokenizer(self, features, train_rows, config, seed, *, teacher_embeddings):
        tokenizer = LETTERTokenizer(config).to(self.device)
        tokenizer._validate_teacher(teacher_embeddings, len(features))
        teacher = teacher_embeddings[torch.as_tensor(train_rows, device=teacher_embeddings.device)]
        history = self._fit_rqvae(tokenizer, features[train_rows], seed, teacher_embeddings=teacher)
        return tokenizer, history
