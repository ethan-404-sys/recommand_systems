# Pre-Specification & Decision Rules (Sections 4.5 & 7.4)

> **Status**: Frozen prior to any test-set evaluation. Referred to as *pre-specified* in the manuscript (and *pre-registered* only if formally filed).

## 1. Pre-Specified Contrasts
1. **Study 1 (H1)**: Spearman rank correlation between `Recall@10` and `CatCov@10` across all 18 methods (and 17 methods excluding `Pop`), plus validation-to-test model selection contrast (Table 7).
2. **Study 2 (H2)**: Three focal method pairs for metric reversal ($Z_u$) and paired CatCov gains:
   - `BCT` vs. `Coverage-Greedy`
   - `BCT` vs. `AR-Gen`
   - `Coverage-Greedy` vs. `AR-Gen`
3. **Study 3 (H3)**: Shared-predictor contrasts on the 5,000 pre-selected orders (256 samples):
   - `AR-Static - BCT` (predictor difference, same static rule)
   - `AR-Gen - AR-Static` (same predictor, stepwise conditioning)
   - `AR-Marginal-Coverage - AR-Marginal-TopK` (same marginals, coverage rule)
   - `AR-Joint-Coverage - AR-Marginal-Coverage` (same predictor, joint vs. marginal)
   - `AR-Gen - AR-Joint-Coverage` (direct generation vs. joint re-ranking with same predictor)
4. **Smallest Effect Size of Interest (SESOI)**: $\pm 1.0$ percentage point of `CatCov@10` for Two One-Sided Tests (TOST) equivalence.

## 2. Inference Rules
- **User-clustered paired bootstrap**: 2,000 resamples over users. Repeated observations of the same user (extra masks, multiple $K$, method pairs) are clustered by user.
- **Seed variation**: 3 training seeds reported separately from user sampling uncertainty.
- **Multiple testing**: Holm correction within each pre-specified family. No method or stratum may be dropped after observing test results.

## 3. Study 3 Decision Rules (Section 7.4)
1. **Stable differences**: If `AR-Gen` stably differs from re-rankers, report effect sizes, CIs, resource frontiers, and dependence strata.
2. **Joint re-ranking removes the gap**: If `AR-Gen - AR-Joint-Coverage` falls within $\pm 1$ pp TOST margin, conclude that *joint predictive information* drives the value and direct generation is an efficient vehicle for it.
3. **Controls remove the gap**: If the gap vanishes once training and marginal predictions are fixed, attribute original gains to the predictor.
4. **Equivalence**: Claim practical equivalence *only* when TOST succeeds; report wide intervals as inconclusive, never "no effect".
