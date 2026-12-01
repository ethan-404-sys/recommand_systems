# When Does Item Accuracy Fail the Basket?
### Generative Slate Recommendation for Basket Completion

Research codebase for the Information Systems Research (ISR) study investigating when item-level accuracy diverges from basket-level category coverage, what target structures drive the gap, and when conditional joint generation or LLM semantic knowledge pays off over set-aware re-ranking.

## Research Questions & Hypotheses

| Study | RQ / Hypothesis | Core Question | Manuscript Artifacts |
| :--- | :--- | :--- | :--- |
| **Theory & Sim** | Section 3 (Prop. 1 & 2) | Mutual exclusivity & conditional independence boundaries; Gaussian-copula simulation | Fig. 2, Appendix A |
| **Study 1** | RQ1 / **H1** (Misalignment) | Do Recall and CatCov rank the 18 methods differently on the same task and slates? Does this persist on new (non-repeat) targets and change deployment choice? | Table 5 (A/B), Table 6, Table 7, Fig. 4, Fig. 5, App. C.2 |
| **Study 2** | RQ2 / **H2** (Structure) | How do metric reversal ($Z_u$) and method gains ($\Delta\text{CatCov}$) vary with category concentration/dispersion, co-purchase dependence, and slot budget $K$? | Table 8 (A/B), Fig. 6, Fig. 7 |
| **Study 3 (Part 1)** | RQ3 / **H3** (Dependence & Generation) | Holding the predictor fixed, does joint predictive information improve coverage, and is direct generation an efficient substitute for joint re-ranking? | Table 9 (A/B), Fig. 8, Fig. 9 |
| **Study 3 (Part 2)** | RQ4 / **H4** (LLM Knowledge) | Where does semantic LLM knowledge add coverage beyond behavioral co-purchase (short histories, new/rare targets), and at what compute cost? | Table 10, Fig. 10, Fig. 11 |
| **Economic Value** | Section 8 | Revenue-weighted coverage (`RevCov@K`) and opportunity cost of forced promotional slots ($p \in \{0,1,2,3\}$) on *The Complete Journey* | Fig. 12, Online Appendix |
| **Robustness** | Section 9 | Additional masks, no-BCT retriever, $N=500$, sequential masking, department categories, uncalibrated probabilities, cross-dataset & contamination checks | Table 11 |

## Six-Level Method Ladder (18 Methods)

- **L0 (Popularity / Frequency)**: `Pop`, `GP-TopFreq`, `TIFU-KNN`
- **L1 (Independent Scorers)**: `SASRec`, `BCT` (Basket-Conditional Transformer)
- **L2 (Generic Diversification)**: `MMR`, `DPP` (greedy MAP)
- **L3 (Set-Aware Re-rankers)**: `Coverage-Greedy` (isotonic-calibrated BCT), `Pairwise-Greedy`, `Type-then-Item`
- **L4 (Conditional Joint Generators)**: `AR-Gen` (+ shared-predictor diagnostics: `AR-Static`, `AR-Marginal-TopK`, `AR-Marginal-Coverage`, `AR-Joint-Coverage`), `TIGER-Set`, `DMSG-H`, `DDBC-H`
- **L5 (LLM Generators)**: `LLM-Rerank` (zero-shot frontier API), `LLM-Cat->Item` (GrocLM-style), `LLM-SID-Gen` (8B LoRA + 4-token RQ semantic IDs), `LLM-SID-Gen+CovRL` (GRPO)

## Documentation & Handoff Guides

- **Research Guide — Basket Completion (Proposal A)**: [docs/research_guide.pdf](docs/research_guide.pdf) *(Note: illustrative `†` figures/tables are design placeholders, not empirical results)*
- **Research Proposal — Relational Misalignment (Proposal B)**: [docs/relational_misalignment_proposal.pdf](docs/relational_misalignment_proposal.pdf) & ISR Draft v0.6 [docs/relational_misalignment_manuscript.pdf](docs/relational_misalignment_manuscript.pdf)
- **Merged Research Abstract & 4 RQs Draft**: [docs/merged_rq_and_abstract_draft.md](docs/merged_rq_and_abstract_draft.md)
- **2026-11-30 Group Meeting Summary & Action Items**: [docs/meeting_2026-11-30_summary_and_tasks.md](docs/meeting_2026-11-30_summary_and_tasks.md)
- **Local Phase 1 Results & Findings**: [docs/phase1_local_results.md](docs/phase1_local_results.md)
- **Pre-Specified Contrasts & Decision Rules**: [manuscript/notes/pre_specification.md](manuscript/notes/pre_specification.md)

## Directory Overview

```text
Project/
├── docs/                   # Research guide PDF and Phase 1 local results summary
├── configs/                # Protocol, datasets, L0–L5 methods, and study experiment configs
├── data/                   # Raw datasets (gitignored), processed splits + summary JSONs, shared pools + ceilings
├── prompts/                # Versioned prompt templates for L5 LLM methods & memorization probes
├── scripts/                # Numbered end-to-end execution scripts (00 -> 07)
├── src/slate_basket/       # Core Python package (simulation, data, retrieval, calibration, models, eval, analysis, viz)
├── outputs/                # Stored tables/figures/diagnostics (tracked) + checkpoints/slates (gitignored)
├── manuscript/             # Pre-specification notes and synced manuscript tables/figures
└── tests/                  # Pre-analysis contract tests (Recall-HR identity, zero leakage, prefix monotonicity)
```

## Non-Negotiable Protocol Rules (Section 4.2 & 4.5)

1. **Zero Leakage**: Validation (second-to-last labeled order) and test (final labeled order) focal labels never enter global co-purchase statistics, retrievers, or calibrators. Tuning, calibration, and model selection use disjoint validation user subsets (`40% / 30% / 30%`).
2. **Three Holdout Regimes**: Every eligible focal order ($|B| \ge 4$) is evaluated under three deterministic masks:
   - `leave_one`: $m = 1$ (legacy single-item holdout)
   - `leave_multi_m3`: $m = 3$ (fixed multi-item holdout)
   - `half_basket_main`: fixed ratio $50\%$ ($m = \max(1, \lfloor |B| \times 0.5 \rfloor)$), plus 3 extra random seeds and sequential cart-tail masking.
3. **Stored-Slate Single Source of Truth**: Every method outputs one slate per `(user, mask, K)` stored under `outputs/slates/`. All metrics are computed strictly from stored slates.
4. **Mandatory Implementation Checks**: Run `pytest tests/` and `scripts/05_run_diagnostics.py` (Recall–HR identity check & prefix monotonicity) before any empirical analysis.
5. **Pre-Specified Contrasts & Decision Rules**: Fixed in `configs/protocol.yaml` and `manuscript/notes/pre_specification.md` prior to test-set evaluation (2,000 user-clustered paired bootstraps, 3 training seeds, Holm correction, $\pm 1$ pp CatCov TOST equivalence margin).
