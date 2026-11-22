# Phase 1 Local Development Results & Handoff Summary

> **Note**: [docs/research_guide.pdf](research_guide.pdf) is a research layout and argument guide (illustrative `†` numbers are placeholders, not empirical ground truth). All numbers below come from real local runs on downloaded public transaction datasets.

## 1. Completed Milestones (Local Mac Dev)

- **Repository & Environment**: Standardized `slate_basket` package, YAML protocol/dataset/method/experiment configs, prompt templates, and 8/8 passing unit & contract tests (`pytest -q tests`).
- **Updated Holdout Protocol**: Implemented three deterministic holdout regimes across all eligible focal orders ($|B| \ge 4$):
  1. `leave_one` ($m = 1$)
  2. `leave_multi_m3` ($m = 3$)
  3. `half_basket_main` (fixed ratio `50%`, $m = \max(1, \lfloor |B| \times 0.5 \rfloor)$), plus 3 extra random seeds (`101, 202, 303`) and sequential cart-tail masking on Instacart.
- **Section 3 Stylized Simulation**: Replicated the 40,000-draw Gaussian-copula simulation ($K = 5$) in `outputs/figures/fig2_simulation.png` and `outputs/tables/fig2_simulation.csv`.
- **Zero-Leakage Data Preparation**: Cleaned and verified both **Instacart** and **The Complete Journey** (`scripts/01_prepare_data.py`), enforcing strict temporal splits (`train` / `val` with disjoint `40% tuning / 30% calibration / 30% selection` user roles / `test`) and training-only co-purchase statistics.

## 2. Real Dataset Descriptive Statistics (Test Split)

| Dataset | Eligible Users | Train Orders | Holdout Regime | Median $|O|$ | Median $|T|$ | Median $|C(T)|$ | Share $|C(T)| \ge 3$ | Mixed Repeat+New |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **Instacart** *(134 aisles)* | 108,963 | 1,635,884 | `leave_one` | 9.0 | 1.0 | 1.0 | 0.0% | 0.0% |
| | 108,963 | 1,635,884 | `leave_multi_m3` | 7.0 | 3.0 | 3.0 | 78.8% | 54.8% |
| | 108,963 | 1,635,884 | `half_basket_main` | 5.0 | 5.0 | 4.0 | 79.2% | 68.1% |
| **Complete Journey** *(308 `COMMODITY_DESC`)* | 1,590 | 162,410 | `leave_one` | 10.0 | 1.0 | 1.0 | 0.0% | 0.0% |
| | 1,590 | 162,410 | `leave_multi_m3` | 8.0 | 3.0 | 3.0 | 81.1% | 60.5% |
| | 1,590 | 162,410 | `half_basket_main` | 6.0 | 5.0 | 5.0 | 75.0% | 74.0% |

## 3. Complete Journey Local Smoke-Test Results (All 1,590 Households, L0–L3, Seed 13)

- **Appendix C.1 Pre-Analysis Checks**: All 10 methods passed with `max_recall_hr_identity_err = 0.0`, `0` pool violations, `0` observed-item leaks, `0` duplicates, `0` prefix monotonicity violations (`outputs/metrics/diagnostics_complete_journey_main_N200_seed13.json`).
- **Calibration (Held-out `calibration` split, $n=82,000$ candidates)**: Isotonic regression reduced Brier score from `0.01609` to `0.01444`.
- **Test Performance ($N = 200$, $K = 10$)** (`outputs/tables/complete_journey/table5_complete_journey_*.csv`):

| Level | Method | `half_basket_main` Recall / CatCov | `leave_multi_m3` Recall / CatCov | `leave_one` HR@10 / nDCG@10 |
| :--- | :--- | :---: | :---: | :---: |
| L0 | `TIFU-KNN` | **0.1301** / **0.1434** | **0.1310** / **0.1400** | **0.1409** / **0.0804** |
| L1 | `SASRec` | 0.1267 / 0.1424 | 0.1180 / 0.1291 | 0.1327 / 0.0725 |
| L0 | `GP-TopFreq` | 0.1130 / 0.1260 | 0.1136 / 0.1211 | 0.1220 / 0.0695 |
| L2 | `DPP` *(via BCT)* | 0.0953 / 0.1072 | 0.0889 / 0.0957 | 0.1031 / 0.0481 |
| L2 | `MMR` *(via BCT)* | 0.0881 / 0.1000 | 0.0830 / 0.0882 | 0.0956 / 0.0443 |
| L3 | `Pairwise-Greedy` *(via BCT)* | 0.0701 / 0.0800 | 0.0629 / 0.0676 | 0.0686 / 0.0339 |
| L3 | `Type-then-Item` *(via BCT)* | 0.0655 / 0.0782 | 0.0589 / 0.0660 | 0.0799 / 0.0437 |
| L0 | `Pop` | 0.0535 / 0.0592 | 0.0488 / 0.0515 | 0.0585 / 0.0300 |
| L3 | `Coverage-Greedy` *(via BCT)* | 0.0408 / 0.0473 | 0.0356 / 0.0379 | 0.0409 / 0.0222 |
| L1 | `BCT` *(4-epoch CPU prototype)* | 0.0350 / 0.0404 | 0.0335 / 0.0356 | 0.0384 / 0.0183 |
| Ceiling | `Pool ceiling (N=200)` | 0.3950 / 0.4235 | 0.3925 / 0.4090 | 0.4069 / — |

- **Spearman Rank Alignment (Complete Journey, 10 methods)**: $\rho \approx 1.00$ across all 3 holdout regimes (95% bootstrap CI `[0.98, 1.00]`).

## 4. Key Engineering Findings From Local CPU Run

1. **`BCT` CPU underfitting bottleneck**: Under Mac CPU budget (4 epochs × 40k subsampled baskets on 92k SKU catalog), `BCT` severely underfit (`0.035`) and collapsed top-10 predictions onto near-duplicates (evidenced by `DPP`/`MMR` jumping ~3× to `0.095`/`0.088` using BCT's exact same scores).
2. **Next step on GPU server (8×A800)**: Train `BCT` and `SASRec` over full training baskets with proper convergence and validation early stopping, and evaluate on both **Instacart (108,963 users, 134 aisles)** and **Complete Journey** before drawing substantive RQ1 conclusions.
