# Datasets Directory Guide (Section 4.1, Table 2)

Raw data files are **not** committed to git. Place downloaded public datasets into the folders below before running `scripts/01_prepare_data.py`:

| Folder | Dataset | Expected Files / Notes |
| :--- | :--- | :--- |
| `data/raw/instacart/` | Instacart Online Grocery 2017 | `orders.csv`, `order_products__prior.csv`, `order_products__train.csv`, `products.csv`, `aisles.csv`, `departments.csv`. Use final order from `train` split as focal order (official `test` has no labels). |
| `data/raw/complete_journey/` | The Complete Journey (84.51°) | Full `transaction_data.csv`, `product.csv`, `causal_data.csv`, `coupon.csv`, `coupon_redempt.csv`, `hh_demographic.csv`. **Must** use full transaction table, not R-package sampled subset. |
| `data/raw/online_retail_ii/` | UCI Online Retail II | `online_retail_II.xlsx` or CSV export. Drop cancellations (`Invoice` starting with `"C"`), non-product lines, and missing `Customer ID`. |
| `data/raw/tafeng/` | Ta-Feng Grocery (Optional) | `ta_feng_all_months_merged.csv` (Taiwanese supermarket, 4 months, product subclass). |
| `data/raw/amazon_grocery/` | Amazon Reviews 2023 (Grocery & Gourmet Food) | Review JSONL/CSV + item metadata JSONL (Appendix future-interest coverage only). |

## Derived Subdirectories
- `data/processed/`: Leakage-free user histories (`H`), validation orders (with disjoint tuning/calibration/selection user IDs), focal test orders (`B`), fixed random & sequential `(O, T)` masks, and training-only statistics (item popularity, NPMI, clipped lift, triple support).
- `data/pools/`: Frozen shared candidate pools `A` (`N=200`, `N=500`, and `N=200` without BCT) + per-order pool ceilings.
- `data/semantic_ids/`: 4-token residual-quantized semantic IDs and candidate-pool trie artifacts for `TIGER-Set`, `LLM-SID-Gen`, and `LLM-Cat->Item`.
- `data/models/`: Pretrained external model weights used by the recommendation system experiments (e.g., 8B open-weight LLM backbone for L5 `LLM-SID-Gen` / `LLM-Cat->Item` / `LLM-SID-Gen+CovRL`, and text embedding encoder for semantic IDs / Online Retail II pseudo-categories). Gitignored.
