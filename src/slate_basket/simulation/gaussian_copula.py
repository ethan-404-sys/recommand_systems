"""Section 3.2 stylized Gaussian-copula Monte Carlo simulation (40,000 draws, K=5; Figure 2)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib.pyplot as plt

from slate_basket.visualization.style import apply_isr_style


def simulate_gaussian_copula_grid(
    rhos: tuple[float, ...] = (0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90),
    n_categories_list: tuple[int, ...] = (3, 5, 8),
    n_draws: int = 40_000,
    k: int = 5,
    n_anchor_items: int = 6,
    p_anchor: float = 0.30,
    n_other_items_per_cat: int = 3,
    p_other: float = 0.18,
    seed: int = 2026,
) -> pd.DataFrame:
    """Reproduce the exact Section 3.2 stylized DGP (Figure 2).

    - One anchor category with 6 items, marginal prob 0.30, correlated via Gaussian copula with latent corr rho.
    - Each of the remaining (C - 1) categories has 3 independent items, marginal prob 0.18.
    - Slate budget K = 5:
      - Top-K picks 5 items from the anchor category (since 0.30 > 0.18).
      - Coverage-greedy iteratively picks the candidate maximizing simulated expected CatCov.
    """
    rng = np.random.default_rng(seed)
    z_anchor_thr = float(norm.ppf(1.0 - p_anchor))
    rows: list[dict] = []

    for n_cats in n_categories_list:
        n_other_cats = n_cats - 1
        n_items = n_anchor_items + n_other_cats * n_other_items_per_cat
        item_cats = np.empty(n_items, dtype=np.int32)
        item_cats[:n_anchor_items] = 0
        for c in range(1, n_cats):
            s = n_anchor_items + (c - 1) * n_other_items_per_cat
            item_cats[s : s + n_other_items_per_cat] = c

        # Pre-draw independent non-anchor purchase indicators (shared across rho for variance reduction)
        other_hits = rng.random((n_draws, n_other_cats * n_other_items_per_cat)) < p_other

        for rho in rhos:
            # Equicorrelated Gaussian copula for anchor items: Z_i = sqrt(rho)*G + sqrt(1-rho)*E_i
            g = rng.standard_normal((n_draws, 1))
            e = rng.standard_normal((n_draws, n_anchor_items))
            z = np.sqrt(rho) * g + np.sqrt(1.0 - rho) * e
            anchor_hits = z > z_anchor_thr

            hits = np.concatenate([anchor_hits, other_hits], axis=1)  # (n_draws, n_items)

            # Compute |C(T)| per draw (conditional on |C(T)| > 0)
            cat_present = np.zeros((n_draws, n_cats), dtype=bool)
            for c in range(n_cats):
                cat_present[:, c] = hits[:, item_cats == c].any(axis=1)
            n_tgt_cats = cat_present.sum(axis=1)
            valid = n_tgt_cats > 0
            hits_v = hits[valid]
            denom = n_tgt_cats[valid].astype(np.float64)

            # Top-K slate: first K anchor items [0, 1, 2, 3, 4]
            topk_cov = hits_v[:, :k].any(axis=1).astype(np.float64) / denom
            topk_catcov = float(topk_cov.mean())

            # Greedy rule maximizing simulated expected CatCov
            selected: list[int] = []
            avail = np.ones(n_items, dtype=bool)
            covered_cats = np.zeros((hits_v.shape[0], n_cats), dtype=bool)
            for _ in range(k):
                best_item = -1
                best_val = -1.0
                for it in range(n_items):
                    if not avail[it]:
                        continue
                    c = item_cats[it]
                    newly_cov = hits_v[:, it] & (~covered_cats[:, c])
                    val = float((newly_cov / denom).mean())
                    if val > best_val:
                        best_val = val
                        best_item = it
                selected.append(best_item)
                avail[best_item] = False
                c_best = item_cats[best_item]
                covered_cats[:, c_best] |= hits_v[:, best_item]

            greedy_catcov = float((covered_cats.sum(axis=1) / denom).mean())
            rows.append(
                {
                    "n_categories": n_cats,
                    "rho": rho,
                    "topk_catcov": topk_catcov,
                    "greedy_catcov": greedy_catcov,
                    "catcov_gap": greedy_catcov - topk_catcov,
                }
            )

    return pd.DataFrame(rows)


def plot_fig2_simulation(df: pd.DataFrame, out_path: Path) -> None:
    apply_isr_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    styles = {3: "-", 5: "--", 8: ":"}

    for n_cats, grp in df.groupby("n_categories"):
        ls = styles.get(int(n_cats), "-")
        ax1.plot(grp["rho"], grp["topk_catcov"], color="#1f77b4", ls=ls, lw=1.8, label=f"Top-K, {n_cats} cats")
        ax1.plot(grp["rho"], grp["greedy_catcov"], color="#2ca02c", ls=ls, lw=1.8, label=f"Coverage-greedy, {n_cats} cats")
        ax2.plot(grp["rho"], grp["catcov_gap"], color="#222222", ls=ls, lw=1.8, label=f"{n_cats} target categories")

    ax1.set_title("(a) Coverage of two slate rules")
    ax1.set_xlabel("Latent correlation ρ among anchor-item purchases")
    ax1.set_ylabel("Expected CatCov")
    ax1.legend(fontsize=7.5, frameon=False, ncol=1)

    ax2.set_title("(b) Gap grows with within-category co-occurrence")
    ax2.set_xlabel("Latent correlation ρ among anchor-item purchases")
    ax2.set_ylabel("CatCov gap (greedy − top-K)")
    ax2.legend(fontsize=8.5, frameon=False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
