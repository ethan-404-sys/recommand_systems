"""Generate RQ1 manuscript figures (Figure 4 rank bump chart, Figure 5 equal-hits coverage)."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

from slate_basket.visualization.style import LEVEL_COLORS, apply_isr_style


def plot_fig4_rank_bump(
    table5_csv: Path,
    summary_json: Path,
    mask_id: str,
    out_path: Path,
    title_prefix: str = "",
) -> None:
    """Plot Figure 4: Rank by Recall@10 vs. Rank by CatCov@10 on the same task and slates."""
    apply_isr_style()
    tbl = pd.read_csv(table5_csv)
    tbl = tbl[tbl["level"] != "Ceiling"].copy()
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    sp = summary["regimes"][mask_id]["spearman_all"]

    tbl["rank_rec"] = tbl["recall"].rank(ascending=False, method="first")
    tbl["rank_cov"] = tbl["catcov"].rank(ascending=False, method="first")
    n_m = len(tbl)

    fig, ax = plt.subplots(figsize=(7.2, max(4.2, 0.45 * n_m)))
    for row in tbl.itertuples(index=False):
        color = LEVEL_COLORS.get(row.level, "#333333")
        is_focal = row.method in {"BCT", "Coverage-Greedy", "Pairwise-Greedy", "AR-Gen", "LLM-SID-Gen"}
        lw = 2.4 if is_focal else 1.2
        alpha = 0.95 if is_focal else 0.55
        weight = "bold" if is_focal else "normal"

        ax.plot([0, 1], [row.rank_rec, row.rank_cov], color=color, lw=lw, alpha=alpha, marker="o", ms=5)
        ax.text(-0.04, row.rank_rec, f"{row.method} ({row.recall:.3f})", ha="right", va="center", fontsize=8.5, fontweight=weight)
        ax.text(1.04, row.rank_cov, f"({row.catcov:.3f}) {row.method}", ha="left", va="center", fontsize=8.5, fontweight=weight)

    ax.invert_yaxis()
    ax.set_xlim(-0.55, 1.55)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Rank by Recall@10", "Rank by CatCov@10"], fontweight="bold")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_title(
        f"{title_prefix}Same task, same slates ({mask_id})\n"
        f"Spearman ρ = {sp['spearman_rho']:.2f}, 95% CI [{sp['ci_low']:.2f}, {sp['ci_high']:.2f}] (n={n_m} methods)"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig5_equal_hits(equal_hits_csv: Path, out_path: Path, title_prefix: str = "") -> None:
    """Plot Figure 5(b): Paired Δ covered categories at equal hits within the same order."""
    if not equal_hits_csv.exists():
        return
    apply_isr_style()
    df = pd.read_csv(equal_hits_csv)
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    colors = {"Coverage-Greedy - BCT": "#2ca02c", "Pairwise-Greedy - BCT": "#1b7837"}
    for pair, grp in df.groupby("pair"):
        yerr_lo = grp["mean"] - grp["ci_low"]
        yerr_hi = grp["ci_high"] - grp["mean"]
        ax.errorbar(
            grp["hits"],
            grp["mean"],
            yerr=[yerr_lo, yerr_hi],
            label=pair,
            color=colors.get(pair, "#2ca02c"),
            marker="o",
            capsize=3.5,
            lw=1.8,
        )
    ax.axhline(0.0, color="#999999", ls="--", lw=0.9)
    ax.set_xlabel("Hits@10 (equal for both methods in the same order)")
    ax.set_ylabel("Δ Covered target categories (95% CI)")
    ax.set_title(f"{title_prefix}Same hits, different category coverage (paired within order)")
    ax.legend(frameon=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
