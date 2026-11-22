"""Publication-ready ISR figure styling and L0-L5 color palette."""

from __future__ import annotations

import matplotlib.pyplot as plt

LEVEL_COLORS = {
    "L0": "#7f8c8d",
    "L1": "#1f77b4",
    "L2": "#8c564b",
    "L3": "#2ca02c",
    "L4": "#d62728",
    "L5": "#9467bd",
}


def apply_isr_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 180,
            "savefig.bbox": "tight",
        }
    )
