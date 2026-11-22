"""Step 0: Run Section 3.2 Gaussian-copula Monte Carlo simulation and render Figure 2."""

from __future__ import annotations

from pathlib import Path
from slate_basket.simulation.gaussian_copula import plot_fig2_simulation, simulate_gaussian_copula_grid

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    df = simulate_gaussian_copula_grid(n_draws=40_000, k=5)
    csv_out = PROJECT_ROOT / "outputs" / "tables" / "fig2_simulation.csv"
    fig_out = PROJECT_ROOT / "outputs" / "figures" / "fig2_simulation.png"
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_out, index=False)
    plot_fig2_simulation(df, fig_out)
    print(df.to_string(index=False))
    print(f"\nSaved Figure 2 -> {fig_out}")


if __name__ == "__main__":
    main()
