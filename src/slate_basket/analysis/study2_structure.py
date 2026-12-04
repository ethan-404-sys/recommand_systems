"""Study 2 (Section 6): post-hoc target structure and stored-slate slot budgets."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.linalg import qr
from scipy.stats import t as student_t

from slate_basket.data.masking import _deterministic_seed, mask_single_order
from slate_basket.data.statistics import TrainingStatistics, build_user_item_history
from slate_basket.evaluation.inference import paired_user_bootstrap_ci
from slate_basket.evaluation.metrics import catcov_at_k, covered_categories_at_k, recall_at_k
from slate_basket.visualization.style import LEVEL_COLORS, apply_isr_style

FOCAL_PAIRS = (
    ("BCT", "Coverage-Greedy"),
    ("BCT", "AR-Gen"),
    ("Coverage-Greedy", "AR-Gen"),
)
ORDER_KEYS = ["split", "user_id", "order_id", "mask_id"]
POOL_KEYS = [*ORDER_KEYS, "pool_id"]
MAIN_MASK = "half_basket_main"
BUDGETS = (1, 5, 10, 20)
JOINT_BUDGET_METHODS = {"DMSG-H", "DDBC-H"}
METRICS = {
    "recall": "Recall",
    "catcov": "CatCov",
    "covered_categories": "CoveredCategories",
}
TRAIN_STANDARDIZED = ("obs_tgt_npmi", "within_cat_npmi", "cross_cat_npmi", "mean_target_pop")
CONTROLS = (
    "obs_tgt_npmi_std", "within_cat_npmi_std", "cross_cat_npmi_std",
    "mixed_repeat_new", "mean_target_pop_std", "candidate_reachability", "history_length",
)
TABLE_COLUMNS = [
    "panel", "pair", "term", "coef", "se", "ci_low", "ci_high",
    "n_obs", "n_users", "reversal_rate", "tie_rate", "mean_catcov_gain",
]
PAIR_COLORS = (LEVEL_COLORS["L3"], LEVEL_COLORS["L4"], "#555555")


def _training_npmi(stats: TrainingStatistics, pairs: np.ndarray) -> np.ndarray:
    """Vectorized NPMI using only stored training counts.

    An absent (including pruned) joint count with known marginals is treated as
    zero joint mass (NPMI = -1). Unseen marginals are undefined, coded neutral.
    """
    if len(pairs) == 0:
        return np.empty(0)
    left, right = pairs.T
    pi, pj = stats.item_prob[left], stats.item_prob[right]
    known = (pi > 0) & (pj > 0)
    joint = np.asarray(stats.cooc_matrix[left, right]).ravel() / stats.n_train_orders
    result = np.zeros(len(pairs))
    result[known & (joint == 0)] = -1.0
    result[known & (joint == 1)] = 1.0  # Perfect co-occurrence limit.
    positive = known & (joint > 0) & (joint < 1)
    log_joint = np.log(joint[positive])
    result[positive] = np.clip(
        (log_joint - np.log(pi[positive]) - np.log(pj[positive])) / -log_joint, -1, 1
    )
    return result


def _dependence_and_popularity(
    observed: Sequence[int],
    targets: Sequence[int],
    categories: Sequence[int],
    stats: TrainingStatistics,
) -> tuple[tuple[float, float, float, float], bool]:
    obs_pairs = [(o, t) for o in observed for t in targets]
    target_indices = list(combinations(range(len(targets)), 2))
    target_pairs = [(targets[i], targets[j]) for i, j in target_indices]
    within = np.array([categories[i] == categories[j] for i, j in target_indices], dtype=bool)
    values = _training_npmi(stats, np.asarray(obs_pairs + target_pairs, dtype=np.intp).reshape(-1, 2))
    obs_values, target_values = values[:len(obs_pairs)], values[len(obs_pairs):]
    return (
        (
            float(obs_values.mean()) if len(obs_values) else 0.0,
            float(target_values[within].mean()) if within.any() else 0.0,
            float(target_values[~within].mean()) if (~within).any() else 0.0,
            float(stats.item_prob[list(targets)].mean()),
        ),
        bool(within.any()),
    )


def _training_reference(
    orders_df: pd.DataFrame, item_to_cat: Mapping[int, int], stats: TrainingStatistics,
    max_train_ref_orders: int = 100_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit population moments on half-basket masks of eligible training baskets."""
    center = np.zeros(len(TRAIN_STANDARDIZED))
    m2 = np.zeros_like(center)
    n = 0
    reference: list[tuple[float, ...]] = []

    def accumulate() -> None:
        nonlocal n, center, m2
        if not reference:
            return
        values = np.asarray(reference)
        size = len(values)
        origin = values[0].copy()
        shifted = values - origin
        offset = shifted.mean(axis=0)
        difference = origin + offset - center
        m2 += np.square(shifted - offset).sum(axis=0) + difference**2 * (n * size / (n + size))
        center += difference * (size / (n + size))
        n += size
        reference.clear()

    train = orders_df.loc[
        orders_df["split"].eq("train"), ["user_id", "order_id", "items"]
    ]
    train = train.loc[train["items"].map(len).ge(4)]  # Same minimum as focal test orders.
    if len(train) > max_train_ref_orders:
        train = train.sort_values(["user_id", "order_id"])
        rng = np.random.default_rng(202605)
        positions = rng.choice(len(train), size=max_train_ref_orders, replace=False)
        train = train.iloc[np.sort(positions)]
    for user, order, items in train.itertuples(index=False, name=None):
        observed, targets = mask_single_order(
            items, mode="fixed_ratio", ratio=0.5, seed=_deterministic_seed(42, user, order, MAIN_MASK)
        )
        covariates, _ = _dependence_and_popularity(
            observed, targets, [item_to_cat[t] for t in targets], stats
        )
        reference.append(covariates)
        if len(reference) == 4096:
            accumulate()
    accumulate()
    if not n:
        raise ValueError("Study 2 standardization requires eligible split='train' baskets")
    return center, np.sqrt(m2 / n)


def _test_rows(df: pd.DataFrame, mask_id: str) -> pd.DataFrame:
    return df.loc[df["split"].eq("test") & df["mask_id"].eq(mask_id)]


def compute_order_structure_features(
    masks_df: pd.DataFrame,
    pools_df: pd.DataFrame,
    item_to_cat: Mapping[int, int],
    user_hist: Mapping[str, Mapping[int, int]],
    stats: TrainingStatistics,
    orders_df: pd.DataFrame,
    *,
    mask_id: str = MAIN_MASK,
) -> pd.DataFrame:
    """One row per realized test (O, T, A); only train rows fit scaling moments.

    Supply pre-focal item frequencies (train + val for test); history_length is
    the number of previously purchased items, including repeated purchases.
    """
    if stats.n_train_orders <= 0:
        raise ValueError("Study 2 requires nonempty TrainingStatistics")
    masks = _test_rows(masks_df, mask_id)
    pools = _test_rows(pools_df, mask_id)
    instances = pools[[*POOL_KEYS, "candidate_pool"]].merge(
        masks[[*ORDER_KEYS, "observed_items", "target_items"]],
        on=ORDER_KEYS, how="left", validate="one_to_one", indicator=True,
    )
    if not instances["_merge"].eq("both").all():
        raise ValueError("A Study 2 test candidate pool is missing its realized mask")
    center, scale = _training_reference(orders_df, item_to_cat, stats)
    rows = []
    for row in instances.itertuples(index=False):
        targets = sorted({int(t) for t in row.target_items})
        if not targets:
            raise ValueError("Study 2 requires nonempty target sets")
        categories = [item_to_cat[t] for t in targets]
        n_target, n_cats = len(targets), len(set(categories))
        share = n_cats / n_target
        history = user_hist.get(row.user_id, {})
        n_repeat = sum(t in history for t in targets)
        covariates, has_within = _dependence_and_popularity(
            sorted({int(o) for o in row.observed_items}), targets, categories, stats
        )
        standardized = np.divide(
            np.asarray(covariates) - center, scale, out=np.zeros_like(scale), where=scale > 0
        )
        rows.append({
            **{key: getattr(row, key) for key in POOL_KEYS},
            "n_target": n_target, "n_target_cats": n_cats,
            "cat_share": share, "cat_share_sq": share**2, "target_concentration": 1 - share,
            **dict(zip(TRAIN_STANDARDIZED, covariates)),
            **{f"{name}_std": value for name, value in zip(TRAIN_STANDARDIZED, standardized)},
            "has_within_cat_pairs": has_within,
            "mixed_repeat_new": int(0 < n_repeat < n_target),
            "candidate_reachability": len(set(targets).intersection(row.candidate_pool)) / n_target,
            "history_length": int(sum(history.values())),
        })
    if not rows:
        raise ValueError("No test instances found for Study 2")
    return pd.DataFrame(rows)


def _prepare_slates(slates_df: pd.DataFrame, mask_id: str) -> dict[str, pd.DataFrame]:
    slates = _test_rows(slates_df, mask_id).copy()
    for column in ("dataset", "seed", "pool_id"):
        if column in slates and slates[column].nunique() > 1:
            raise ValueError(f"Study 2 expects one {column} per run")
    slates["_length"] = slates["slate"].map(len)
    if "k" not in slates:
        slates["k"] = slates["_length"]
    slates["_length"] = np.minimum(slates["_length"], slates["k"])
    if slates.duplicated([*POOL_KEYS, "method", "k"]).any():
        raise ValueError("Duplicate stored slate for the same test instance, method and budget")
    methods = {}
    for method, group in slates.groupby("method"):
        if method not in JOINT_BUDGET_METHODS:
            # Never re-sort items or mix shorter policies into a longer prefix.
            group = group.sort_values(["_length", "k"]).drop_duplicates(POOL_KEYS, keep="last")
        methods[method] = group.set_index(POOL_KEYS)
    return methods


def _at_budget(method: str, slates: pd.DataFrame, k: int) -> pd.DataFrame:
    available = slates["_length"].ge(k)
    if method in JOINT_BUDGET_METHODS:
        available &= slates["k"].eq(k)
    return slates.loc[available]


def _target_lookup(masks_df: pd.DataFrame, mask_id: str) -> dict:
    masks = _test_rows(masks_df, mask_id).set_index(ORDER_KEYS, verify_integrity=True)
    return {key: set(map(int, items)) for key, items in masks["target_items"].items()}


def _score(
    slates: pd.DataFrame, targets: dict, item_to_cat: Mapping[int, int], k: int,
) -> pd.DataFrame:
    rows = []
    for key, slate in slates["slate"].items():
        target = targets[key[:-1]]
        rows.append((
            recall_at_k(slate, target, k),
            catcov_at_k(slate, target, item_to_cat, k),
            covered_categories_at_k(slate, target, item_to_cat, k),
        ))
    return pd.DataFrame(rows, index=slates.index, columns=list(METRICS))


def _pair_label(a: str, b: str) -> str:
    return f"{b} - {a}"


def _paired_orders(per_order_df: pd.DataFrame, features_df: pd.DataFrame) -> pd.DataFrame:
    keys = POOL_KEYS if "pool_id" in per_order_df else ORDER_KEYS
    features = features_df.set_index(keys, verify_integrity=True)
    present = {
        name: sub.set_index(keys, verify_integrity=True)
        for name, sub in per_order_df.groupby("method")
    }
    frames = []
    for a, b in FOCAL_PAIRS:
        if a not in present or b not in present:
            continue
        left, right = present[a].align(present[b], axis=0, join="inner")
        if left.empty:
            continue
        if not left.index.isin(features.index).all():
            raise ValueError("A paired stored slate is missing its target structure or candidate pool")
        frame = features.loc[left.index].reset_index()
        frame["pair"] = _pair_label(a, b)
        d_item = left["recall"].to_numpy() - right["recall"].to_numpy()
        d_cat = left["catcov"].to_numpy() - right["catcov"].to_numpy()
        frame["reversal"] = (d_item * d_cat < 0).astype(int)
        frame["tie"] = ((d_item == 0) | (d_cat == 0)).astype(int)
        if (frame["target_concentration"].eq(0) & frame["reversal"].eq(1)).any():
            raise ValueError("Distinct target categories cannot yield a stored-slate metric reversal")
        frame["delta_catcov"] = -d_cat
        for metric in ("recall", "catcov"):
            frame[f"{metric}_a"], frame[f"{metric}_b"] = left[metric].to_numpy(), right[metric].to_numpy()
        if "covered_categories" in left and "covered_categories" in right:
            frame["delta_covered_categories"] = (
                right["covered_categories"].to_numpy() - left["covered_categories"].to_numpy()
            )
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _full_rank_design(fixed: pd.DataFrame, slopes: pd.DataFrame) -> pd.DataFrame:
    """Drop nonidentifiable columns, prioritizing the intercept and fixed effects."""
    def basis(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q, r, pivot = qr(matrix, mode="economic", pivoting=True)
        rank = int(np.count_nonzero(np.abs(r.diagonal()) > np.finfo(float).eps * max(matrix.shape)))
        return q[:, :rank], np.sort(pivot[:rank])

    # Center/scale only for rank detection; the fitted model uses original units.
    f = fixed.iloc[:, 1:].to_numpy(dtype=float, copy=True)
    s = slopes.to_numpy(dtype=float, copy=True)
    for arr in (f, s):
        arr -= arr[0].copy()
        arr -= arr.mean(axis=0)
        norm = np.linalg.norm(arr, axis=0)
        np.divide(arr, norm, out=arr, where=norm > 0)
    q, f_keep = basis(f)
    _, s_keep = basis(s - q @ (q.T @ s))
    return pd.concat([fixed.iloc[:, np.r_[0, f_keep + 1]], slopes.iloc[:, s_keep]], axis=1)


def _pair_summary(frame: pd.DataFrame) -> dict:
    return {
        "n_obs": len(frame), "n_users": int(frame["user_id"].nunique()),
        "reversal_rate": float(frame["reversal"].mean()), "tie_rate": float(frame["tie"].mean()),
        "mean_catcov_gain": float(frame["delta_catcov"].mean()),
    }


def _table8(
    paired: pd.DataFrame, panel: str, outcome: str, covariates: Sequence[str], *, pooled: bool = False,
) -> pd.DataFrame:
    rows = []
    models = list(paired.groupby("pair", sort=False)) if not paired.empty else []
    if pooled and not paired.empty:
        models.append(("Pooled", paired))
    for label, frame in models:
        fixed = [
            pd.Series(1.0, index=frame.index, name="intercept"),
            pd.get_dummies(frame["n_target"], prefix="n_target", drop_first=True, dtype=float),
        ]
        if label == "Pooled":
            fixed.append(pd.get_dummies(frame["pair"], prefix="pair", drop_first=True, dtype=float))
        design = _full_rank_design(pd.concat(fixed, axis=1), frame[list(covariates)].astype(float))
        summary = _pair_summary(frame)
        if summary["n_users"] < 2 or len(frame) <= design.shape[1]:
            continue  # No valid cluster covariance / residual degrees of freedom.
        fit = sm.OLS(frame[outcome].astype(float), design).fit(
            cov_type="cluster", cov_kwds={"groups": frame["user_id"]}, use_t=True
        )
        terms = [term for term in ["intercept", *covariates] if term in design]
        coefs = fit.params[terms].to_numpy()
        cov = fit.cov_params().loc[terms, terms].to_numpy()
        variance = np.diag(cov)
        tolerance = 100 * np.finfo(float).eps * max(1.0, np.abs(cov).max())
        if not (np.isfinite(cov).all() and np.isfinite(coefs).all()) or (variance < -tolerance).any():
            raise ValueError(f"Invalid user-clustered covariance or coefficients for Table 8{panel}: {label}")
        # Ignore roundoff-level negatives in zero variances, not invalid estimates.
        errors = np.sqrt(np.maximum(variance, 0))
        critical = student_t.ppf(0.975, summary["n_users"] - 1)
        for term, coef, se in zip(terms, coefs, errors):
            rows.append({
                "panel": panel, "pair": label, "term": term, "coef": float(coef), "se": float(se),
                "ci_low": float(coef - critical * se), "ci_high": float(coef + critical * se),
                **summary,
            })
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


def run_table8_panel_a(per_order_df: pd.DataFrame, features_df: pd.DataFrame) -> pd.DataFrame:
    """Fit pair-specific and pair-FE pooled reversal LPMs; ties remain in the denominator."""
    return _table8(
        _paired_orders(per_order_df, features_df), "A", "reversal",
        ("target_concentration", *CONTROLS), pooled=True,
    )


def run_table8_panel_b(per_order_df: pd.DataFrame, features_df: pd.DataFrame) -> pd.DataFrame:
    """Fit pair-specific CatCov gain regressions (b minus a, in fraction units)."""
    return _table8(
        _paired_orders(per_order_df, features_df), "B", "delta_catcov",
        ("cat_share", "cat_share_sq", *CONTROLS),
    )


FIG6_STEM = "fig6_metric_reversal_and_gains_by_structure"
FIG6_APPENDIX = "app_fig6_covered_categories_count_version"
HEATMAPS = (
    ("BCT", "Coverage-Greedy", "obs_tgt_npmi", "Observed-to-target NPMI"),
    ("Coverage-Greedy", "AR-Gen", "within_cat_npmi", "Within-category NPMI"),
)
TERCILES = ["High", "Mid", "Low"]


def _fig6_data(paired: pd.DataFrame, fixed_target_size: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    reversal_cols = [
        "pair", "concentration_bin_upper", "n_obs", "reversal_rate", "tie_rate",
        "recall_a", "recall_b", "catcov_a", "catcov_b",
    ]
    heat_cols = [
        "pair", "dependence", "n_target", "n_target_cats", "tercile", "n_obs",
        "delta_catcov_pp", "delta_covered_categories",
    ]
    if paired.empty:
        return pd.DataFrame(columns=reversal_cols), pd.DataFrame(columns=heat_cols)
    if "delta_covered_categories" not in paired:
        raise ValueError("Figure 6 needs stored-slate CoveredCategories for its count appendix")
    edges = np.linspace(0, 1, 6)
    bins = edges[np.searchsorted(edges, paired["target_concentration"].round(12), side="left")]
    reversal = paired.assign(concentration_bin_upper=bins).groupby(
        ["pair", "concentration_bin_upper"], sort=True, as_index=False,
    ).agg(
        n_obs=("reversal", "size"), reversal_rate=("reversal", "mean"), tie_rate=("tie", "mean"),
        **{metric: (metric, "mean") for metric in reversal_cols[5:]},
    )
    heat = []
    for a, b, dependence, _ in HEATMAPS:
        pair = _pair_label(a, b)
        sub = paired.loc[paired["pair"].eq(pair) & paired["n_target"].eq(fixed_target_size)].copy()
        if sub.empty:
            continue
        supported = sub["has_within_cat_pairs"] if dependence == "within_cat_npmi" else pd.Series(
            True, index=sub.index
        )
        sub["tercile"] = "No pairs"
        if supported.any():
            values = sub.loc[supported, dependence]
            q1, q2 = values.quantile([1 / 3, 2 / 3])
            # Equal values stay together; a completely tied distribution is the middle band.
            sub.loc[supported, "tercile"] = np.select(
                [values < q1, values > q2, values == q1, values == q2],
                ["Low", "High", "Low" if q1 < q2 else "Mid", "Mid"],
                default="Mid",
            )
        cells = sub.groupby(["n_target_cats", "tercile"], as_index=False).agg(
            n_obs=("delta_catcov", "size"),
            delta_catcov_pp=("delta_catcov", "mean"),
            delta_covered_categories=("delta_covered_categories", "mean"),
        )
        cells["delta_catcov_pp"] *= 100
        heat.append(cells.assign(pair=pair, dependence=dependence, n_target=fixed_target_size))
    return reversal[reversal_cols], (
        pd.concat(heat, ignore_index=True)[heat_cols] if heat else pd.DataFrame(columns=heat_cols)
    )


def _plot_fig6(
    reversal: pd.DataFrame, heat: pd.DataFrame, path: Path, k: int, fixed_target_size: int,
    *, count_version: bool,
) -> None:
    apply_isr_style()
    present = set(reversal["pair"])
    panels = [spec for spec in HEATMAPS if _pair_label(*spec[:2]) in present]
    fig, axes = plt.subplots(
        1, 1 + len(panels), figsize=(5 * (1 + len(panels)), 4), layout="constrained",
    )
    reversal_ax, *heat_axes = np.atleast_1d(axes)
    for (a, b), color in zip(FOCAL_PAIRS, PAIR_COLORS):
        sub = reversal.loc[reversal["pair"].eq(_pair_label(a, b))]
        if not sub.empty:
            x = sub["concentration_bin_upper"]
            reversal_ax.plot(x, sub["reversal_rate"], "o-", color=color, label=f"{a} vs. {b}")
    # This boundary holds even when the dataset supplies no orders there.
    if not reversal["concentration_bin_upper"].eq(0).any():
        reversal_ax.plot(0.0, 0.0, "ko", markerfacecolor="none")
    reversal_ax.annotate("Distinct categories: no reversal", (0, 0), xytext=(8, 10),
                         textcoords="offset points", fontsize=8)
    reversal_ax.set(
        title="(a) Local metric reversal", xlabel="Target concentration (bin upper edge)",
        ylabel="P(Recall and coverage strictly disagree)", xlim=(-0.04, 1.04),
    )
    if present:
        reversal_ax.legend(fontsize=8)
    else:
        reversal_ax.text(0.5, 0.5, "No paired slates", ha="center", transform=reversal_ax.transAxes)
    column = "delta_covered_categories" if count_version else "delta_catcov_pp"
    color_label = f"Δ CoveredCategories@{k}" if count_version else f"Δ CatCov@{k} (pp)"
    categories = range(1, fixed_target_size + 1)
    for ax, (a, b, _, dependence_label) in zip(heat_axes, panels):
        sub = heat.loc[heat["pair"].eq(_pair_label(a, b))]
        bands = [*TERCILES, "No pairs"] if sub["tercile"].eq("No pairs").any() else TERCILES
        cells = sub.pivot(index="tercile", columns="n_target_cats", values=column)
        values = cells.reindex(index=bands, columns=categories).to_numpy(dtype=float)
        nonempty = np.isfinite(values)
        limit = max(float(np.abs(values[nonempty]).max(initial=0)), 0.01)
        im = ax.imshow(np.ma.masked_invalid(values), cmap="RdBu_r", vmin=-limit, vmax=limit,
                       aspect="auto")
        for (row, col), value in np.ndenumerate(values):
            label = f"{value:.2f}" if nonempty[row, col] else "—"
            ax.text(col, row, label, ha="center", va="center",
                    color="white" if abs(value) > 0.7 * limit else "black")
        ax.set_xticks(range(fixed_target_size), labels=list(categories))
        ax.set_yticks(range(len(bands)), labels=bands)
        ax.set(
            title=f"({'b' if a == 'BCT' else 'c'}) {b} − {a}",
            xlabel=f"Target categories (|T| = {fixed_target_size})", ylabel=f"{dependence_label} tercile",
        )
        fig.colorbar(im, ax=ax, label=color_label, shrink=0.8)
    fig.savefig(path)
    plt.close(fig)


def build_fig6_data_and_plot(
    per_order_df: pd.DataFrame,
    features_df: pd.DataFrame,
    out_fig_dir: Path,
    *,
    out_table_dir: Path | None = None,
    k: int = 10,
    fixed_target_size: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Write Figure 6 and its count appendix; heatmap cells carry support counts."""
    return _write_fig6(
        _paired_orders(per_order_df, features_df), out_fig_dir, out_table_dir, k, fixed_target_size,
    )


def _write_fig6(
    paired: pd.DataFrame, out_fig_dir: Path, out_table_dir: Path | None, k: int, fixed_target_size: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_table_dir = out_fig_dir if out_table_dir is None else out_table_dir
    out_fig_dir.mkdir(parents=True, exist_ok=True)
    out_table_dir.mkdir(parents=True, exist_ok=True)
    reversal, heat = _fig6_data(paired, fixed_target_size)
    reversal.to_csv(out_table_dir / f"{FIG6_STEM}_reversal.csv", index=False)
    heat.drop(columns="delta_covered_categories").to_csv(out_table_dir / f"{FIG6_STEM}_gains.csv", index=False)
    heat.drop(columns="delta_catcov_pp").to_csv(out_table_dir / f"{FIG6_APPENDIX}.csv", index=False)
    # At fixed order, CatCov and CoveredCategories differ by the same positive
    # denominator for both methods, so panel (a) is identical in the appendix.
    _plot_fig6(reversal, heat, out_fig_dir / f"{FIG6_STEM}.png", k, fixed_target_size, count_version=False)
    _plot_fig6(reversal, heat, out_fig_dir / f"{FIG6_APPENDIX}.png", k, fixed_target_size, count_version=True)
    return reversal, heat


def _plot_fig7(data: pd.DataFrame, path: Path) -> None:
    apply_isr_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    coverage = data.loc[data["metric"].eq("CatCov")]
    budgets = sorted(coverage["k"].unique())
    for method, rows in coverage.groupby("method", sort=False):
        color = LEVEL_COLORS.get(rows["level"].iat[0])
        axes[0].plot(rows["k"], rows["mean"], "o-", color=color, label=method)
        if method == "BCT":
            continue
        line, = axes[1].plot(rows["k"], 100 * rows["delta_vs_bct"], "o-", color=color, label=method)
        axes[1].vlines(rows["k"], 100 * rows["ci_low"], 100 * rows["ci_high"], color=line.get_color())
    axes[0].set(title="(a) Coverage by slot budget", ylabel="CatCov@K")
    axes[1].axhline(0.0, color="0.6", linewidth=0.8)
    axes[1].set(title="(b) Paired gains over BCT", ylabel="Δ CatCov@K (pp), 95% CI")
    for ax in axes:
        ax.set(xlabel="Slots K", xticks=budgets)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
        elif coverage.empty:
            ax.text(0.5, 0.5, "No supported budgets", ha="center", transform=ax.transAxes)
    fig.savefig(path)
    plt.close(fig)


def run_slot_budget_analysis(
    slates_df: pd.DataFrame,
    masks_df: pd.DataFrame,
    item_to_cat: Mapping[int, int],
    out_fig_dir: Path,
    *,
    out_table_dir: Path | None = None,
    mask_id: str = MAIN_MASK,
    max_k: int = 20,
    budgets: Sequence[int] = BUDGETS,
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 202602,
) -> pd.DataFrame:
    """Compare observed budget/method cells on one common, BCT-matched cohort.

    Prefix methods use the longest stored slate; joint-budget methods need a
    stored slate at the exact K. Average repeated orders within user before
    passing aligned user means to the paired cluster bootstrap.
    """
    return _write_slot_budget(
        _prepare_slates(slates_df, mask_id), _target_lookup(masks_df, mask_id),
        item_to_cat, out_fig_dir, out_table_dir, max_k, budgets, n_bootstrap, bootstrap_seed,
    )


def _write_slot_budget(
    methods: dict[str, pd.DataFrame], targets: dict, item_to_cat: Mapping[int, int],
    out_fig_dir: Path, out_table_dir: Path | None, max_k: int, budgets: Sequence[int],
    n_bootstrap: int, bootstrap_seed: int,
) -> pd.DataFrame:
    if n_bootstrap < 2 or max_k < 1 or any(k < 1 for k in budgets):
        raise ValueError("Study 2 needs positive budgets and at least two bootstrap draws")
    rows = []
    cohort = None
    selected = []
    if "BCT" in methods:
        for k in sorted({k for k in budgets if k <= max_k}):
            baseline = _at_budget("BCT", methods["BCT"], k)
            if baseline.empty:
                continue
            for method, slates in methods.items():
                at_k = baseline if method == "BCT" else _at_budget(method, slates, k)
                matched = baseline.index.intersection(at_k.index)
                if len(matched):
                    selected.append((k, method))
                    cohort = matched if cohort is None else cohort.intersection(matched)
    if cohort is not None and not len(cohort):
        raise ValueError("Stored budget/method cells have no common BCT-matched cohort")
    baseline_k = None
    for k, method in selected:
        if k != baseline_k:
            baseline = _score(methods["BCT"].loc[cohort], targets, item_to_cat, k).groupby(level="user_id").mean()
            baseline_k = k
        at_k = _at_budget(method, methods[method], k) if method in JOINT_BUDGET_METHODS else methods[method]
        scored = baseline if method == "BCT" else _score(at_k.loc[cohort], targets, item_to_cat, k).groupby(
            level="user_id"
        ).mean().reindex(baseline.index)
        level = at_k["level"].iat[0] if "level" in at_k else "Other"
        for column, metric in METRICS.items():
            a, b = scored[column].to_numpy(), baseline[column].to_numpy()
            ci = (
                dict(mean=0.0, se=0.0, ci_low=0.0, ci_high=0.0) if np.array_equal(a, b)
                else paired_user_bootstrap_ci(a, b, n_resamples=n_bootstrap, seed=bootstrap_seed)
            )
            rows.append({
                "k": k, "method": method, "level": level, "metric": metric,
                "n_obs": len(cohort), "n_users": len(scored), "mean": float(a.mean()),
                "bct_mean": float(b.mean()), "delta_vs_bct": ci["mean"],
                "se": ci["se"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
            })
    data = pd.DataFrame(rows, columns=[
        "k", "method", "level", "metric", "n_obs", "n_users", "mean", "bct_mean",
        "delta_vs_bct", "se", "ci_low", "ci_high",
    ])
    out_table_dir = out_fig_dir if out_table_dir is None else out_table_dir
    out_fig_dir.mkdir(parents=True, exist_ok=True)
    out_table_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(out_table_dir / "fig7_slot_budget.csv", index=False)
    _plot_fig7(data, out_fig_dir / "fig7_slot_budget.png")
    return data


def run_study2_analysis(
    dataset_name: str,
    slates_df: pd.DataFrame,
    masks_df: pd.DataFrame,
    pools_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    item_to_cat: Mapping[int, int],
    stats: TrainingStatistics,
    out_table_dir: Path,
    out_fig_dir: Path,
    *,
    mask_id: str = MAIN_MASK,
    k: int = 10,
    max_k: int = 20,
    fixed_target_size: int = 5,
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 202602,
) -> dict:
    """Run H2 for one dataset, training seed, candidate pool and mask regime."""
    if k < 1 or fixed_target_size < 1:
        raise ValueError("Study 2 requires positive k and heatmap target size")
    if "dataset" in slates_df:
        slates_df = slates_df.loc[slates_df["dataset"].eq(dataset_name)]
    methods = _prepare_slates(slates_df, mask_id)
    if not methods:
        raise ValueError("No stored test slates found for Study 2")
    pool_index = pd.MultiIndex.from_frame(
        _test_rows(pools_df, mask_id)[POOL_KEYS], names=POOL_KEYS
    )
    if any(not slates.index.isin(pool_index).all() for slates in methods.values()):
        raise ValueError("A stored test slate lacks its matching Study 2 candidate pool")
    features = compute_order_structure_features(
        masks_df, pools_df, item_to_cat, build_user_item_history(orders_df, include_val=True),
        stats, orders_df, mask_id=mask_id,
    )
    targets = _target_lookup(masks_df, mask_id)
    score_frames = [
        _score(_at_budget(method, methods[method], k), targets, item_to_cat, k)
        .assign(method=method).reset_index()
        for method in dict.fromkeys(m for pair in FOCAL_PAIRS for m in pair)
        if method in methods
    ]
    scores = pd.concat(score_frames, ignore_index=True) if score_frames else pd.DataFrame(
        columns=[*POOL_KEYS, "method", *METRICS]
    )
    paired = _paired_orders(scores, features)
    panel_a = _table8(paired, "A", "reversal", ("target_concentration", *CONTROLS), pooled=True)
    panel_b = _table8(paired, "B", "delta_catcov", ("cat_share", "cat_share_sq", *CONTROLS))
    out_table_dir.mkdir(parents=True, exist_ok=True)
    pd.concat([panel_a, panel_b], ignore_index=True).to_csv(
        out_table_dir / "table8_determinants_reversal_and_gains.csv", index=False,
    )
    reversal, heat = _write_fig6(paired, out_fig_dir, out_table_dir, k, fixed_target_size)
    slot = _write_slot_budget(
        methods, targets, item_to_cat, out_fig_dir, out_table_dir,
        max_k, BUDGETS, n_bootstrap, bootstrap_seed,
    )
    pairs = {pair: _pair_summary(sub) for pair, sub in paired.groupby("pair")} if len(paired) else {}
    if pairs:
        pairs["Pooled"] = _pair_summary(paired)
    summary = {
        "dataset": dataset_name, "mask_id": mask_id, "k": k, "n_test_orders": len(features),
        "methods": list(methods), "pairs_at_main_k": pairs,
        "table8_panel_a_coefficients": len(panel_a), "table8_panel_b_coefficients": len(panel_b),
        "fig6_reversal_bins": len(reversal), "fig6_heatmap_cells": len(heat),
        "slot_budgets": sorted(map(int, slot["k"].unique())),
        "slot_budget_n_users": int(slot["n_users"].iat[0]) if len(slot) else 0,
    }
    (out_table_dir / f"study2_summary_{dataset_name}.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    return summary
