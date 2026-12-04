"""Step 9 inference, exact empirical-utility optimization and train-only strata."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from heapq import nlargest
from itertools import combinations
import math

import numpy as np
import pandas as pd
from scipy.stats import t

PANEL_SEED = 202605
SECOND_DRAW_SEED = 202609
DRAW_COUNTS = (16, 64, 256)
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
ALPHAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
BEAMS = (1, 2, 4)
N_BOOTSTRAP = 2000
SESOI = 0.01
CONTRASTS = (
    ("AR-Static", "BCT"),
    ("AR-Gen", "AR-Static"),
    ("AR-Marginal-Coverage", "AR-Marginal-TopK"),
    ("AR-Joint-Coverage", "AR-Marginal-Coverage"),
    ("AR-Gen", "AR-Joint-Coverage"),
)
DEPENDENCE_CONTRASTS = (
    ("AR-Gen", "Coverage-Greedy"),
    ("AR-Gen", "Pairwise-Greedy"),
    ("AR-Joint-Coverage", "AR-Marginal-Coverage"),
)
GROUPS = tuple(f"D{i}" for i in range(1, 11)) + ("insufficient_support",)
LIFT_LABEL = "Training Co-occurrence Lift Decile"


def user_cluster_bootstrap(users, paired_differences, *, n_resamples=N_BOOTSTRAP, seed=202602):
    """Equal-weight user estimand, resampling all paired order differences as one cluster."""
    x = np.asarray(paired_differences, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or n_resamples < 2:
        raise ValueError("bootstrap requires finite paired differences and at least two draws")
    clusters = pd.Series(x, index=list(users)).groupby(level=0, sort=True).mean().to_numpy()
    boot = np.empty(n_resamples)
    rng = np.random.default_rng(seed)
    chunk = max(1, min(128, 1_000_000 // len(clusters)))
    for start in range(0, n_resamples, chunk):
        stop = min(start + chunk, n_resamples)
        boot[start:stop] = clusters[rng.integers(len(clusters), size=(stop - start, len(clusters)))].mean(1)
    lo95, lo90, hi90, hi95 = np.quantile(boot, (0.025, 0.05, 0.95, 0.975))
    effect = float(clusters.mean())
    p = (1 + np.count_nonzero(np.abs(boot - effect) >= abs(effect))) / (1 + n_resamples)
    return {"mean": effect, "n_users": len(clusters), "ci90_low": float(lo90), "ci90_high": float(hi90),
            "ci95_low": float(lo95), "ci95_high": float(hi95), "p_two_sided": float(p)}, clusters


def tost_equivalence(user_differences, ci90_low, ci90_high, *, delta=SESOI, alpha=0.05):
    """One-sample paired t-TOST on user-cluster means, also requiring the bootstrap 90% CI gate."""
    x = np.asarray(user_differences, dtype=float)
    if (x.ndim != 1 or not len(x) or not np.isfinite(x).all() or not math.isfinite(delta) or delta <= 0
            or not (math.isfinite(ci90_low) and math.isfinite(ci90_high) and ci90_low <= ci90_high)
            or not 0 < alpha < 1):
        raise ValueError("invalid TOST inputs")
    lo, hi = 1.0, 1.0
    if len(x) >= 2:
        d = float(x.mean())
        se = float(x.std(ddof=1) / math.sqrt(len(x)))
        if np.all(x == x[0]) or not se:
            def boundary_p(distance):
                return 0.0 if distance > 0 else (0.5 if distance == 0 else 1.0)
            lo, hi = boundary_p(d + delta), boundary_p(delta - d)
        else:
            lo, hi = (float(t.sf(distance / se, len(x) - 1)) for distance in (d + delta, delta - d))
    return {"tost_p_lower": lo, "tost_p_upper": hi, "tost_p_max": max(lo, hi),
            "tost_equivalent_at_1pp": bool(max(lo, hi) < alpha and -delta < ci90_low <= ci90_high < delta)}


def weighted_coverage_select(pool, probs, categories, *, weight: float, k: int = 10):
    """Greedy interpolation: (1-w) E[hit count] + w E[covered category count]."""
    if not 0 <= weight <= 1 or not 0 <= k <= len(pool):
        raise ValueError("invalid coverage weight or slate length")
    p = np.clip(np.asarray(probs, dtype=float), 1e-7, 1 - 1e-7)
    cats = np.asarray(categories)
    if not len(p) == len(cats) == len(pool):
        raise ValueError("unaligned coverage arrays")
    mult, available = np.ones(len(pool)), np.ones(len(pool), dtype=bool)
    result = []
    for _ in range(k):
        best = int(np.argmax(np.where(available, p * ((1 - weight) + weight * mult), -1)))
        available[best] = False
        mult[cats == cats[best]] *= 1 - p[best]
        result.append(int(pool[best]))
    return result


def draw_bitsets(pool, samples):
    """One bit per draw in which a pool item was present (including empty draws in M)."""
    bits = dict.fromkeys(map(int, pool), 0)
    for j, draw in enumerate(samples):
        for item in draw:
            if item in bits:
                bits[item] |= 1 << j
    return bits


def coverage_count(slate, categories, bitsets):
    covered = defaultdict(int)
    for i in slate:
        covered[categories[i]] |= bitsets[i]
    return sum(bits.bit_count() for bits in covered.values())


@dataclass(frozen=True)
class ExactCoverage:
    slate: tuple[int, ...]
    objective_count: int
    upper_bound_count: int

    @property
    def optimality_gap(self) -> float:
        return float(self.upper_bound_count - self.objective_count)


def _local_exact(entries, slots):
    """B&B for one category at a fixed cardinality, with integer admissible bounds."""
    if slots == 0:
        return 0, ()
    entries = sorted(entries, key=lambda x: -x[1].bit_count())
    suffix = [0] * (len(entries) + 1)
    for i in range(len(entries) - 1, -1, -1):
        suffix[i] = suffix[i + 1] | entries[i][1]
    available = list(entries)
    greedy, union = [], 0
    for _ in range(slots):
        loc = max(range(len(available)), key=lambda i: (available[i][1] & ~union).bit_count())
        item, bits = available.pop(loc)
        union |= bits
        greedy.append(item)
    best, incumbent = union.bit_count(), tuple(greedy)

    def visit(start, left, union, chosen):
        nonlocal best, incumbent
        if not left:
            if union.bit_count() > best:
                best, incumbent = union.bit_count(), chosen
            return
        if len(entries) - start < left or (suffix[start] | union).bit_count() <= best:
            return
        # Submodularity: marginal gains now upper-bound every subsequent gain.
        gains = ((bits & ~union).bit_count() for _, bits in entries[start:])
        if union.bit_count() + sum(nlargest(left, gains)) <= best:
            return
        for i in range(start, len(entries) - left + 1):
            item, bits = entries[i]
            visit(i + 1, left - 1, union | bits, (*chosen, item))

    visit(0, slots, 0, ())
    return best, incumbent


def exact_joint_coverage(pool, categories, samples, *, k=5):
    """Exact empirical max coverage. B&B within categories, cardinality DP across categories.

    Branches are pruned only by integer bounds; there is no timeout/tolerance
    path returning a heuristic result as optimal.
    """
    pool = tuple(map(int, pool))
    if len(set(pool)) != len(pool) or not 0 <= k <= len(pool):
        raise ValueError("exact solver requires a unique pool and 0 <= k <= len(pool)")
    bits = draw_bitsets(pool, samples)
    by_cat = defaultdict(list)
    for item in pool:
        by_cat[categories[item]].append((item, bits[item]))
    dp = {0: (0, ())}
    for entries in by_cat.values():
        frontier = [_local_exact(entries, s) for s in range(min(k, len(entries)) + 1)]
        updated = {}
        for used, (value, chosen) in dp.items():
            for extra, (score, selection) in enumerate(frontier[:k - used + 1]):
                total = used + extra
                if total not in updated or value + score > updated[total][0]:
                    updated[total] = (value + score, (*chosen, *selection))
        dp = updated
    optimum, slate = dp[k]
    feasible_value = coverage_count(slate, categories, bits)
    if feasible_value != optimum or len(set(slate)) != k:
        raise RuntimeError("exact coverage solver produced an invalid certificate")
    return ExactCoverage(slate, feasible_value, optimum)


@dataclass(frozen=True)
class LiftScore:
    log_lift: float | None
    order: str
    supported_queries: int


class TrainingLift:
    """Outcome-free train basket statistics, restricted to observed-item queries.

    The queried category must not occur in O, so an observed item does not
    mechanically satisfy the consequent. For a pair of observed items A,B
    compute lift of category C given joint presence of A,B; back off to a
    single-item antecedent only when no pair has support. Average log lifts
    over eligible antecedent/category combinations with equal weight.
    """

    def __init__(self, orders, item_to_category, queried_items, *, min_support=5, laplace=1.0):
        if min_support < 1 or not math.isfinite(laplace) or laplace <= 0:
            raise ValueError("positive support threshold and smoothing are required")
        self.categories = item_to_category
        self.min_support, self.laplace = min_support, laplace
        self.postings = defaultdict(set)
        self.category_counts = Counter()
        self.baskets = []
        requested = set(queried_items)
        for raw in orders.loc[orders["split"].eq("train"), "items"]:
            items = set(raw)
            cats = tuple({item_to_category[i] for i in items})
            ix = len(self.baskets)
            self.baskets.append(cats)
            self.category_counts.update(cats)
            for i in items & requested:
                self.postings[i].add(ix)
        if not self.baskets:
            raise ValueError("lift requires at least one training basket")
        self._counts = lru_cache(maxsize=8192)(self._antecedent_counts)

    def _antecedent_counts(self, antecedent):
        indices = self.postings[antecedent[0]]
        if len(antecedent) == 2:
            indices = indices & self.postings[antecedent[1]]
        if len(indices) < self.min_support:
            return len(indices), Counter()
        return len(indices), Counter(c for i in indices for c in self.baskets[i])

    def score(self, observed, candidate_pool):
        items = sorted(set(observed))
        known = {self.categories[i] for i in items}
        eligible = sorted({self.categories[i] for i in candidate_pool} - known)
        eligible = [c for c in eligible if self.category_counts[c] >= self.min_support]
        # Symmetric Dirichlet(alpha) prior over the four joint Bernoulli cells.
        a = self.laplace
        n = len(self.baskets) + 4 * a
        for size, order in ((2, "triple"), (1, "pair")):
            scores = []
            if eligible:
                for antecedent in combinations(items, size):
                    count, joint = self._counts(antecedent)
                    if count >= self.min_support:
                        scores.extend(math.log((joint[c] + a) * n / ((count + 2 * a)
                                                   * (self.category_counts[c] + 2 * a))) for c in eligible)
            if scores:
                return LiftScore(float(np.mean(scores)), order, len(scores))
        return LiftScore(None, "insufficient_support", 0)


def assign_lift_deciles(scores, keys):
    """Empirical rank deciles with tie breaks by frozen (user_id, order_id)."""
    if len(scores) != len(keys) or len(set(keys)) != len(keys):
        raise ValueError("lift scores require unique, aligned order keys")
    supported = sorted((i for i, s in enumerate(scores) if s.log_lift is not None),
                       key=lambda i: (scores[i].log_lift, keys[i]))
    out = ["insufficient_support"] * len(scores)
    for rank, i in enumerate(supported):
        out[i] = GROUPS[min(9, 10 * rank // len(supported))]
    return out


def plot_frontiers(frame, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), layout="constrained")

    # Panel 8a: full Recall-Coverage sweep + bottom-right zoomed inset for the crowded upper-right frontier
    ax0 = axes[0]
    p8a = frame.loc[frame["panel"].eq("8a")]
    colors = {}
    for method, group in p8a.groupby("family", sort=False):
        line, = ax0.plot(group["Recall@10"], group["CatCov@10"], "o-", label=method, markersize=5.5)
        colors[method] = line.get_color()
    # Label only well-separated lower-left MMR points on the main axis; dense upper-right cluster goes in inset
    mmr_main = p8a.loc[p8a["family"].eq("MMR") & (p8a["value"] <= 0.5)]
    for row in mmr_main.to_dict("records"):
        ax0.annotate(f"λ={row['value']:g}", (row["Recall@10"], row["CatCov@10"]),
                     xytext=(6, -10), textcoords="offset points", fontsize=7.5, color=colors["MMR"])
    ax0.set(title="8a. Recall–coverage tradeoff", xlabel="Recall@10", ylabel="CatCov@10")
    ax0.legend(fontsize=8, loc="upper left")

    zoom_mask = (~p8a["family"].eq("MMR")) | (p8a["value"] >= 0.75)
    zoom_df = p8a.loc[zoom_mask]
    if not zoom_df.empty:
        axins = inset_axes(ax0, width="50%", height="48%", loc="lower right", borderpad=1.6)
        x_lo, x_hi = float(zoom_df["Recall@10"].min()), float(zoom_df["Recall@10"].max())
        y_lo, y_hi = float(zoom_df["CatCov@10"].min()), float(zoom_df["CatCov@10"].max())
        x_pad = max((x_hi - x_lo) * 0.22, 0.0025)
        y_pad = max((y_hi - y_lo) * 0.26, 0.0025)
        for method, group in p8a.groupby("family", sort=False):
            axins.plot(group["Recall@10"], group["CatCov@10"], "o-", color=colors[method], markersize=4.5, lw=1.3)
        # Curated non-overlapping offsets per family inside the zoomed inset
        ar_offsets = {0.0: (6, -12), 1.0: (-12, 9), 2.0: (-2, 10), 4.0: (-16, -13)}
        cg_offsets = {0.0: (8, -11), 1.0: (-12, 10)}
        mmr_offsets = {0.75: (-22, -13), 1.0: (7, -12)}
        for row in zoom_df.to_dict("records"):
            if row["parameter"] == "reference":
                continue
            val = float(row["value"])
            fam = row["family"]
            if fam == "AR-Gen":
                if val not in ar_offsets:
                    continue
                off = ar_offsets[val]
                lbl = f"α={val:g}"
            elif fam == "Coverage-Greedy":
                if val not in cg_offsets:
                    continue
                off = cg_offsets[val]
                lbl = f"w={val:g}"
            else:
                if val not in mmr_offsets:
                    continue
                off = mmr_offsets[val]
                lbl = f"λ={val:g}"
            axins.annotate(
                lbl, (row["Recall@10"], row["CatCov@10"]),
                xytext=off, textcoords="offset points", fontsize=6.8, color=colors[fam],
                arrowprops={"arrowstyle": "-", "color": colors[fam], "lw": 0.6, "alpha": 0.65},
            )
        axins.set_xlim(x_lo - x_pad, x_hi + x_pad)
        axins.set_ylim(y_lo - y_pad, y_hi + y_pad)
        axins.tick_params(labelsize=6.5)
        axins.set_title("Upper-right frontier (zoom)", fontsize=7.5, pad=2)
        mark_inset(ax0, axins, loc1=1, loc2=2, fc="none", ec="0.55", lw=0.7, ls="--")

    # Panel 8b: Latency-quality tradeoff with staggered non-overlapping beam & draw callouts
    ax1 = axes[1]
    p8b = frame.loc[frame["panel"].eq("8b")]
    beam_offsets = {1.0: (-26, -15), 2.0: (-10, 11), 4.0: (14, -14)}
    draw_offsets = {16.0: (8, -2), 64.0: (8, -4), 256.0: (-24, 9)}
    for method, group in p8b.groupby("family", sort=False):
        line, = ax1.plot(group["p95_latency_ms"], group["CatCov@10"], "o-", label=method, markersize=5.5)
        c = line.get_color()
        for row in group.to_dict("records"):
            if row["parameter"] == "reference":
                continue
            val = float(row["value"])
            if method == "AR-Gen":
                off = beam_offsets.get(val, (6, 6))
                lbl = f"beam={val:g}"
                arrow = {"arrowstyle": "-", "color": c, "lw": 0.7, "alpha": 0.75}
            elif method == "AR-Joint-Coverage":
                off = draw_offsets.get(val, (6, 4))
                lbl = f"M={val:g}"
                arrow = None
            else:
                off = (5, 4)
                lbl = f"{val:g}"
                arrow = None
            ax1.annotate(lbl, (row["p95_latency_ms"], row["CatCov@10"]),
                         xytext=off, textcoords="offset points", fontsize=7.5, color=c,
                         arrowprops=arrow)
    ax1.set(title="8b. Latency–quality tradeoff", xlabel="p95 latency (ms/order)", ylabel="CatCov@10")
    ax1.set_xscale("log")
    x_min, x_max = ax1.get_xlim()
    ax1.set_xlim(x_min * 0.85, x_max * 1.25)
    y_min, y_max = ax1.get_ylim()
    ax1.set_ylim(y_min - (y_max - y_min) * 0.06, y_max + (y_max - y_min) * 0.08)
    ax1.legend(fontsize=8, loc="lower left")

    protocol = p8b.iloc[0]
    fig.suptitle(f"{protocol['hardware']} · {protocol['precision']} · batch size = 1", fontsize=10)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_dependence(frame, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for label, rows in frame.groupby("contrast", sort=False):
        rows = rows.set_index("lift_group").reindex(GROUPS)
        line, = ax.plot(range(10), 100 * rows["mean"].iloc[:10], "o-", label=label)
        ax.plot(10, 100 * rows["mean"].iloc[-1], "o", color=line.get_color())
        ax.vlines(range(11), 100 * rows["ci95_low"], 100 * rows["ci95_high"], color=line.get_color(), alpha=.65)
    ax.axhline(0, color="0.5", lw=1)
    ax.set(xlabel=LIFT_LABEL, ylabel="Paired CatCov@10 difference (pp)", xticks=range(11))
    ax.set_xticklabels([*GROUPS[:10], "insufficient\nsupport"])
    ax.legend(fontsize=8)
    fig.suptitle("Training co-occurrence is not Proposition 2 conditional dependence", fontsize=10)
    fig.savefig(path, dpi=180)
    plt.close(fig)
