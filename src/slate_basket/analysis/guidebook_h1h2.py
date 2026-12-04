"""Guidebook Step 8: paired stored-slate statistics and cohort contracts."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t

DATASETS = ("instacart", "online_retail_ii", "complete_journey")
LEVELS = {
    "Pop": "L0", "GP-TopFreq": "L0", "TIFU-KNN": "L0", "BCT": "L1", "SASRec": "L1",
    "MMR": "L2", "DPP": "L2", "Type-then-Item": "L3", "Pairwise-Greedy": "L3",
    "Coverage-Greedy": "L3", "AR-Gen": "L4", "TIGER-Set": "L4", "DMSG-H": "L4",
    "DDBC-H": "L4", "LLM-Rerank": "L5", "LLM-Cat->Item": "L5",
    "LLM-SID-Gen": "L5", "LLM-SID-Gen+CovRL": "L5",
}
FORMAL = tuple(LEVELS)
L03, L04, L5 = FORMAL[:10], FORMAL[:14], FORMAL[14:]
CONTROLS = {"AR-Static": "L4", "Pool-prefix@10": "Control"}
FOCAL = (("Coverage-Greedy", "BCT"), ("AR-Gen", "BCT"), ("Coverage-Greedy", "AR-Gen"))
# Display directions follow Guidebook Fig. 5b (the last pair reverses Table 8).
EQUAL = (*FOCAL[:2], ("AR-Gen", "Coverage-Greedy"))
FIG5_TABLES = ("fig5a_cond_means", "fig5b_equal_hits_18", "appendix_c3_distributions", "appendix_c3_full_pmf")
FIG5_FIGURES = FIG5_TABLES[:2]
STRATA = ("all", "repeat", "new_explore", "high_pop", "low_pop")
KEYS = ["split", "user_id", "order_id", "mask_id"]
MAIN, POOL = "half_basket_main", "main_N200"
SEED, BOOT_SEED, N_BOOT = 13, 202602, 2000
BUDGETS = (1, 3, 5, 10, 20)
BOOT = "paired user-cluster bootstrap (percentile CI; centered two-sided p)"


def write_artifact(path: Path, obj, *, exclusive=False):
    """Publish a complete file; shards/receipts can opt into write-once semantics."""
    import os

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        dest = Path(tmp) / path.name
        if path.suffix == ".json":
            dest.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        elif path.suffix == ".csv":
            obj.to_csv(dest, index=False)
        elif path.suffix == ".png":
            obj.savefig(dest, dpi=220, bbox_inches="tight")
        else:
            obj.to_parquet(dest, index=False)
        if exclusive:
            os.link(dest, path)
        else:
            dest.replace(path)


def holm_bonferroni(p_values):
    """Preserve missing hypotheses in the family size, without reporting a p for them."""
    p = np.asarray(p_values, dtype=float)
    invalid = np.isnan(p)
    if np.any(~invalid & (~np.isfinite(p) | (p < 0) | (p > 1))):
        raise ValueError("Holm requires p-values in [0, 1]")
    ranked = np.argsort(np.where(invalid, 1, p), kind="stable")
    adjusted = np.empty_like(p)
    adjusted[ranked] = np.minimum(1, np.maximum.accumulate(
        np.where(invalid, 1, p)[ranked] * np.arange(len(p), 0, -1)
    ))
    adjusted[invalid] = np.nan
    return adjusted


def adjust_rows(rows, family_key="family", p_key="p_value", out_key="p_holm"):
    families = {}
    for row in rows:
        families.setdefault(row[family_key], []).append(row)
    for family in families.values():
        adjusted = holm_bonferroni([row.get(p_key) for row in family])
        for row, p in zip(family, adjusted, strict=True):
            row[out_key] = float(p) if np.isfinite(p) else None


def user_bootstrap(values, users, n_resamples=N_BOOT, *, seed=BOOT_SEED):
    """Share one draw between all columns. Each user's orders/masks average first."""
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if len(values) != len(users) or not len(values) or not np.isfinite(values).all():
        raise ValueError("Bootstrap requires nonempty, fully paired finite observations")
    groups = pd.DataFrame(values).groupby(np.asarray(users), sort=False, dropna=False).mean().to_numpy()
    n = len(groups)
    rng = np.random.default_rng(seed)
    draws = np.empty((n_resamples, values.shape[1]))
    for start in range(0, n_resamples, 32):
        stop = min(start + 32, n_resamples)
        weights = np.empty((stop - start, n))
        for i in range(len(weights)):
            weights[i] = np.bincount(rng.integers(n, size=n), minlength=n)
        draws[start:stop] = (weights @ groups) / n
    return groups.mean(axis=0), draws, n


def interval(point, draws, *, test=False):
    draws = np.asarray(draws)
    draws = draws[np.isfinite(draws)]
    if not len(draws) or not np.isfinite(point):
        return dict(estimate=None, ci_low=None, ci_high=None, p_value=None)
    low, high = np.quantile(draws, [0.025, 0.975])
    # Null-center the bootstrap; add-one correction avoids reporting p=0.
    extreme = np.abs(draws - point) + 1e-15 >= abs(point)
    return dict(estimate=float(point), ci_low=float(low), ci_high=float(high),
                p_value=float((1 + np.count_nonzero(extreme)) / (len(draws) + 1)) if test else None)


def paired_rows(values, users, names, *, seed=BOOT_SEED):
    if not len(users):
        return {name: dict(estimate=None, ci_low=None, ci_high=None, p_value=None, n_users=0)
                for name in names}
    point, draws, n = user_bootstrap(values, users, seed=seed)
    return {name: dict(interval(point[i], draws[:, i], test=True), n_users=n)
            for i, name in enumerate(names)}


def _rho(rec, cov):
    a, b = (rankdata(x, axis=-1) for x in (rec, cov))
    a -= a.mean(axis=-1, keepdims=True)
    b -= b.mean(axis=-1, keepdims=True)
    den = np.sqrt((a*a).sum(axis=-1) * (b*b).sum(axis=-1))
    return np.divide((a*b).sum(axis=-1), den, where=den > 0, out=np.full_like(den, np.nan))


def rank_intervals(rec, cov, users):
    """Formal methods only, by name, even when control scores are supplied."""
    a, b = (x.loc[:, list(FORMAL)].to_numpy() for x in (rec, cov))
    if not len(users):
        return {f"rho_{n}": dict(estimate=None, ci_low=None, ci_high=None, valid_draws=0)
                for n in (18, 17)}
    point, draws, _ = user_bootstrap(np.column_stack((a, b)), users)
    out = {}
    for width, sl in [(18, slice(None)), (17, slice(1, None))]:
        rs = _rho(draws[:, :18][:, sl], draws[:, 18:][:, sl])
        ci = interval(_rho(point[:18][sl], point[18:][sl]), rs)
        ci.pop("p_value")
        out[f"rho_{width}"] = dict(ci, valid_draws=int(np.isfinite(rs).sum()))
    return out


def formal_ranks(table):
    result = table.copy()
    formal = result["method"].isin(FORMAL)
    if set(result.loc[formal, "method"]) != set(FORMAL) or result["method"].duplicated().any():
        raise ValueError("Table 5A requires exactly one row per formal method")
    for metric in ("recall", "catcov"):
        result[f"rank_{metric}"] = np.nan
        result.loc[formal, f"rank_{metric}"] = result.loc[formal, metric].rank(
            ascending=False, method="average"
        )
    return result


def index_of(rows):
    if rows[KEYS].isna().any().any() or rows.duplicated(KEYS).any():
        raise ValueError("Null or duplicate paired order/mask keys")
    return pd.MultiIndex.from_frame(rows[KEYS])


def selection_cohort(masks, users):
    if not users["user_id"].is_unique:
        raise ValueError("Validation roles must assign each user exactly once")
    return masks.loc[masks["split"].eq("val") & masks["mask_id"].eq(MAIN)
                     & masks["user_id"].isin(users.loc[users["val_role"].eq("selection"), "user_id"])]


def check_slate_cohort(slates, focal, methods, *, selection=False):
    expected = index_of(focal)
    if not len(expected) or set(slates["method"]) != set(methods) or slates["method"].isna().any():
        raise ValueError("Missing or unexpected formal methods or empty focal cohort")
    if selection and (not focal["split"].eq("val").all() or not slates["split"].eq("val").all()):
        raise ValueError("Table 7 requires validation selection slates; test fallback is forbidden")
    if selection and set(methods) & set(L5):
        if "val_role" not in slates or not slates.loc[slates["method"].isin(L5), "val_role"].eq("selection").all():
            raise ValueError("L5 slates require explicit val_role='selection'")
    for method, group in slates.groupby("method", sort=False):
        actual = index_of(group)
        if len(actual) != len(expected) or not actual.isin(expected).all():
            raise ValueError(f"Unpaired or out-of-cohort slates: {method}")


def selection_methods(base, l5, focal):
    check_slate_cohort(base, focal, L04, selection=True)
    if l5 is None:
        return (L03, L04)
    check_slate_cohort(l5, focal, L5, selection=True)
    return (L03, L04, FORMAL)


def parquet_rows(path, *, split, masks, methods=None, columns=None):
    filters = [("split", "==", split), ("mask_id", "in", list(masks))]
    if methods is not None:
        filters.append(("method", "in", list(methods)))
    return pd.read_parquet(path, columns=columns, filters=filters)


def base_path(root, dataset):
    return root / "outputs/slates" / dataset / f"slates_phase3_l4_{POOL}_seed{SEED}.parquet"


def proc_path(root, dataset):
    return root / "data/processed" / dataset


def pool_path(root, dataset):
    return root / "data/pools" / dataset / f"pools_{POOL}.parquet"


def attach_pools(focal, path, tag=POOL):
    pools = parquet_rows(path, split=focal["split"].unique().item(), masks=focal["mask_id"].unique(),
                         columns=[*KEYS, "pool_id", "candidate_pool"])
    return join_pools(focal, pools, tag)


def join_pools(focal, pools, tag=POOL):
    result = focal.merge(pools, on=KEYS, how="left", validate="one_to_one", sort=False)
    if result.empty or not result["pool_id"].eq(tag).all() or result["candidate_pool"].isna().any():
        raise ValueError(f"Missing or incorrect frozen pools: {tag}")
    return result


def require_metadata(slates, **fields):
    for key, value in fields.items():
        if key not in slates or not slates[key].eq(value).fillna(False).all():
            raise ValueError(f"Unexpected {key}; expected {value!r}")


def validate_slates(slates, focal, methods, k=10):
    from slate_basket.evaluation.diagnostics import run_pre_analysis_checks

    check_slate_cohort(slates, focal, methods)
    if not slates["k"].ge(k).all() or not slates["slate"].str.len().ge(k).all():
        raise ValueError(f"Slates must support K={k}")
    checks = run_pre_analysis_checks(slates, focal, focal, k_check=k, expected_keys=focal)
    if set(checks) != set(methods) or not all(row["passed"] for row in checks.values()):
        raise ValueError(f"Appendix C.1 failed: {checks}")
    return checks


def read_orders(proc, include_val=True):
    return pd.read_parquet(proc / "orders.parquet", columns=["split", "user_id", "order_id", "order_seq", "items"],
                           filters=[("split", "in", ["train", "val"] if include_val else ["train"])])


def train_neighbor_orders(orders):
    """Only these rows enter the frozen cross-user bank."""
    return orders.loc[orders["split"].eq("train")].sort_values(["user_id", "order_seq"])


def probe_inputs(observed, targets, catalog, rng, n=200):
    """Return one probe, two contexts, and ONE immutable shared pool."""
    obs, tgt = tuple(map(int, observed)), set(map(int, targets))
    basket = set(obs) | tgt
    catalog = np.asarray(catalog)
    if not obs or not tgt or set(obs) & tgt:
        raise ValueError("Probe requires valid disjoint O and T")
    catalog_set = set(catalog)
    if (len(catalog) != len(catalog_set) or not basket <= catalog_set
            or len(catalog) - len(basket) < n - 1 or n < 2):
        raise ValueError("Insufficient catalog support for out-of-basket distractors")
    probe = int(rng.choice(sorted(tgt)))
    # Sample uniformly without replacing, without shuffling the entire catalog per order.
    distractors = set()
    pool = [probe]
    while len(pool) < n:
        for item in rng.choice(catalog, size=min(n - len(pool) + 8, len(catalog)), replace=False):
            item = int(item)
            if item not in basket and item not in distractors:
                distractors.add(item)
                pool.append(item)
                if len(pool) == n:
                    break
    rng.shuffle(pool)
    return probe, obs, (*obs, *sorted(tgt - {probe})), tuple(pool)


def lind_mehlum(beta_linear, beta_quadratic, covariance, lower, upper, df):
    """Intersection-union test of positive lower and negative upper slopes."""
    vertex = -beta_linear / (2 * beta_quadratic) if beta_quadratic else None
    inside = vertex is not None and np.isfinite(vertex) and lower < vertex < upper
    covariance = np.asarray(covariance)

    def endpoint(x, side):
        v = np.array([1, 2*x])
        slope = float(v @ [beta_linear, beta_quadratic])
        variance = float(v @ covariance @ v)
        if not np.isfinite(variance) or variance <= 0 or df < 1:
            return slope, None
        return slope, float(t.sf(side * slope / np.sqrt(variance), df))

    left, p_left = endpoint(lower, 1)
    right, p_right = endpoint(upper, -1)
    p_value = max(p_left, p_right) if p_left is not None and p_right is not None else None
    return dict(vertex=float(vertex) if vertex is not None and np.isfinite(vertex) else None,
                support_min=float(lower), support_max=float(upper), vertex_in_support=bool(inside),
                lower_slope=left, upper_slope=right, p_lower_positive=p_left, p_upper_negative=p_right,
                p_value=p_value, inverted_u_supported=bool(beta_quadratic < 0 and inside
                                                           and p_value is not None and p_value < .05))


def target_sets(focal, histories=None, stats=None):
    targets = [set(map(int, x)) for x in focal["target_items"]]
    if any(not x for x in targets) or any(len(x) != n for x, n in zip(targets, focal["n_target"])):
        raise ValueError("Invalid or empty target set")
    if histories is None:
        return {"all": targets}
    repeat = [x.intersection(histories[u]) for x, u in zip(targets, focal["user_id"], strict=True)]
    high = [{i for i in x if stats.high_pop_mask[i]} for x in targets]
    return dict(zip(STRATA, (targets, repeat, [x-y for x, y in zip(targets, repeat)],
                             high, [x-y for x, y in zip(targets, high)])))


def score_slates(slates, focal, targets, cats, budgets=(10,)):
    """Score each stored list once; shorter budgets are fixed-slate prefixes."""
    expected = index_of(focal)
    n = len(focal)
    scored = {}
    metrics = ("hits", "recall", "covered_categories", "catcov", "complete", "ndcg")
    for method, group in slates.groupby("method", sort=False):
        group = group.set_index(KEYS, verify_integrity=True).reindex(expected)
        available = tuple(k for k in budgets if group["k"].ge(k).all()
                          and group["slate"].str.len().ge(k).all())
        if not available:
            raise ValueError(f"No requested slot budgets for {method}")
        for stratum, sets in targets.items():
            ks = available if stratum == "all" else (10,)
            out = {k: np.full((n, len(metrics)), np.nan) for k in ks}
            for i, (slate, target) in enumerate(zip(group["slate"], sets, strict=True)):
                if not target:
                    continue
                n_t, n_c = len(target), len({cats[j] for j in target})
                hit, hit_cats, first, offset = 0, set(), 0, 0
                for k in ks:
                    for rank, item in enumerate(slate[offset:k], offset + 1):
                        if item in target:
                            hit += 1
                            hit_cats.add(cats[item])
                            first = first or rank
                    offset = k
                    ndcg = (1 / np.log2(first + 1) if first else 0) if n_t == 1 else np.nan
                    out[k][i] = hit, hit/n_t, len(hit_cats), len(hit_cats)/n_c, hit == n_t, ndcg
            for k, values in out.items():
                scored[stratum, method, k] = pd.DataFrame(values, columns=metrics, index=expected)
    return scored


def matrix(scored, metric, methods=FORMAL, stratum="all", k=10):
    return pd.DataFrame({m: scored[stratum, m, k][metric] for m in methods})


def table5a(scored, focal, ceiling, multiseed=None):
    methods = (*FORMAL, *CONTROLS)
    rec, cov = (matrix(scored, metric, methods) for metric in ("recall", "catcov"))
    users = focal["user_id"].to_numpy()
    eligible = focal["n_target"].le(10).to_numpy()
    point, draws, _ = user_bootstrap(np.column_stack((rec, cov)), users)
    rows = []
    for i, method in enumerate(methods):
        main = scored["all", method, 10]
        row = dict(method=method, level=(LEVELS | CONTROLS)[method], is_control=method in CONTROLS,
                   seed=SEED, n_orders=len(focal), complete_eligible_share=eligible.mean(),
                   complete_at_10=main["complete"].to_numpy()[eligible].mean() if eligible.any() else None,
                   hits=main["hits"].mean(), covered_categories=main["covered_categories"].mean(),
                   repeat_recall=scored["repeat", method, 10]["recall"].mean(),
                   explore_recall=scored["new_explore", method, 10]["recall"].mean(),
                   seed_scope=("single seed=13 (L5)" if method in L5 else
                               "frozen pool (not a fitted method)" if method == "Pool-prefix@10" else
                               "seed=13 reported; training SD from seeds 13/29/47 if available"))
        for metric, j in (("recall", i), ("catcov", len(methods) + i)):
            ci = interval(point[j], draws[:, j])
            row[metric] = ci["estimate"]
            row.update({f"{metric}_user_{k}": ci[k] for k in ("ci_low", "ci_high")})
            row[f"{metric}_training_seed_sd"] = (
                multiseed.loc[method, f"{metric}_sd"]
                if method not in L5 and multiseed is not None and method in multiseed.index else None
            )
        rows.append(row)
    if ceiling["n_orders"] != len(focal):
        raise ValueError("Ceiling denominator does not match the test cohort")
    rows.append(dict(method="Pool-Ceiling@10", level="Ceiling", is_control=True, n_orders=len(focal),
                     complete_eligible_share=eligible.mean(), seed_scope="theoretical pool bound",
                     target_in_pool_rate=ceiling["target_in_pool_rate"],
                     **{m: ceiling[f"attainable_{m}_k10"] for m in
                        ("hits", "recall", "covered_categories", "catcov")}))
    return formal_ranks(pd.DataFrame(rows)), rank_intervals(rec, cov, users)


def composition_table(scored, focal, sets):
    output = []
    users = focal["user_id"].to_numpy()
    pools = [set(pool) for pool in focal["candidate_pool"]]
    for stratum, targets in sets.items():
        idx = np.array([bool(x) for x in targets])
        rec, cov = (matrix(scored, m, stratum=stratum).iloc[idx] for m in ("recall", "catcov"))
        ranks = rank_intervals(rec, cov, users[idx])
        fields = {key: stats["estimate"] for key, stats in ranks.items()}
        fields.update({f"{key}_{ci}": stats[ci] for key, stats in ranks.items()
                       for ci in ("ci_low", "ci_high", "valid_draws")})
        sizes = [len(x) for x in targets if x]
        capture = [len(x & p)/len(x) for x, p in zip(targets, pools, strict=True) if x]
        for metric, mat in (("recall", rec), ("catcov", cov)):
            names = [f"{a} - {b}" for a, b in FOCAL]
            diffs = np.column_stack([mat[a] - mat[b] for a, b in FOCAL])
            for pair, ci in paired_rows(diffs, users[idx], names).items():
                output.append(dict(stratum=stratum, pair=pair, metric=metric, family=f"table6_{metric}",
                                   n_orders=sum(idx), eligible_order_share=idx.mean(), seed=SEED,
                                   l5_rank_input_seed_count=1,
                                   mean_target_subset_size=np.mean(sizes) if sizes else None,
                                   mean_full_target_size=focal.loc[idx, "n_target"].mean() if sizes else None,
                                   pool_capture_rate=np.mean(capture) if capture else None,
                                   inference=BOOT, n_resamples=N_BOOT, **fields, **ci))
    adjust_rows(output)
    return pd.DataFrame(output)


def _hit_bin(hits, h):
    return hits >= 6 if h == 6 else hits == h


def fig5_paths(dataset):
    return {
        **{stem: Path(f"outputs/tables/{dataset}/{stem}_{dataset}.csv") for stem in FIG5_TABLES},
        **{f"{stem}_png": Path(f"outputs/figures/{dataset}/{stem}_{dataset}.png") for stem in FIG5_FIGURES},
    }


def _distribution_moments(x, prefix=""):
    supported = len(x) > 0
    quantiles = np.quantile(x, [.05, .25, .5, .75, .95]) if supported else [None]*5
    # The count PMF is descriptive (population SD); retain the legacy CatCov sample SD.
    ddof = 1 if prefix else 0
    fields = dict(mean=x.mean() if supported else None, sd=x.std(ddof=ddof) if len(x) > ddof else None,
                  pct_positive=100*np.mean(x > 0) if supported else None,
                  pct_zero=100*np.mean(x == 0) if supported else None,
                  pct_negative=100*np.mean(x < 0) if supported else None,
                  **dict(zip(("p05", "p25", "p50", "p75", "p95"), quantiles, strict=True)))
    return {prefix + k: v for k, v in fields.items()}


def conditional_tables(scored, focal):
    names = ("BCT", "Coverage-Greedy", "AR-Gen")
    hit, covered, cov = (matrix(scored, m, names) for m in ("hits", "covered_categories", "catcov"))
    if (not np.isfinite(covered).all().all() or not covered.mod(1).eq(0).all().all()
            or not (covered.ge(0) & covered.le(hit)).all().all()):
        raise ValueError("Covered categories must be integer counts between zero and item hits")
    users = focal["user_id"].to_numpy()
    conditional, equal, distribution, pmf = [], [], [], []
    for method in names:
        for h in range(1, 7):
            idx = _hit_bin(hit[method], h)
            conditional.append(dict(method=method, h=h, n_orders=int(idx.sum()),
                                    covered_categories=covered.loc[idx, method].mean(),
                                    catcov=cov.loc[idx, method].mean()))
    for a, b in EQUAL:
        pair = f"{a} - {b}"
        delta = (covered[a] - covered[b]).to_numpy(dtype=int)
        delta_cov = (cov[a] - cov[b]).to_numpy()
        exact_equal = hit[a].eq(hit[b]).to_numpy()
        for h in (None, *range(7)):
            # In the 6+ bin, h_A and h_B must still be exactly equal.
            idx = np.ones(len(hit), dtype=bool) if h is None else exact_equal & _hit_bin(hit[b], h).to_numpy()
            x, y = delta[idx], delta_cov[idx]
            stratum = "all_orders" if h is None else "equal_hits_6+" if h == 6 else f"equal_hits_{h}"
            distribution.append(dict(pair=pair, stratum=stratum, n_orders=len(x),
                                     metric="delta_covered_categories",
                                     **_distribution_moments(x), **_distribution_moments(y, "catcov_")))
            if len(x):
                lo, hi = int(x.min()), int(x.max())
                for value, count in enumerate(np.bincount(x - lo, minlength=hi - lo + 1), lo):
                    pmf.append(dict(pair=pair, stratum=stratum, delta_covered_categories=value,
                                    count=int(count), share=count/len(x), n_orders=len(x)))
            if h is not None and h > 0:
                ci = paired_rows(np.column_stack([x, y]), users[idx], ["count", "catcov"], seed=SEED)
                eligible = int((_hit_bin(hit[a], h) | _hit_bin(hit[b], h)).sum())
                equal.append(dict(pair=pair, h=h, n_orders=len(x), n_either_hits_bin=eligible,
                                  tie_share=len(x)/eligible if eligible else None, tie_share_all=len(x)/len(hit),
                                  metric="delta_covered_categories", family="fig5_equal_hits_covered_categories",
                                  inference=BOOT, n_resamples=N_BOOT, bootstrap_seed=SEED, **ci["count"],
                                  **{f"catcov_{k}": v for k, v in ci["catcov"].items() if k != "n_users"}))
    adjust_rows(equal)
    adjust_rows(equal, p_key="catcov_p_value", out_key="catcov_p_holm")
    return (pd.DataFrame(conditional), pd.DataFrame(equal), pd.DataFrame(distribution),
            pd.DataFrame(pmf, columns=["pair", "stratum", "delta_covered_categories", "count", "share", "n_orders"]))


def slot_budget_table(scored, focal):
    rows = []
    sizes = focal["n_target"].to_numpy()
    for method in FORMAL:
        for k in BUDGETS:
            if method in L5 and k > 10:
                continue
            key = ("all", method, k)
            if key not in scored:
                continue
            scores = scored[key]
            common, native = sizes <= 5, sizes <= k
            rows.append(dict(method=method, level=LEVELS[method], k=k, n_orders=len(focal),
                             seed=SEED, maximum_k=10 if method in L5 else 20,
                             diffusion_horizon_M=20 if method in ("DMSG-H", "DDBC-H") else None,
                             recall=scores["recall"].mean(), catcov=scores["catcov"].mean(),
                             covered_categories=scores["covered_categories"].mean(),
                             complete_common_le5=scores["complete"].to_numpy()[common].mean() if common.any() else None,
                             complete_native_le_k=scores["complete"].to_numpy()[native].mean() if native.any() else None,
                             n_common_le5=int(common.sum()), n_native_le_k=int(native.sum()),
                             budget_policy="prefix of stored fixed M=20 decode" if method in ("DMSG-H", "DDBC-H")
                             else "prefix of stored slate"))
    return pd.DataFrame(rows)


def table7(val_scores, test_scores, test_users, methods_sets, n_selection):
    rows = []
    for methods in methods_sets:
        label = {10: "L0-L3", 14: "L0-L4", 18: "All 18"}[len(methods)]
        selected = {m: matrix(val_scores, m, methods).mean().idxmax() for m in ("recall", "catcov")}
        for metric in ("recall", "catcov"):
            m = matrix(test_scores, metric, methods)
            a, b = selected["catcov"], selected["recall"]
            ci = paired_rows((m[a] - m[b]).to_numpy(), test_users, [metric])[metric]
            rows.append(dict(candidate_set=label, n_methods=len(methods), val_role="selection",
                             n_selection_orders=n_selection, chosen_by_val_catcov=a, chosen_by_val_recall=b,
                             seed=SEED, l5_single_seed_in_candidate_set=len(methods) == 18,
                             metric=metric, test_catcov_selected_mean=m[a].mean(),
                             test_recall_selected_mean=m[b].mean(), inference=BOOT,
                             n_resamples=N_BOOT, family=f"table7_{metric}", **ci))
    adjust_rows(rows)
    return pd.DataFrame(rows)


def table5b(slates, focal, cats):
    if not focal["n_target"].eq(1).all():
        raise ValueError("Table 5B requires native leave_one single-item targets")
    out = score_slates(slates, focal, target_sets(focal), cats)
    rec, ndcg = (matrix(out, m) for m in ("recall", "ndcg"))
    points, draws, n = user_bootstrap(np.column_stack((rec, ndcg)), focal["user_id"])
    rows = []
    for j, method in enumerate(FORMAL):
        row = dict(method=method, level=LEVELS[method], seed=SEED, n_users=n, n_orders=len(focal),
                   l5_single_seed=method in L5, n_resamples=N_BOOT)
        for metric, i in (("hr", j), ("ndcg", j + len(FORMAL))):
            ci = interval(points[i], draws[:, i])
            row.update({f"{metric}_at_10": ci["estimate"],
                        **{f"{metric}_{key}": ci[key] for key in ("ci_low", "ci_high")}})
        rows.append(row)
    return pd.DataFrame(rows)


def paired_structure(scored, features):
    cov, rec, counts = (matrix(scored, metric, ("Coverage-Greedy", "BCT", "AR-Gen"))
                        for metric in ("catcov", "recall", "covered_categories"))
    aligned = features.set_index(KEYS, verify_integrity=True).loc[cov.index].reset_index()
    frames = []
    for a, b in FOCAL:
        dc = (cov[a] - cov[b]).to_numpy()
        dr = (rec[a] - rec[b]).to_numpy()
        reversal = dr * dc < 0
        if (aligned["target_concentration"].eq(0) & reversal).any():
            raise ValueError("Metric reversal with all distinct target categories")
        frames.append(aligned.assign(
            pair=f"{a} - {b}", delta_catcov=dc, reversal=reversal.astype(int),
            tie=((dc == 0) | (dr == 0)).astype(int), delta_covered_categories=(counts[a]-counts[b]).to_numpy(),
            recall_a=rec[a].to_numpy(), recall_b=rec[b].to_numpy(),
            catcov_a=cov[a].to_numpy(), catcov_b=cov[b].to_numpy(),
        ))
    return pd.concat(frames, ignore_index=True)


def structure_table(paired):
    import statsmodels.api as sm
    from slate_basket.analysis.study2_structure import CONTROLS as COVARIATES, _full_rank_design

    rows = []
    for pair, frame in paired.groupby("pair", sort=False):
        users = frame["user_id"]
        df = users.nunique() - 1
        common = dict(pair=pair, n_users=df+1, n_orders=len(frame),
                      reversal_rate=frame["reversal"].mean(), tie_rate=frame["tie"].mean(),
                      mean_catcov_gain=frame["delta_catcov"].mean())
        for outcome, ci in paired_rows(
            frame[["delta_catcov", "reversal", "delta_covered_categories"]], users,
            ["delta_catcov", "reversal", "delta_covered_categories"],
        ).items():
            rows.append(dict(**(common | ci), panel="paired_mean", term="mean", outcome=outcome,
                             family=f"table8_boot_{outcome}", inference=BOOT, n_resamples=N_BOOT))
        for outcome, panel, term_sets in (
            ("reversal", "A", [("target_concentration",)]),
            ("delta_catcov", "B", [("cat_share", "cat_share_sq"), ("basket_size", "basket_size_sq")]),
            ("delta_covered_categories", "C", [("cat_share", "cat_share_sq"), ("basket_size", "basket_size_sq")]),
        ):
            for main_terms in term_sets:
                size_model = main_terms[0] == "basket_size"
                rhs = frame.assign(basket_size_sq=frame["basket_size"]**2)
                terms = (*main_terms, *COVARIATES)
                intercept = pd.Series(1., index=frame.index, name="intercept").to_frame()
                fixed = (intercept if size_model else pd.concat([intercept, pd.get_dummies(
                    frame["n_target"], prefix="size", drop_first=True, dtype=float)], axis=1))
                design = _full_rank_design(fixed, rhs[list(terms)].astype(float))
                fit = (sm.OLS(frame[outcome].astype(float), design).fit(
                    cov_type="cluster", cov_kwds={"groups": users}, use_t=True
                ) if df > 0 and len(frame) > design.shape[1] else None)
                fields = dict(**common, panel=panel, outcome=outcome, model=main_terms[0],
                              target_size_fixed_effects=not size_model, n_resamples=0,
                              inference="user-clustered SE (LPM)" if panel == "A" else "user-clustered SE (OLS)")
                for term in ("intercept", *terms):
                    row = dict(**fields, term=term, family=f"table8_{panel}_{main_terms[0]}_terms",
                               estimable=fit is not None and term in design)
                    # The intercept is a nuisance term, not part of the planned term family.
                    if term == "intercept":
                        row["family"] = None
                    if row["estimable"]:
                        coef, se = float(fit.params[term]), float(fit.bse[term])
                        width = t.ppf(.975, df) * se
                        row.update(estimate=coef, se=se, ci_low=coef-width, ci_high=coef+width,
                                   p_value=float(2*t.sf(abs(coef/se), df)) if se > 0 else None)
                    rows.append(row)
                if len(main_terms) == 2:
                    linear, square = main_terms
                    lo, hi = rhs[linear].min(), rhs[linear].max()
                    supported = dict(support_min=float(lo), support_max=float(hi), inverted_u_supported=False)
                    if fit is not None and set(main_terms) <= set(design):
                        supported = lind_mehlum(fit.params[linear], fit.params[square],
                                                fit.cov_params().loc[list(main_terms), list(main_terms)], lo, hi, df)
                    rows.append(dict(**fields, term="inverted_u_endpoint_IUT",
                                     family=f"table8_{panel}_inverted_u", **supported))
    adjust_rows([row for row in rows if row["family"] is not None])
    for row in rows:
        if row["term"] == "inverted_u_endpoint_IUT":
            row["inverted_u_holm_supported"] = bool(row["inverted_u_supported"] and row["p_holm"] < .05)
    return pd.DataFrame(rows)


def fit_frozen_neighbor_bank(orders, stats):
    from slate_basket.models.l0_frequency.tifu_knn import TIFUKNNRecommender

    model = TIFUKNNRecommender(stats, stats.n_items, k_neighbors=100)
    model.fit(train_neighbor_orders(orders))
    return model


def frozen_tifu_slates(orders, focal, stats, *, batch_size=64):
    """Freeze cross-user bank only; retain the default user's personal train+val vector."""
    import time
    from scipy.sparse import csr_matrix

    bank = fit_frozen_neighbor_bank(orders, stats)
    n_users = bank.user_matrix_raw.shape[0]
    k_nn = min(bank.k_neighbors, n_users-1)
    relevant = set(focal["user_id"])
    hist = orders.loc[orders["split"].isin(("train", "val")) & orders["user_id"].isin(relevant)]
    baskets = hist.sort_values(["user_id", "order_seq"]).groupby("user_id", sort=False)["items"].agg(list)
    output, latencies = [], []
    for start in range(0, len(focal), batch_size):
        before = time.perf_counter()
        batch = focal.iloc[start:start+batch_size]
        rows, cols, weights, personal = [], [], [], []
        for i, row in enumerate(batch.itertuples(index=False)):
            query = bank._compute_user_vec(baskets.loc[row.user_id])
            for item in row.observed_items:
                query[item] = query.get(item, 0.) + bank.obs_weight
            values = np.fromiter(query.values(), dtype=np.float32)
            norm = float(np.linalg.norm(values))
            if norm > 0:
                rows.extend([i]*len(query))
                cols.extend(query)
                weights.extend(values * (1.0 / norm))
            personal.append(query)
        qmat = csr_matrix((np.array(weights, dtype="float32"), (rows, cols)),
                          shape=(len(batch), stats.n_items))
        sim = (qmat @ bank.user_matrix_norm_T).toarray()
        for i, row in enumerate(batch.itertuples(index=False)):
            pool = np.asarray(row.candidate_pool, dtype=np.int32)
            own = bank.user_to_row.get(str(row.user_id))
            if own is not None:
                sim[i, own] = -1.
            neighbor_scores = np.zeros(len(pool), dtype=np.float32)
            if k_nn > 0:
                idx = np.argpartition(sim[i], -k_nn)[-k_nn:]
                w = np.maximum(sim[i, idx], 0.)
                if w.sum() > 0:
                    neighbor_scores = w @ bank.user_matrix_raw[idx][:, pool].toarray() / w.sum()
            p = np.fromiter((personal[i].get(item, 0.) for item in pool), dtype=np.float32)
            blended = bank.alpha*p + (1-bank.alpha)*neighbor_scores
            indices = np.lexsort((pool, -stats.item_order_counts[pool], -blended))
            output.append(pool[indices[:10]].tolist())
        latencies.extend([(time.perf_counter() - before) * 1000 / len(batch)] * len(batch))
    return focal[KEYS].assign(method="TIFU-KNN-frozen-train-bank", k=10, slate=output, latency_ms=latencies)


def tifu_table(scored, frozen, focal):
    base, alt = "TIFU-KNN", "TIFU-KNN-frozen-train-bank"
    rows = []
    for stratum in ("all", "repeat", "new_explore"):
        for metric in ("recall", "catcov"):
            a, b = (s[stratum, m, 10][metric].to_numpy() for s, m in ((frozen, alt), (scored, base)))
            valid = np.isfinite(b)
            if not np.array_equal(valid, np.isfinite(a)):
                raise ValueError("Unpaired TIFU scoring denominators")
            ci = paired_rows((a-b)[valid], focal.loc[valid, "user_id"], [metric])[metric]
            rows.append(dict(stratum=stratum, metric=metric, n_orders=int(valid.sum()), seed=SEED,
                             frozen_train_bank_mean=a[valid].mean() if valid.any() else None,
                             default_train_val_bank_mean=b[valid].mean() if valid.any() else None,
                             query_history="train+val in both arms", contrast="frozen - default",
                             inference=BOOT, n_resamples=N_BOOT, family="tifu_sensitivity", **ci))
    adjust_rows(rows)
    return pd.DataFrame(rows)


GAP_SETTINGS = ("instacart_three_extra_masks", "instacart_retriever_no_bct",
                "instacart_pool_500", "instacart_sequential_masking")


def sec9_receipt(root, setting):
    summary = json.loads((root / "outputs/tables/table11_robustness_summary.json").read_text())
    receipt = summary["settings"][setting]
    if receipt["seed"] != SEED or not receipt["appendix_c1_passed"]:
        raise ValueError(f"No valid seed-{SEED} sec9 evidence for {setting}")
    return receipt


def sec9_inputs(root, receipt, methods):
    dataset = receipt["dataset"]
    sources = receipt["sources"]
    slate_path = Path(sources.get("evaluated_slates") or sources["base_slates"])
    stored = parquet_rows(slate_path, split="test",
                          masks=receipt["masks"], methods=methods)
    require_metadata(stored, dataset=dataset, seed=SEED, pool_id=receipt["pool_tag"])
    masks = parquet_rows(proc_path(root, dataset) / "masks.parquet", split="test", masks=receipt["masks"])
    keys = stored[KEYS].drop_duplicates()
    focal = keys.merge(masks, on=KEYS, how="left", validate="one_to_one", indicator=True)
    if (not focal["_merge"].eq("both").all() or len(focal) != receipt["n_masked_orders"]
            or focal["user_id"].nunique() != receipt["n_users"]):
        raise ValueError("Original Section 9 cohort does not match its receipt")
    check_slate_cohort(stored, focal, methods)
    return focal.drop(columns="_merge").sort_values(KEYS).reset_index(drop=True), stored


def table11_guide(root):
    folder = root / "outputs/tables"
    base = pd.read_csv(folder / "table11_robustness.csv").assign(
        source="Section 9 (existing)", inference="paired user-cluster bootstrap (existing CI)", n_resamples=N_BOOT
    )
    extra = []
    for setting, orig in base.groupby("setting", sort=False):
        if not {"AR-Gen", "Coverage-Greedy"} <= set(orig["name"]):
            continue
        receipt = sec9_receipt(root, setting)
        focal, stored = sec9_inputs(root, receipt, ("AR-Gen", "Coverage-Greedy"))
        items = pd.read_parquet(proc_path(root, receipt["dataset"]) / "items.parquet")
        cats = items.set_index("item_idx")[receipt["category_column"]].to_dict()
        scores = score_slates(stored, focal, target_sets(focal), cats)
        cc = matrix(scores, "catcov", ("AR-Gen", "Coverage-Greedy"))
        ci = paired_rows(cc["AR-Gen"] - cc["Coverage-Greedy"], focal["user_id"], ["pair"])["pair"]
        fields = orig.iloc[0].to_dict()
        extra.append(dict(fields, kind="contrast", name="AR-Gen - Coverage-Greedy", metric="CatCov@10",
                          family="table11_ar_vs_coverage_catcov", source="Step 8",
                          inference=BOOT, n_resamples=N_BOOT, **ci))
    adjust_rows(extra)
    arms = folder / "instacart/table11_calibration_arms.csv"
    if arms.exists():
        info = base.loc[base["setting"].eq("instacart_main")].iloc[0].to_dict()
        for row in pd.read_csv(arms).to_dict("records"):
            if (row["appendix_c1"] != "PASS" or row["n_orders"] != info["n_users"]
                    or "uncalibrated_m_formula" not in (row["method"], row["reference"])):
                continue
            method = row["comparison"] == "method"
            name = row["method"] if method else f'{row["method"]} - {row["reference"]}'
            for score, metric in (("recall", "Recall@10"), ("catcov", "CatCov@10")):
                extra.append(dict(info, setting="instacart_uncalibrated_m_formula",
                                  kind="method" if method else "contrast",
                                  name=name,
                                  metric=metric, estimate=row[score], ci_low=row[f"{score}_ci_low"],
                                  ci_high=row[f"{score}_ci_high"], source="Step 6",
                                  inference="paired user-cluster bootstrap", n_resamples=N_BOOT))
    for setting in GAP_SETTINGS:
        # Pilot and smoke files are never upgraded to full-cohort robustness cells.
        path = folder / "instacart" / f"table11_l5_gaps_{setting}_full.csv"
        receipt_path = path.with_suffix(".json")
        if not path.exists() or not receipt_path.exists():
            continue
        rows = pd.read_csv(path)
        receipt = json.loads(receipt_path.read_text())
        orig = base.loc[base["setting"].eq(setting)].iloc[0]
        required = dict(setting=setting, dataset="instacart", name="LLM-SID-Gen", kind="method",
                        seed=SEED, appendix_c1_passed=True, n_users=orig["n_users"],
                        n_masked_orders=orig["n_masked_orders"], pool_tag=orig["pool_tag"],
                        cohort="full", taxonomy=orig["taxonomy"], pool_size=orig["pool_size"], k=10)
        require_metadata(rows, **required)
        if len(rows) != 2 or set(rows["metric"]) != {"Recall@10", "CatCov@10"} or not (
            receipt["appendix_c1_passed"] and receipt["cohort"] == "full"
            and receipt["setting"] == setting and receipt["n_users"] == orig["n_users"]
            and receipt["n_orders"] == orig["n_masked_orders"]
            and Path(receipt["slates"]).is_file()
        ):
            raise ValueError(f"Incomplete or unverified L5 robustness cell: {path}")
        for output, stamp in receipt["artifacts"].items():
            m = (root / output).stat()
            if [m.st_size, m.st_mtime_ns] != stamp:
                raise ValueError(f"Section 9 L5 gap receipt no longer matches {output}")
        extra.extend(rows.to_dict("records"))
    result = pd.concat([base, pd.DataFrame(extra)], ignore_index=True)
    result["reporting_role"] = np.select(
        [result["dataset"].eq("online_retail_ii") & result["metric"].eq("Recall@10"),
         result["dataset"].eq("online_retail_ii") & result["metric"].eq("CatCov@10")],
        ["OR2 primary Recall", "OR2 secondary pseudo-category CatCov"], default="native taxonomy",
    )
    result["or2_primary_recall"] = result["estimate"].where(result["reporting_role"].eq("OR2 primary Recall"))
    result["or2_pseudo_category_catcov"] = result["estimate"].where(
        result["reporting_role"].eq("OR2 secondary pseudo-category CatCov")
    )
    return result
