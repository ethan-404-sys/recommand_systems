"""Stage A1: read-only recomputation on frozen slates; publish tables under outputs/tables/stage_a."""

from __future__ import annotations

import argparse
import json
import os
import sys
from fcntl import LOCK_EX, flock
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slate_basket.analysis import guidebook_h1h2 as g
from slate_basket.analysis import stage_a_diagnostics as a
from slate_basket.data.registry import get_dataset_spec
from slate_basket.io import atomic_write_csv, atomic_write_json

SLATE_COLS = [*g.KEYS, "method", "k", "slate", "dataset", "seed", "pool_id"]
SCORE_COLS = [
    *g.KEYS, "candidate_pool", "logprobs", "dataset", "seed", "pool_id", "val_role",
    "decoder", "repetition_penalty",
]
STEP7 = {
    "instacart": "slates_step7_decoder_decomp_step7-ic-2k.parquet",
    "online_retail_ii": "slates_step7_decoder_decomp_step7-or2-full.parquet",
    "complete_journey": "probes/slates_cj_decoder_decomp.parquet",
}
FROZEN_COUNTS = {**{name: get_dataset_spec(name).frozen_test_users for name in g.DATASETS}, "instacart_2k": 2000}
RECEIPT = "stage_a1_receipt.json"
ENDPOINT_RESCUE_RECEIPT_VERSION = 4


def require_count(actual, expected, scope):
    if actual != expected:
        raise ValueError(f"{scope}: expected {expected:,} frozen test orders, found {actual:,}")


def read_rows(path, methods=None, *, split="test", columns=SLATE_COLS):
    return g.parquet_rows(path, split=split, masks=[g.MAIN], methods=methods, columns=columns)


def anchor(root, dataset, cats, expected):
    proc = g.proc_path(root, dataset)
    focal = read_rows(proc / "masks.parquet", columns=[*g.KEYS, "observed_items", "target_items", "n_target"])
    require_count(len(focal), expected, f"{dataset} main test")
    focal = focal.sort_values(g.KEYS, ignore_index=True)
    users = pd.read_parquet(proc / "users.parquet", columns=["user_id", "val_role"])
    if (not users["user_id"].is_unique or users["user_id"].isna().any()
            or not focal["user_id"].is_unique or set(focal["user_id"]) != set(users["user_id"])):
        raise ValueError("Frozen main test must cover exactly one order per eligible user")
    order_keys = ["split", "user_id", "order_id"]
    seq = pd.read_parquet(proc / "orders.parquet", columns=[*order_keys, "order_seq"],
                          filters=[("split", "==", "test")])
    focal = focal.merge(seq, how="left", on=order_keys, validate="one_to_one")
    if focal["order_seq"].isna().any():
        raise ValueError("Frozen test masks without an order sequence")
    return a.SlateCohort(g.attach_pools(focal, g.pool_path(root, dataset)), cats), users


class DatasetRun:
    def __init__(self, root, dataset, counts=FROZEN_COUNTS):
        self.root, self.dataset = root, dataset
        self.proc = g.proc_path(root, dataset)
        self.src = root / "outputs/slates" / dataset
        catalog = pd.read_parquet(self.proc / "items.parquet", columns=[
            "item_idx", "category_id", "coarse_category_id",
        ]).set_index("item_idx", verify_integrity=True)
        if catalog.empty or catalog.isna().any().any() or catalog.index.hasnans:
            raise ValueError("Incomplete frozen category catalog")
        self.cats, self.coarse = catalog["category_id"].to_dict(), catalog["coarse_category_id"].to_dict()
        self.expected_test = counts[dataset]
        self.expected_probe = counts["instacart_2k"] if dataset == "instacart" else self.expected_test
        self.main, self.users = anchor(root, dataset, self.cats, self.expected_test)
        self.focal = self.main.focal
        self.positions = np.arange(len(self.focal))
        self.main_sources = [
            self.proc / f"{name}.parquet" for name in ("masks", "orders", "users", "items")
        ] + [g.pool_path(root, dataset)]
        self.full = self.read_main()
        self.probes, self.funnel, self.taxonomy_pairs, self.rescue_pairs = [], [], [], []
        self.inputs, self.exact_cohorts = [], {}

    def read_main(self):
        ds, src = self.dataset, self.src
        base = (*g.L04, "AR-Static")
        base_path = g.base_path(self.root, ds)
        base_rows = read_rows(base_path, base)
        full = self.main.score(base_rows, base, ds)
        del base_rows
        paths = (["slates_phase4_l5_qwen1p5b_full108k.parquet"] if ds == "instacart" else [
            f"slates_l5_{tag}qwen1p5b_full_{g.POOL}_seed{g.SEED}.parquet" for tag in ("", "covrl_")
        ])
        rows = pd.concat([read_rows(src / p, g.L5) for p in paths], ignore_index=True)
        full.update(self.main.score(rows, g.L5, ds))
        del rows
        prefix = src / "sec6" / f"slates_pool_prefix_{ds}.parquet"
        full.update(self.main.score(read_rows(prefix, [a.PREFIX]), [a.PREFIX], ds))
        self.main_sources.extend([base_path, *(src / p for p in paths), prefix])
        return {m: full[m] for m in (*g.FORMAL, *g.CONTROLS)}

    def record(self, path, family, cohort, status, **extra):
        self.inputs.append(dict(path=str(path.relative_to(self.root)), family=family, cohort=cohort, status=status,
                                **extra))

    def pair(self, family, name, positions, scored, left, right, *, taxonomy=False, cg=False,
             exact=None, prefix=None, stage_rescue=False):
        pair = a.Contrast(family, name, left, right, positions, scored[left], scored[right])
        self.funnel.extend(a.rescue_rows(pair, self.focal, cg=cg, exact=exact))
        if stage_rescue:
            self.funnel.extend(a.stage_rescue_rows(pair, self.main, exact=exact, prefix=prefix))
        self.rescue_pairs.append(pair)
        if taxonomy:
            self.taxonomy_pairs.append(pair)

    def main_funnel(self):
        for method in a.REPRESENTATIVES:
            if method == a.TIFU_CG:
                continue  # comes from Step 20, not the 18 formal methods
            prefix = self.full[a.PREFIX] if method == "LLM-Rerank" else None
            self.funnel.extend(a.funnel_rows(self.main, self.full[method], method,
                                             family="formal", name="test", prefix=prefix))
        self.pair("formal", "test", self.positions, self.full, a.CG, a.BCT,
                  taxonomy=True, cg=True, stage_rescue=True)
        self.pair("formal", "test", self.positions, self.full, "AR-Gen", a.BCT, taxonomy=True)
        self.pair("formal", "test", self.positions, self.full, a.PREFIX, "LLM-Rerank",
                  stage_rescue=True, prefix=self.full[a.PREFIX])

    def tifu_probe(self):
        path = self.src / "probes" / f"slates_tifu_cg_{self.dataset}.parquet"
        if not path.exists():
            for name in ("test", "val_selection"):
                self.record(path, "tifu_cg", name, "missing_input")
            return
        rows = read_rows(path, a.TIFU_ARMS)
        if rows.empty:
            self.record(path, "tifu_cg", "test", "missing_input", reason="no stored test rows")
        else:
            test = self.main.score(rows, a.TIFU_ARMS, self.dataset)
            if not np.array_equal(test[a.TIFU].slots, self.full[a.TIFU].slots):
                raise ValueError("TIFU-CG reference differs from frozen TIFU-KNN slates")
            self.record(path, "tifu_cg", "test", "ok", n_orders=len(self.focal))
            self.probes.append(a.summary_rows(test, self.focal, family="tifu_cg", cohort="test"))
            self.funnel.extend(a.funnel_rows(self.main, test[a.TIFU_CG], a.TIFU_CG, family="tifu_cg", name="test"))
            self.pair("tifu_cg", "test", self.positions, test, a.TIFU_CG, a.TIFU,
                      taxonomy=True, cg=True, stage_rescue=True)

        rows = read_rows(path, a.TIFU_ARMS, split="val", columns=[*SLATE_COLS, "val_role"])
        if rows.empty:
            self.record(path, "tifu_cg", "val_selection", "missing_input", reason="no stored validation rows")
            return
        g.require_metadata(rows, val_role="selection")
        masks = read_rows(self.proc / "masks.parquet", split="val",
                          columns=[*g.KEYS, "observed_items", "target_items", "n_target"])
        selected = g.selection_cohort(masks, self.users).sort_values(g.KEYS, ignore_index=True)
        val = a.SlateCohort(g.attach_pools(selected, g.pool_path(self.root, self.dataset)), self.cats, split="val")
        self.probes.append(a.summary_rows(val.score(rows, a.TIFU_ARMS, self.dataset), val.focal,
                                          family="tifu_cg", cohort="val_selection"))
        self.record(path, "tifu_cg", "val_selection", "ok", n_orders=len(selected))

    def step7_probe(self):
        path = self.src / STEP7[self.dataset]
        name = "pilot2k" if self.dataset == "instacart" else "full"
        if not path.exists():
            self.record(path, "step7", name, "missing_input")
            return None
        rows = read_rows(path, a.STEP7_METHODS)
        manifest = rows.loc[rows["method"].eq(a.D)]
        require_count(len(manifest), self.expected_probe, f"{self.dataset} Step 7/{name}")
        pos = a.ordered_subset(manifest, self.focal, full=name == "full")
        cohort = self.main.take(pos)
        scored = cohort.score(rows, a.STEP7_METHODS, self.dataset)
        self.record(path, "step7", name, "ok", n_orders=len(pos))
        self.probes.append(a.summary_rows(scored, cohort.focal, family="step7", cohort=name))
        d_vs_a = a.ExactReference(scored[a.D].slots, a.D, "different_prefix_and_repetition_policies")
        c_vs_b = a.ExactReference(scored[a.C].slots, a.C, "same_prefix_and_repetition_policies_slot_context_unverified",
                                  prefix_conditioned=True)
        evidence = {a.A: d_vs_a, a.B: c_vs_b,
                    a.C: a.ExactReference(scored[a.C].slots, a.C, prefix_conditioned=True),
                    a.D: a.ExactReference(scored[a.D].slots, a.D)}
        for method in a.STEP7_ARMS:
            self.funnel.extend(a.funnel_rows(
                cohort, scored[method], method, family="step7", name=name, exact=evidence.get(method),
            ))
        self.pair("step7", name, pos, scored, a.D, a.A, exact=d_vs_a, stage_rescue=True)
        self.pair("step7", name, pos, scored, a.C, a.B, exact=c_vs_b, stage_rescue=True)
        self.pair("step7", name, pos, scored, a.D, a.C, taxonomy=True)
        return pos, scored

    def hybrid_probe(self, name, step7):
        probes = self.src / "probes"
        slate_path = probes / f"slates_l3xl5_{self.dataset}_{name}.parquet"
        score_path = probes / f"exact4tok_scores_{name}.parquet"
        raw = read_rows(score_path, columns=SCORE_COLS) if score_path.exists() else None
        if raw is None:
            self.record(score_path, "exact4tok_cache", name, "missing_input")
        methods = (*a.HYBRID_ARMS, a.TIFU, a.CG, a.BCT, a.PREFIX)
        rows = read_rows(slate_path, (*methods, a.TIFU_CG)) if slate_path.exists() else None
        if rows is None:
            self.record(slate_path, "l3xl5", name, "missing_input")
        if raw is None and rows is None:
            return
        manifest = rows.loc[rows["method"].eq(a.TOP)] if rows is not None else raw
        if rows is not None:
            require_count(len(manifest), self.expected_probe, f"{self.dataset} L3×L5/{name}")
        if raw is not None:
            require_count(len(raw), self.expected_probe, f"{self.dataset} exact4tok_cache/{name}")
        pos = a.ordered_subset(manifest, self.focal, full=name == "full")
        if step7 is not None and name == "pilot2k" and not np.array_equal(pos, step7[0]):
            raise ValueError("Step 21 pilot cohort differs from the paired Step 7 pilot")
        if step7 is not None and name == "out_of_pilot2k" and np.intersect1d(pos, step7[0]).size:
            raise ValueError("Held-out probe overlaps the Step 7 pilot")
        if any(np.intersect1d(pos, prior).size for prior in self.exact_cohorts.values()):
            raise ValueError("Exact4Tok pilot and independent probe cohorts overlap")
        self.exact_cohorts[name] = pos
        cohort = self.main.take(pos)
        top = a.cached_topk(raw, cohort, self.dataset) if raw is not None else None
        source = score_path.name
        if raw is not None:
            self.record(score_path, "exact4tok_cache", name, "ok", n_orders=len(pos))
        sid = self.full[a.SID].take(pos)
        if top is not None:
            self.funnel.extend(a.funnel_rows(cohort, sid, a.SID, family="exact4tok_cache", name=name,
                                             exact=a.ExactReference(top, source, "static_vs_deployed_greedy")))
            if step7 is not None and np.array_equal(pos, step7[0]):
                for method, context in ((a.A, "different_prefix_and_repetition_policies"),
                                        (a.B, "different_prefix_policy")):
                    self.funnel.extend(a.funnel_rows(
                        cohort, step7[1][method], method, family="exact4tok_cache", name=name,
                        exact=a.ExactReference(top, source, context),
                    ))
        if rows is None:
            return
        if rows["method"].eq(a.TIFU_CG).any():  # Step 21 stored it only where Step 20 was available at generation
            methods += (a.TIFU_CG,)
        scored = cohort.score(rows, methods, self.dataset)
        if top is not None and not np.array_equal(scored[a.TOP].slots, top):
            raise ValueError("Cached exact ranking disagrees with the stored L3×L5 Top-K slate")
        self.record(slate_path, "l3xl5", name, "ok", n_orders=len(pos))
        self.probes.append(a.summary_rows(scored, cohort.focal, family="l3xl5", cohort=name))
        ranking = a.ExactReference(top, source) if top is not None else None
        for method in a.HYBRID_ARMS:
            self.funnel.extend(a.funnel_rows(cohort, scored[method], method, family="l3xl5", name=name, exact=ranking))
        for method in a.HYBRID_ARMS[1:]:
            self.pair("l3xl5", name, pos, scored, method, a.TOP, cg=True, stage_rescue=True, exact=ranking)
        self.pair("l3xl5", name, pos, {**scored, a.SID: sid}, a.TOP, a.SID, taxonomy=True,
                  stage_rescue=True, exact=a.ExactReference(scored[a.TOP].slots, a.TOP, "static_vs_deployed_greedy"))

    def run(self):
        self.main_funnel()
        self.tifu_probe()
        step7 = self.step7_probe()
        for cohort in (("pilot2k", "out_of_pilot2k") if self.dataset == "instacart" else ("full",)):
            self.hybrid_probe(cohort, step7)

        formal = a.summary_rows(self.full, self.focal, family="formal", cohort="test")
        formal["level"] = formal["method"].map(g.LEVELS | g.CONTROLS)
        formal["formal_member"] = formal["method"].isin(g.FORMAL)
        for metric in a.METRICS:
            keep = formal["formal_member"]
            formal.loc[keep, f"rank_{metric}"] = formal.loc[keep, metric].rank(ascending=False, method="average")
        ranks = a.rank_rows(self.full, self.focal)
        features, train_info = a.taxonomy_features(
            g.read_orders(self.proc, include_val=False), self.focal, self.cats, self.coarse,
        )
        taxonomy, regimes = a.taxonomy_rows(features, self.focal, self.taxonomy_pairs)
        n_sparse = int(features["insufficient_history"].sum())
        cases = a.representative_cases(self.rescue_pairs, self.main)
        probes = pd.concat(self.probes, ignore_index=True) if self.probes else pd.DataFrame(
            columns=["family", "cohort", "method", "n_users", "n_orders", *a.METRICS],
        )
        case_table = pd.DataFrame(cases) if cases else pd.DataFrame(columns=["case", "outcome"])
        return {
            "ndcg_summary": formal, "ndcg_rank_corr": ranks, "ndcg_probes": probes,
            "bad_case_funnel": pd.DataFrame(self.funnel), "bad_case_rescue_cases": case_table,
            "basket_taxonomy": taxonomy,
        }, dict(
            n_orders=len(self.focal), n_users=int(self.focal["user_id"].nunique()), probe_inputs=self.inputs,
            expected_test_orders=self.expected_test, expected_probe_test_orders=self.expected_probe,
            main_inputs=[str(path.relative_to(self.root)) for path in self.main_sources],
            taxonomy=dict(**train_info, regimes=regimes, insufficient_history_orders=n_sparse,
                          insufficient_history_fraction=n_sparse / len(self.focal)),
            n_representative_cases=len(cases),
        )


def publish(stage, out, receipt, updated, *, root, allow_partial_overwrite=False):
    # Serialize the short merge/publish step so disjoint subset jobs cannot lose each other's receipts.
    lock_path = root / "outputs/logs/stage-a1-publish.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        flock(lock, LOCK_EX)
        existing = out / RECEIPT
        legacy = json.loads(existing.read_text(encoding="utf-8"))["datasets"] if existing.exists() else {}
        details = {}
        for dataset in g.DATASETS:
            name = f"stage_a1_receipt_{dataset}.json"
            path = (stage if dataset in updated else out) / name
            if path.exists():
                detail = json.loads(path.read_text(encoding="utf-8"))
                if detail["dataset"] != dataset or detail["stage"] != "A1":
                    raise ValueError(f"Unexpected dataset/stage identity in {path}")
                details[dataset] = detail
            elif dataset in updated:
                raise ValueError(f"Missing staged receipt for {dataset}")
            elif dataset in legacy:
                details[dataset] = legacy[dataset]
        receipt["datasets"] = details
        receipt["updated_datasets"] = list(updated)
        receipt["legacy_endpoint_rescue_datasets"] = [
            dataset for dataset, detail in details.items()
            if dataset not in updated and (detail.get("receipt_version") or 0) < ENDPOINT_RESCUE_RECEIPT_VERSION
        ]
        receipt["definitions"]["rescue"] += (
            " The datasets in legacy_endpoint_rescue_datasets retain the old endpoint target denominator: "
            "baseline misses hit by the exact endpoint."
        )
        receipt["status"] = ("complete_with_missing_inputs" if any(
            detail["status"] == "complete_with_missing_inputs" for detail in details.values()
        ) else "ok")
        if receipt["status"] == "complete_with_missing_inputs" and existing.exists() and not allow_partial_overwrite:
            raise FileExistsError(f"Refusing to replace {existing} with a partial receipt; pass --allow-partial-overwrite")
        atomic_write_json(stage / RECEIPT, receipt, allow_nan=False)
        for artifact in sorted(stage.glob("*.csv")):
            artifact.replace(out / artifact.name)
        for dataset in updated:
            name = f"stage_a1_receipt_{dataset}.json"
            (stage / name).replace(out / name)
        (stage / RECEIPT).replace(out / RECEIPT)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--datasets", default=",".join(g.DATASETS), help="Comma-separated frozen dataset names")
    parser.add_argument("--root", type=Path, default=ROOT, help="Root of the frozen repository layout")
    parser.add_argument("--allow-partial-overwrite", action="store_true",
                        help="Allow incomplete probe inputs to replace the published Stage A1 receipt")
    parser.add_argument("--fixture-cohort-counts", type=json.loads, metavar="JSON",
                        help="Override frozen counts for synthetic fixtures at a separate --root only")
    args = parser.parse_args(argv)
    datasets = [ds.strip() for ds in args.datasets.split(",")]
    if len(set(datasets)) != len(datasets) or not set(datasets) <= set(g.DATASETS):
        parser.error(f"--datasets requires unique names from {', '.join(g.DATASETS)}")
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Run through Slurm, never on the login node")
    root = args.root.resolve()
    counts = FROZEN_COUNTS
    overrides = args.fixture_cohort_counts
    if overrides is not None:
        if root == ROOT:
            parser.error("--fixture-cohort-counts cannot override counts at the real repository root")
        if (not isinstance(overrides, dict) or not overrides.keys() <= counts.keys()
                or any(type(n) is not int or n <= 0 for n in overrides.values())):
            parser.error("--fixture-cohort-counts requires positive integer values for dataset names or instacart_2k")
        counts = counts | overrides
    out = root / "outputs/tables/stage_a"
    if out.resolve() != out:
        parser.error("The Stage A output path must not traverse symlinks")
    out.mkdir(parents=True, exist_ok=True)
    receipt = dict(
        stage="A1", receipt_version=ENDPOINT_RESCUE_RECEIPT_VERSION, seed=g.SEED, mask_id=g.MAIN,
        pool_id=g.POOL, k=a.K,
        n_resamples=g.N_BOOT, bootstrap_seed=g.BOOT_SEED, ci_level=0.95, inference=g.BOOT,
        slurm_job_id=os.environ["SLURM_JOB_ID"],
        definitions=dict(
            ndcg="Binary fixed-slot DCG; ideal uses all hidden targets, including targets outside the pool.",
            funnel="Each target gets one bucket, each order its earliest target bucket. Exact-score stages "
                   "apply to misses only, before the missed-but-category-covered bucket. Every actual hit is "
                   "counted in hit_in_slate; extra hit slots in the same category are measured separately.",
            exact_evidence="Arm C is a sequential prefix-conditioned exact endpoint; Arm D and caches are static "
                           "no-prefix rankings. B/C share policies but may have different realized prefixes "
                           "and no matched per-slot scorer evidence. All exact-versus-greedy evidence is marked "
                           "endpoint_hit_delta_vs_exact4tok, not isolated search loss; see exact_context.",
            rescue="Paired plug-in estimates: gained/lost/tied orders on the declared metric. "
                   "Conditional stage rows use baseline missed targets or baseline orders. "
                   "For dataset receipt version 4 or later, with exact endpoint evidence, the endpoint target "
                   "row counts newly hit targets in that bucket over all baseline in-pool missed targets "
                   "across paired orders (unit: baseline_in_pool_missed_target), not just exact hits. Without endpoint evidence "
                   "or an in-pool miss, that rate is N/A. "
                   "TIFU-CG compares with TIFU-KNN, Coverage-Greedy with BCT, L3×L5 with stored exact Top-K.",
            trip_mission="Proxy: stock_up if observed size / mean train basket size >= 0.5; fill_in otherwise. "
                         "Global train mean fallback when the user has fewer than two train orders.",
            coherence="Train-only category incidence; add one to each 2x2 cell, pair support >= 5. "
                      "Observed coherence averages positive NPMI for distinct category pairs. Cross density "
                      "counts positive distinct-category associations over all observed × target item pairs.",
            replenishment="Order-sequence gaps; near due means ratio in [0.7, 1.5]. User-wide sync is undefined "
                          "with fewer than two recurring categories; observed item/category variants use "
                          "observed entities with at least two train occurrences.",
            strata="Full test quartile cutpoints, ties kept together (fewer nonempty bins allowed); "
                   "Holm across regimes within each source/cohort/dimension/feature/method/reference/metric "
                   "family, counting full-test regimes absent from a probe in family_size. "
                   "Ex-post strata are diagnostic; TIFU validation-selection rows are probe summaries only.",
        ),
    )
    with TemporaryDirectory(prefix=".a1-", dir=out) as tmp:
        stage = Path(tmp)
        for dataset in datasets:
            print(f"Stage A1: {dataset}", flush=True)
            tables, detail = DatasetRun(root, dataset, counts).run()
            detail["artifacts"] = [f"{name}_{dataset}.csv" for name in tables]
            for name, table in tables.items():
                atomic_write_csv(stage / f"{name}_{dataset}.csv", table.assign(dataset=dataset))
            detail["status"] = ("complete_with_missing_inputs" if any(
                row["status"] == "missing_input" for row in detail["probe_inputs"]
            ) else "ok")
            atomic_write_json(stage / f"stage_a1_receipt_{dataset}.json", dict(receipt, dataset=dataset, **detail),
                              allow_nan=False)
        publish(stage, out, receipt, datasets, root=root, allow_partial_overwrite=args.allow_partial_overwrite)
    print(f"Stage A1: {receipt['status']}; {out / RECEIPT}", flush=True)


if __name__ == "__main__":
    main()
