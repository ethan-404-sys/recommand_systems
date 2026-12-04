"""Step 8: frozen L5 inference gaps and Appendix C.2 fixed-pool context probe."""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import runpy
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATASETS = ("instacart", "online_retail_ii", "complete_journey")
MODES = ("l5_selection", "l5_leave_one", "l5_table11_gaps", "appendix_c2_probe")
SETTINGS = ("instacart_three_extra_masks", "instacart_retriever_no_bct",
            "instacart_pool_500", "instacart_sequential_masking")
PROBE_SEED = 202608


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--seed", type=int, choices=(13,), default=13)
    p.add_argument("--setting", choices=SETTINGS, help="One Table 11 setting (default: all four)")
    p.add_argument("--cohort-pilot2k", action="store_true", help="Use the frozen Instacart L5 pilot users")
    p.add_argument("--max-orders", type=int, help="Deterministic smoke cap; C.2 defaults to 2,000 for Instacart")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-idx", type=int, default=0)
    actions = p.add_mutually_exclusive_group()
    actions.add_argument("--merge-shards", action="store_true")
    actions.add_argument("--verify-only", action="store_true")
    p.add_argument("--run-tag", help="Shard namespace; defaults to the Slurm job ID or 'manual'")
    p.add_argument("--device", choices=("cpu", "cuda"), help="C.2 defaults to CPU; L5 requires CUDA")
    p.add_argument("--infer-batch-size", type=int, default=8)
    p.add_argument("--model-dir", type=Path, default=Path("data/models/Qwen2.5-1.5B-Instruct"))
    for kind in ("cat", "sft", "covrl"):
        p.add_argument(f"--{kind}-checkpoint", type=Path, help="Override a frozen adapter directory")
    a = p.parse_args(argv)
    a.device = a.device or ("cpu" if a.mode == MODES[-1] else "cuda")
    if not 1 <= a.num_shards or not 0 <= a.shard_idx < a.num_shards:
        p.error("Use 0 <= shard-idx < num-shards")
    if ((a.merge_shards or a.verify_only) and a.shard_idx != 0 or a.merge_shards and a.num_shards < 2
            or a.infer_batch_size < 1 or a.max_orders is not None and a.max_orders < 1):
        p.error("Invalid merge/verify index, batch size or order cap")
    if a.mode == MODES[2]:
        if a.dataset != "instacart" or a.cohort_pilot2k and a.max_orders is not None:
            p.error("Table 11 gaps require Instacart and only one cohort override")
    elif a.setting or a.cohort_pilot2k:
        p.error("--setting and --cohort-pilot2k are only for l5_table11_gaps")
    if a.mode == MODES[-1] and (a.num_shards != 1 or a.merge_shards):
        p.error("Appendix C.2 uses one process (CPU or one GPU)")
    if a.mode != MODES[-1] and a.device != "cuda":
        p.error("L5 inference requires CUDA (merge and receipt checks do not load models)")
    job = os.environ.get("SLURM_JOB_ID") or os.environ.get("EXPCTL_SLURM_JOB_ID")
    a.run_tag = a.run_tag or (f"job-{job}" if job else "manual")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", a.run_tag):
        p.error("Invalid --run-tag")
    checkpoint = Path("outputs/checkpoints") / a.dataset
    tag = "qwen1p5b_pilot2k_full" if a.dataset == "instacart" else "qwen1p5b_full"
    a.cat_checkpoint = a.cat_checkpoint or checkpoint / f"llm_cat_item_{tag}_seed13"
    a.sft_checkpoint = a.sft_checkpoint or checkpoint / f"llm_sid_gen_{tag}_seed13"
    a.covrl_checkpoint = a.covrl_checkpoint or checkpoint / f"llm_sid_gen_covrl_{tag}_main_N200_seed13"
    a.include_history_counts = False  # Matches all three frozen formal L5 runs.
    return a


@lru_cache
def inference_api():
    # Use the frozen Step 4 loader and audited generation path, without running its CLI.
    return runpy.run_path(str(ROOT / "scripts/11_run_l5_sharded_infer.py"))


def cohort_label(args):
    if args.cohort_pilot2k:
        return "pilot2k"
    return f"smoke{args.max_orders}" if args.max_orders is not None else "full"


def destinations(args, setting):
    tables = ROOT / "outputs/tables" / args.dataset
    slates = ROOT / "outputs/slates" / args.dataset
    label = cohort_label(args)
    if setting:
        slates = slates / "sec9/step8_l5"
        stem = f"table11_l5_gaps_{setting}_{label}"
        return slates / f"slates_{setting}_{label}.parquet", tables / f"{stem}.csv", tables / f"{stem}.json"
    slates = slates / "step8"
    suffix = f"_{args.dataset}" if label == "full" else f"_{args.dataset}_{label}"
    # Smoke output goes to a different directory; it cannot match the Table 7 discovery glob.
    if label != "full":
        slates /= "smoke"
    stem = f"table5b_18{suffix}" if args.mode == MODES[1] else f"step8_{args.mode}{suffix}"
    return slates / f"slates_{args.mode}{suffix}.parquet", tables / f"{stem}.csv", tables / f"{stem}.json"


def split_slice(focal, count, idx):
    if count > len(focal):
        raise ValueError("More shards than focal mask keys")
    return focal.iloc[len(focal)*idx//count:len(focal)*(idx+1)//count].reset_index(drop=True)


def focal_orders(args, setting, g):
    import numpy as np
    import pandas as pd

    proc = g.proc_path(ROOT, args.dataset)
    users = pd.read_parquet(proc / "users.parquet", columns=["user_id", "val_role"])
    if setting:
        receipt = g.sec9_receipt(ROOT, setting)
        focal, _ = g.sec9_inputs(ROOT, receipt, ("BCT",))
        tag, size, pool_src = receipt["pool_tag"], receipt["pool_size"], Path(receipt["pool_path"])
    else:
        receipt = None
        split = "val" if args.mode == MODES[0] else "test"
        mask = "leave_one" if args.mode == MODES[1] else g.MAIN
        focal = g.parquet_rows(proc / "masks.parquet", split=split, masks=[mask])
        if split == "val":
            focal = g.selection_cohort(focal, users)
        elif not focal["user_id"].is_unique or set(focal["user_id"]) != set(users["user_id"]):
            raise ValueError(f"Native {mask} must contain all eligible test orders")
        tag, size, pool_src = g.POOL, 200, g.pool_path(ROOT, args.dataset)
    focal = focal.sort_values(g.KEYS).reset_index(drop=True)
    g.index_of(focal)
    full = focal["user_id"].nunique()
    if args.cohort_pilot2k:
        pilot = ROOT / "outputs/slates/instacart/slates_l5_qwen1p5b_pilot2k_full_main_N200_seed13_n2000.parquet"
        keys = g.parquet_rows(pilot, split="test", masks=[g.MAIN], methods=["LLM-SID-Gen"], columns=g.KEYS)
        g.index_of(keys)
        if len(keys) != 2000 or not keys["user_id"].isin(focal["user_id"]).all():
            raise ValueError("Stored pilot keys do not match the Section 9 cohort")
        keys = keys.drop(columns="mask_id")
        focal = focal.merge(keys, on=keys.columns.tolist(), how="inner", validate="many_to_one")
        if len(focal) != 2000 * len(receipt["masks"]):
            raise ValueError("Stored pilot lost original Section 9 order/mask keys")
    else:
        cap = args.max_orders or (2000 if args.mode == MODES[-1] and args.dataset == "instacart" else full)
        if cap < full:
            selected = np.random.default_rng(PROBE_SEED).choice(focal["user_id"].unique(), cap, replace=False)
            focal = focal.loc[focal["user_id"].isin(selected)]
    return focal.reset_index(drop=True), tag, size, pool_src, receipt, full


def allowed_histories(proc, focal, *, selection):
    """Stream only pre-focal baskets; no validation basket enters a selection prompt or retriever."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    histories = {uid: {} for uid in focal["user_id"]}
    source = pq.ParquetFile(proc / "orders.parquet")
    users = pa.array(list(histories), type=source.schema_arrow.field("user_id").type)
    for batch in source.iter_batches(columns=["split", "user_id", "items"]):
        allowed = pc.equal(batch[0], "train")
        if not selection:
            allowed = pc.or_(allowed, pc.equal(batch[0], "val"))
        batch = batch.filter(pc.and_(allowed, pc.is_in(batch[1], value_set=users)))
        for user, items in zip(batch[1].to_pylist(), batch[2].to_pylist(), strict=True):
            h = histories[user]
            for item in items:
                h[item] = h.get(item, 0) + 1
    if any(not x for x in histories.values()):
        raise ValueError("Eligible order missing pre-focal history")
    return histories


def selection_pools(focal, path, histories, items, args, g):
    import numpy as np
    import pandas as pd
    from slate_basket.data.statistics import load_training_statistics
    from slate_basket.models.l1_independent.bct import BCTRecommender
    from slate_basket.retrieval.pool_builder import build_candidate_pool_for_order

    cols = [*g.KEYS, "pool_id", "candidate_pool"]
    # The canonical Step 2 pool already uses train-only personal/global statistics on val
    # and the frozen seed-13 retriever. Reuse its exact order for paired Table 7.
    native = g.parquet_rows(path, split="val", masks=[g.MAIN], columns=cols) if path.exists() else pd.DataFrame(columns=cols)
    g.require_metadata(native, pool_id=g.POOL)
    features = focal[[*g.KEYS, "observed_items"]].merge(native, on=g.KEYS, how="left", validate="one_to_one")
    missing = features.loc[features["candidate_pool"].isna(), [*g.KEYS, "observed_items"]]
    if not missing.empty:
        stats = load_training_statistics(g.proc_path(ROOT, args.dataset))
        pop = np.argsort(-stats.item_order_counts, kind="stable").astype(np.int32)
        bct = BCTRecommender.load(ROOT / "outputs/checkpoints" / args.dataset / "bct_seed13.pt", device="cuda")
        if bct.seed != g.SEED or bct.n_items != len(items) or stats.n_items != len(items):
            raise ValueError("Selection retriever checkpoint/statistics mismatch")
        built = []
        for start in range(0, len(missing), 512):
            batch = missing.iloc[start:start+512]
            hists = [histories[u] for u in batch["user_id"]]
            obs = batch["observed_items"].tolist()
            ids, logits = bct.topk_catalog_batch(hists, obs, top_n=250)
            built.extend(build_candidate_pool_for_order(h, o, stats, pop, pool_size=200,
                                                       bct_top_items=i, bct_top_scores=s)
                         for h, o, i, s in zip(hists, obs, ids, logits, strict=True))
        rebuilt = missing[g.KEYS].assign(pool_id=g.POOL, candidate_pool=built)
        native = pd.concat([native, rebuilt], ignore_index=True)
    return g.join_pools(focal, native, g.POOL)


def validate_focal(focal, catalog, size):
    for row in focal.itertuples(index=False):
        obs, targets, pool = (set(x) for x in (row.observed_items, row.target_items, row.candidate_pool))
        if (not obs or not targets or obs & targets or len(obs) != row.n_observed
                or len(obs) != len(row.observed_items) or len(targets) != len(row.target_items)
                or len(targets) != row.n_target or len(pool) != size
                or len(row.candidate_pool) != size or pool & obs or not (pool | obs | targets) <= catalog):
            raise ValueError(f"Invalid frozen pool or native mask: {row.order_id} / {row.mask_id}")


def shard_paths(args, setting, idx):
    out = destinations(args, setting)[0]
    folder = out.parent / "shards" / out.stem / args.run_tag
    return folder / f"shard_{idx}_of_{args.num_shards}.parquet", folder / f"pools_{idx}_of_{args.num_shards}.parquet"


def run_shard(args, setting, focal, size, pool_src, g, *, publish_shard):
    import pandas as pd
    import torch

    api = inference_api()
    proc = g.proc_path(ROOT, args.dataset)
    items, names, sids = api["catalog"](args, need_sids=True, need_names=True)
    histories = allowed_histories(proc, focal, selection=args.mode == MODES[0])
    if args.mode == MODES[0]:
        focal = selection_pools(focal, pool_src, histories, items, args, g)
    else:
        focal = g.attach_pools(focal, pool_src, args.pool_tag)
    validate_focal(focal, set(items["item_idx"]), size)
    inputs = api["model_inputs"](args, focal, histories, items)
    checkpoints = api["checkpoint_ids"](args)
    rows = []
    for method in args.methods:
        print(f"{args.mode}/{setting or '-'} shard {args.shard_idx}: {method}, {len(focal)} orders", flush=True)
        rec = api["load_recommender"](method, args, items, names, sids)
        rows.append(api["generate_rows"](args, method, checkpoints[method], focal, inputs,
                    api["normal_generator"](method, rec), synchronize=torch.cuda.synchronize))
        del rec
        gc.collect()
        torch.cuda.empty_cache()
    stored = pd.concat(rows, ignore_index=True).assign(
        shard_idx=args.shard_idx, num_shards=args.num_shards, cohort=cohort_label(args),
        setting=setting or "", infer_batch_size=args.infer_batch_size,
        allocation=os.environ.get("SLURM_JOB_ID") or "manual",
    )
    if args.mode == MODES[0]:
        stored["val_role"] = "selection"
    api["audit_summary"](stored)
    g.validate_slates(stored, focal, args.methods)
    if publish_shard:
        slate_path, pools_path = shard_paths(args, setting, args.shard_idx)
        if args.mode == MODES[0]:
            g.write_artifact(pools_path, focal[[*g.KEYS, "pool_id", "candidate_pool"]], exclusive=True)
        g.write_artifact(slate_path, stored, exclusive=True)
    return stored, focal


def collect_shards(args, setting, focal, pool_src, g):
    import pandas as pd

    parts, pools = [], []
    checkpoints = inference_api()["checkpoint_ids"](args)
    allocations = set()
    for idx in range(args.num_shards):
        path, pools_path = shard_paths(args, setting, idx)
        rows = pd.read_parquet(path)
        g.require_metadata(rows, shard_idx=idx, num_shards=args.num_shards, dataset=args.dataset,
                           seed=args.seed, pool_id=args.pool_tag, run_tag=args.run_tag, setting=setting or "",
                           cohort=cohort_label(args), infer_batch_size=args.infer_batch_size)
        if not rows["checkpoint"].eq(rows["method"].map(checkpoints)).all():
            raise ValueError("Shard checkpoint differs from the frozen comparator")
        allocations.update(rows["allocation"])
        expected = split_slice(focal, args.num_shards, idx)
        g.check_slate_cohort(rows, expected, args.methods, selection=args.mode == MODES[0])
        if args.mode == MODES[0]:
            selection = pd.read_parquet(pools_path)
            if len(selection) != len(expected) or not g.index_of(selection).isin(g.index_of(expected)).all():
                raise ValueError("Selection shard pools have unexpected keys")
            pools.append(selection)
        parts.append(rows)
    if len(allocations) != 1:
        raise ValueError("Do not mix shards from different allocations")
    if pools:
        focal = g.join_pools(focal, pd.concat(pools, ignore_index=True), args.pool_tag)
    else:
        focal = g.attach_pools(focal, pool_src, args.pool_tag)
    return pd.concat(parts, ignore_index=True), focal


def finalize(args, setting, rows, focal, full_users, pool_src, size, sec9, g):
    import pandas as pd

    out, table, receipt = destinations(args, setting)
    items = pd.read_parquet(g.proc_path(ROOT, args.dataset) / "items.parquet")
    cats = items.set_index("item_idx")[sec9["category_column"] if sec9 else "category_id"].to_dict()
    validate_focal(focal, set(cats), size)
    g.validate_slates(rows, focal, args.methods)
    audit = {method: inference_api()["audit_summary"](arm) for method, arm in rows.groupby("method")}
    checkpoint_meta = {
        method: dict(path=path, adapter_item_mapping_saved=(Path(path) / "item_sid_mapping.json").is_file())
        for method, path in inference_api()["checkpoint_ids"](args).items()
    }
    g.write_artifact(out, rows)
    stored = pd.read_parquet(out)
    g.check_slate_cohort(stored, focal, args.methods, selection=args.mode == MODES[0])
    outputs = [out]
    if args.mode == MODES[0]:
        pools_out = out.with_name(f"pools_{out.stem.removeprefix('slates_')}.parquet")
        g.write_artifact(pools_out, focal[[*g.KEYS, "pool_id", "candidate_pool"]])
        outputs.append(pools_out)
    elif setting:
        scored = g.score_slates(stored, focal, g.target_sets(focal), cats)["all", "LLM-SID-Gen", 10]
        point, draws, n = g.user_bootstrap(scored[["recall", "catcov"]], focal["user_id"])
        common = dict(setting=setting, dataset=args.dataset, taxonomy=sec9["taxonomy"], pool_tag=args.pool_tag,
                      pool_size=size, seed=g.SEED, k=10, n_users=n, n_masked_orders=len(focal),
                      max_test_orders=args.max_orders or (2000 if args.cohort_pilot2k else 0),
                      appendix_c1_passed=True, kind="method", name="LLM-SID-Gen", cohort=cohort_label(args),
                      source="Step 8", n_resamples=g.N_BOOT, inference=g.BOOT)
        records = [dict(**common, metric=metric, **g.interval(point[i], draws[:, i]))
                   for i, metric in enumerate(("Recall@10", "CatCov@10"))]
        g.write_artifact(table, pd.DataFrame(records))
        outputs.append(table)
    elif args.mode == MODES[1]:
        base = g.parquet_rows(g.base_path(ROOT, args.dataset), split="test", masks=["leave_one"], methods=g.L04)
        if args.max_orders is not None:
            base = base.merge(focal[g.KEYS], on=g.KEYS, how="inner", validate="many_to_one")
        g.require_metadata(base, dataset=args.dataset, seed=args.seed, pool_id=g.POOL)
        combined = pd.concat([base, stored], ignore_index=True)
        g.validate_slates(combined, focal, g.FORMAL)
        g.write_artifact(table, g.table5b(combined, focal, cats))
        outputs.append(table)
    g.write_artifact(receipt, dict(dataset=args.dataset, mode=args.mode, setting=setting, seed=args.seed,
        job_id=os.environ.get("SLURM_JOB_ID"), run_tag=args.run_tag, cohort=cohort_label(args),
        n_users=focal["user_id"].nunique(), n_orders=len(focal), n_eligible_users=full_users,
        pool_source=str(pool_src), pool_tag=args.pool_tag, pool_size=size, num_shards=args.num_shards,
        split=focal["split"].iat[0], val_role="selection" if args.mode == MODES[0] else None,
        personal_history="train-only" if args.mode == MODES[0] else "train+val",
        frozen_checkpoints=checkpoint_meta,
        appendix_c1_passed=True, slates=str(out), audit=audit, artifacts=artifact_stamps(outputs)))
    print(f"{args.mode}/{setting or '-'}: Appendix C.1 PASS, {len(focal):,} orders -> {out}", flush=True)


def artifact_stamps(outputs):
    return {str(p.relative_to(ROOT)): [p.stat().st_size, p.stat().st_mtime_ns] for p in outputs}


def probe_paths(args):
    folder = ROOT / "outputs/tables" / args.dataset
    tag = "" if args.max_orders is None else f"_n{args.max_orders}"
    # Keep the requested canonical Instacart 2,000-order diagnostic filename.
    if args.dataset == "instacart" and args.max_orders == 2000:
        tag = ""
    return (folder / f"appendix_c2_probe_{args.dataset}{tag}.csv",
            folder / f"appendix_c2_probe_summary_{args.dataset}{tag}.json")


def run_probe(args, g):
    import numpy as np
    import pandas as pd
    import torch
    from slate_basket.data.statistics import load_training_statistics
    from slate_basket.models.l0_frequency.tifu_knn import TIFUKNNRecommender
    from slate_basket.models.l1_independent.bct import BCTRecommender
    from slate_basket.models.l4_generative.ar_gen import ARGenRecommender

    if args.device == "cpu":
        torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    focal, _, _, _, _, full = focal_orders(args, None, g)
    proc = g.proc_path(ROOT, args.dataset)
    checkpoint = ROOT / "outputs/checkpoints" / args.dataset
    items = pd.read_parquet(proc / "items.parquet", columns=["item_idx"])
    catalog = np.sort(items["item_idx"].to_numpy())
    if len(np.unique(catalog)) != len(catalog):
        raise ValueError("Probe catalog contains duplicate items")
    rng = np.random.default_rng(PROBE_SEED)
    probes, obs, full_obs, pools = zip(*(g.probe_inputs(o, t, catalog, rng)
        for o, t in zip(focal["observed_items"], focal["target_items"], strict=True)), strict=True)
    histories = allowed_histories(proc, focal, selection=False)
    hist = [histories[u] for u in focal["user_id"]]
    bct = BCTRecommender.load(checkpoint / "bct_seed13.pt", device=args.device)
    ar = ARGenRecommender.load(checkpoint / "ar_gen_seed13.pt", device=args.device)
    if any(m.seed != g.SEED or m.n_items != len(catalog) for m in (bct, ar)):
        raise ValueError("Probe checkpoint seed/catalog does not match")
    orders = g.read_orders(proc)
    stats = load_training_statistics(proc)
    tifu = TIFUKNNRecommender(stats, len(catalog), k_neighbors=100)
    tifu.fit(orders.sort_values(["user_id", "order_seq"]))
    del orders
    records = []
    for name in ("BCT", "AR-Gen", "TIFU-KNN"):
        r = []
        for context in (obs, full_obs):
            if name == "BCT":
                logits = bct.score_batch_candidates(hist, context, pools)
                if not np.isfinite(logits).all():
                    raise ValueError("Non-finite probe logits")
                rankings = np.take_along_axis(np.asarray(pools), np.argsort(-logits, axis=1, kind="stable"), axis=1)
            elif name == "AR-Gen":
                rankings, _ = ar.generate_slates_batch(hist, context, pools, k=200, batch_size=32)
            else:
                rankings, _ = tifu.recommend_slates_batch(focal["user_id"].tolist(), context, pools, k=200, batch_size=64)
            for ranking, pool in zip(rankings, pools, strict=True):
                if len(ranking) != len(pool) or set(ranking) != set(pool):
                    raise ValueError("Probe ranker did not rank the identical full candidate pool")
            r.append(np.array([list(rank).index(j)+1 for rank, j in zip(rankings, probes, strict=True)]))
        records.append(focal[[*g.KEYS, "n_observed"]].assign(method=name, probe_item=probes, n_pool=200,
                       n_full_minus_probe=[len(context) for context in full_obs],
                       observed_rank=r[0], full_minus_probe_rank=r[1],
                       observed_mrr=1/r[0], full_minus_probe_mrr=1/r[1],
                       observed_hit1=r[0] == 1, full_minus_probe_hit1=r[1] == 1,
                       observed_hit10=r[0] <= 10, full_minus_probe_hit10=r[1] <= 10,
                       fixed_probe_pool=[json.dumps(pool, separators=(",", ":")) for pool in pools]))
    rows = pd.concat(records, ignore_index=True)
    table, summary = probe_paths(args)
    g.write_artifact(table, rows)
    report = []
    for name, frame in rows.groupby("method", sort=False):
        metrics = ("rank", "mrr", "hit1", "hit10")
        differences = np.column_stack([frame[f"full_minus_probe_{metric}"].astype(float)
                                       - frame[f"observed_{metric}"].astype(float) for metric in metrics])
        for metric, ci in g.paired_rows(differences, frame["user_id"], metrics).items():
            report.append(dict(method=name, metric=metric, family="appendix_c2",
                               observed_mean=float(frame[f"observed_{metric}"].mean()),
                               full_minus_probe_mean=float(frame[f"full_minus_probe_{metric}"].mean()), **ci))
    g.adjust_rows(report)
    g.write_artifact(summary, dict(dataset=args.dataset, mode=args.mode, seed=args.seed, n_orders=len(focal),
        n_eligible_users=full, n_pool=200, fixed_probe_seed=PROBE_SEED, n_resamples=g.N_BOOT,
        job_id=os.environ.get("SLURM_JOB_ID"), run_tag=args.run_tag, results=report,
        note="Artificially reachable context-sensitivity diagnostic, not online HR. Rank is 1-based.",
        protocol="Same probe and 199 uniformly sampled out-of-basket distractors, in identical order. "
                 "AR-Gen uses full greedy rank, BCT stable logit rank, TIFU-KNN native rank. "
                 "Histories are fixed across contexts; pretrained model context caps still apply.",
        artifacts=artifact_stamps([table])))
    print(f"Appendix C.2: {len(focal):,} orders -> {table}", flush=True)


def verify(args, paths):
    expected_job = os.environ.get("EXPCTL_SLURM_JOB_ID") or os.environ.get("SLURM_JOB_ID")
    for path in paths:
        report = json.loads(path.read_text())
        if (report["run_tag"] != args.run_tag or expected_job and report["job_id"] != expected_job
                or report["dataset"] != args.dataset or report["mode"] != args.mode
                or report["seed"] != args.seed):
            raise ValueError(f"Stale/nonmatching Step 8 receipt: {path}")
        if args.mode != MODES[-1] and (not report["appendix_c1_passed"]
                or report["cohort"] != cohort_label(args) or report["num_shards"] != args.num_shards):
            raise ValueError(f"Incomplete merged Step 8 receipt: {path}")
        for name, stamp in report["artifacts"].items():
            if artifact_stamps([ROOT / name])[name] != stamp:
                raise ValueError(f"Changed Step 8 artifact: {name}")
        print(f"Step 8 PASS: {report['n_orders']:,} orders -> {path}", flush=True)


def main(argv=None):
    args = parse_args(argv)
    from slate_basket.analysis import guidebook_h1h2 as g

    settings = (args.setting,) if args.setting else SETTINGS if args.mode == MODES[2] else (None,)
    if args.verify_only:
        paths = [probe_paths(args)[1]] if args.mode == MODES[-1] else [destinations(args, s)[2] for s in settings]
        return verify(args, paths)
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("Run inference, merge, and probe on a Slurm compute node")
    if args.mode == MODES[-1]:
        return run_probe(args, g)
    for setting in settings:
        focal, args.pool_tag, size, pool_src, sec9, n_users = focal_orders(args, setting, g)
        args.methods = ("LLM-SID-Gen",) if setting else g.L5
        if args.merge_shards:
            rows, linked = collect_shards(args, setting, focal, pool_src, g)
        else:
            shard = split_slice(focal, args.num_shards, args.shard_idx)
            rows, linked = run_shard(args, setting, shard, size, pool_src, g, publish_shard=args.num_shards > 1)
            if args.num_shards > 1:
                continue
        finalize(args, setting, rows, linked, n_users, pool_src, size, sec9, g)


if __name__ == "__main__":
    main()
