"""Stage B2 frozen RQ5 benchmark. Real inference is Slurm/CUDA only."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import fcntl
import gc
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter_ns
from urllib.parse import quote

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from slate_basket.analysis import guidebook_h1h2 as guide
from slate_basket.calibration.isotonic import HitProbabilityCalibrator, raw_hit_probabilities
from slate_basket.data.statistics import load_training_statistics
from slate_basket.evaluation.metrics import catcov_at_k, ndcg_at_k, recall_at_k
from slate_basket.evaluation.slate_store import save_slates
from slate_basket.io import atomic_write_json
from slate_basket.models.l5_llm import rq5_plugins as rq5

K = 10
TASKS = ("beam", "speculative", "shortlist_routing", "position_debias")
KEYS, MASK = guide.KEYS, guide.MAIN
BEAMS, SHORTLISTS, DRAFTS = (10, 20, 50), (30, 50), ("BCT", "TIFU-KNN")
GREEDY, EXACT, PREFIX = "LLM-SID-Gen (greedy trie B=1)", "Exact4Tok", "Pool-prefix@10"
EXACT_CG, CHEAP, ROUTED = EXACT + " + CG", "BCT Top-K", "Ex-ante selective routing"
POSITION_ARMS = {
    "orig": "original pool order",
    "shuf": "one seeded random permutation",
    "rot4_sensitivity": "fixed-budget 4× cyclic position-sensitivity control",
    "tournament_fullcov": "full-coverage bracket tournament (top-K exposure for every candidate)",
}
METRICS = ("Recall@10", "NDCG@10", "CatCov@10", "Explore-Recall@10")
FEATURES = ("rel_obs_size", "obs_cat_span", "obs_coarse_span", "obs_novel_share_ex_ante",
            "user_repeat_rate_train", "obs_within_cat_multiplicity")
PILOT_METHOD = "arm_d_exact4tok_noprefix_rep1p0"


@dataclass(frozen=True)
class Request:
    split: str
    user_id: str | int
    order_id: str | int
    observed: tuple[int, ...]
    pool: tuple[int, ...]


def request(row):
    user, order = (int(key) if isinstance(key, np.integer) else key for key in (row.user_id, row.order_id))
    return Request(row.split, user, order, tuple(map(int, row.observed_items)),
                   tuple(map(int, row.candidate_pool)))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--dataset", default="instacart")
    p.add_argument("--cohort", choices=("out_of_pilot2k", "full"))
    p.add_argument("--pool-tag", default="main_N200", help="Frozen pool identity, e.g. main_N200 or nobct_N200")
    p.add_argument("--pool-path", type=Path, help="Optional path to a frozen alternate pool")
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--tasks", help="Explicit comma-separated task subset; use one per default-walltime Slurm job")
    p.add_argument("--orders", type=int, help="Measured SID orders (default: all eligible after warmup)")
    p.add_argument("--speculative-orders", type=int, default=0, help="Prefix of measured SID orders; 0 uses all")
    p.add_argument("--rerank-orders", type=int, default=256)
    p.add_argument("--warmup-orders", type=int, default=8)
    p.add_argument("--calibration-orders", type=int, default=1000)
    p.add_argument("--tuning-orders", "--selection-orders", type=int, default=1000,
                   help="Tuning-only routing fit order cap; --selection-orders is a legacy alias")
    p.add_argument("--draft-temperature", type=float, default=1.0)
    p.add_argument("--diagnostic-temperature", type=float, default=0.0)
    p.add_argument("--routing-budget", type=float, default=0.10)
    p.add_argument("--exact-batch", type=int, default=32, help="Intra-order Exact4Tok branch chunk")
    p.add_argument("--tournament-chunk-size", "--tournament-chunk", type=int, default=40)
    p.add_argument("--rerank-7b-precision", choices=("bf16", "fp16"), default="bf16")
    p.add_argument("--model-1p5b", type=Path, default=Path("data/models/Qwen2.5-1.5B-Instruct"))
    p.add_argument("--model-7b", type=Path, default=Path("data/models/Qwen2.5-7B-Instruct"))
    p.add_argument("--sid-checkpoint", type=Path)
    p.add_argument("--run-tag", default="stage_b2")
    p.add_argument("--no-anchor-cache", action="store_true")
    p.add_argument("--overwrite-task", action="store_true", help="Replace an already successful task receipt")
    p.add_argument("--require-gpu-substring", default="", help="Optional case-insensitive GPU model filter")
    p.add_argument("--synthetic", action="store_true", help="CPU fixture; no repository data or models")
    p.add_argument("--output-root", type=Path, help="Isolated synthetic fixture workspace only")
    args = p.parse_args(argv)
    if args.tasks is None and not args.synthetic:
        p.error("Set --tasks explicitly; submit one B2 task per default-walltime Slurm job")
    tasks = tuple(x.strip() for x in (",".join(TASKS) if args.tasks is None else args.tasks).split(","))
    if not tasks or len(set(tasks)) != len(tasks) or not set(tasks) <= set(TASKS):
        p.error("--tasks must be a comma-separated subset of " + ",".join(TASKS))
    args.tasks = tuple(t for t in TASKS if t in tasks)
    for value in (args.dataset, args.pool_tag, args.run_tag):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", value):
            p.error("Dataset, pool tag, and run tag must be simple path components")
    if args.synthetic != (args.output_root is not None):
        p.error("--synthetic requires --output-root; real output paths are fixed")
    if (min(args.rerank_orders, args.warmup_orders, args.calibration_orders, args.tuning_orders,
            args.exact_batch, args.orders if args.orders is not None else 1) < 1
            or args.tournament_chunk_size < 2 * K or args.seed < 0 or args.speculative_orders < 0
            or (args.orders is not None and args.speculative_orders > args.orders and "speculative" in args.tasks)):
        p.error("Invalid order counts, branch batch, tournament chunk, or seed")
    if (not np.isfinite(args.draft_temperature) or args.draft_temperature <= 0
            or not 0 <= args.diagnostic_temperature < 1 or not 0 < args.routing_budget < 1):
        p.error("Invalid draft/diagnostic temperatures or routing budget")
    args.cohort = args.cohort or ("out_of_pilot2k" if args.dataset == "instacart" else "full")
    if args.cohort == "out_of_pilot2k" and args.dataset != "instacart":
        p.error("The frozen out_of_pilot2k cohort is Instacart-only")
    ckpt = "qwen1p5b_pilot2k_full" if args.dataset == "instacart" else "qwen1p5b_full"
    args.sid_checkpoint = args.sid_checkpoint or (
        Path("outputs/checkpoints") / args.dataset / f"llm_sid_gen_{ckpt}_seed{args.seed}")
    return args


def validate_focal(frame, role):
    expected = "test" if role == "test" else "val"
    if (frame.empty or not frame["split"].eq(expected).all() or not frame["user_id"].is_unique
            or (role != "test" and not frame["val_role"].eq(role).all())):
        raise ValueError(f"Expected distinct {expected}/{role} focal orders")
    for row in frame.itertuples(index=False):
        obs, tgt, pool = row.observed_items, row.target_items, row.candidate_pool
        if (len(pool) < K or len(pool) != len(set(pool)) or not len(obs) or not len(tgt)
                or len(set(obs)) != len(obs) or len(set(tgt)) != len(tgt)
                or getattr(row, "n_observed", len(obs)) != len(obs) or getattr(row, "n_target", len(tgt)) != len(tgt)
                or set(obs).intersection(tgt) or set(obs).intersection(pool)):
            raise ValueError(f"Invalid frozen mask or pool for order {row.order_id}")


def ordered(frame):
    return frame.sort_values(KEYS, ignore_index=True)


def read_masks(proc, split):
    return ordered(guide.parquet_rows(proc / "masks.parquet", split=split, masks=[MASK]))


def split_cohorts(args, full, root):
    """Stage 21's exact 2k subset; warmup comes from outside the measured cohort."""
    measured = full
    leftover = full.iloc[:0]
    if args.cohort == "out_of_pilot2k" and not args.synthetic:
        origin = root / "outputs/slates" / args.dataset
        full_idx = guide.index_of(full)

        def manifest(path, method, size):
            rows = guide.parquet_rows(origin / path, split="test", masks=[MASK], methods=[method],
                                      columns=[*KEYS, "dataset", "pool_id", "seed"])
            guide.require_metadata(rows, dataset=args.dataset, pool_id="main_N200", seed=13)
            keys = guide.index_of(rows)
            if len(keys) != size or not keys.isin(full_idx).all():
                raise ValueError(f"{path}: invalid frozen cohort")
            return keys

        pilot = manifest("slates_step7_decoder_decomp_step7-ic-2k.parquet", PILOT_METHOD, 2000)
        panel = manifest("slates_phase2_panel_b_main_N200_seed13.parquet", "AR-Joint-Coverage", 5000)
        eligible = full.loc[full_idx.isin(panel) & ~full_idx.isin(pilot)]
        measured = ordered(eligible.sample(n=2000, random_state=13))
        leftover = full.loc[~full_idx.isin(guide.index_of(measured).union(pilot))]
    rng = np.random.default_rng(args.seed)
    measured = measured.iloc[rng.permutation(len(measured))]
    if leftover.empty:
        warmup, measured = measured.iloc[:args.warmup_orders], measured.iloc[args.warmup_orders:]
    else:
        warmup = leftover.iloc[rng.permutation(len(leftover))[:args.warmup_orders]]
    if len(warmup) != args.warmup_orders or not len(measured):
        raise ValueError("Insufficient distinct warmup and measured test orders")
    if args.orders is not None:
        if len(measured) < args.orders:
            raise ValueError("--orders exceeds the measured cohort")
        measured = measured.iloc[:args.orders]
    return measured.reset_index(drop=True), warmup.reset_index(drop=True)


def attach_pools(args, path, focal):
    filters = [("split", "==", focal["split"].unique().item()), ("mask_id", "==", MASK),
               ("user_id", "in", focal["user_id"].tolist()), ("pool_id", "==", args.pool_tag)]
    pools = pd.read_parquet(path, columns=[*KEYS, "pool_id", "candidate_pool"], filters=filters)
    return guide.join_pools(focal, pools, args.pool_tag)


def frozen_cohorts(args):
    proc = guide.proc_path(ROOT, args.dataset)
    path = args.pool_path or ROOT / "data/pools" / args.dataset / f"pools_{args.pool_tag}.parquet"
    validation_needed = bool({"beam", "shortlist_routing"} & set(args.tasks))
    full = read_masks(proc, "test")
    measured, warmup = split_cohorts(args, full, ROOT)
    tables = {"test": measured, "warmup": warmup}
    if validation_needed:
        users = pd.read_parquet(proc / "users.parquet", columns=["user_id", "val_role"])
        if (users["user_id"].isna().any() or not users["user_id"].is_unique
                or not users["val_role"].isin(("tuning", "calibration", "selection")).all()):
            raise ValueError("Invalid validation-role assignments")
        val = read_masks(proc, "val").merge(users, on="user_id", how="left", validate="one_to_one")
        if val["val_role"].isna().any():
            raise ValueError("Validation masks lack a user's assigned role")
        for role, cap in (("calibration", args.calibration_orders), ("tuning", args.tuning_orders)):
            if role == "tuning" and "shortlist_routing" not in args.tasks:
                continue
            eligible = val.loc[val["val_role"].eq(role)]
            tables[role] = ordered(eligible.sample(n=min(len(eligible), cap), random_state=args.seed))
    for name, focal in tables.items():
        tables[name] = attach_pools(args, path, focal)
        validate_focal(tables[name], "test" if name == "warmup" else name)
    if "tuning" in tables and set(tables["tuning"]["user_id"]) & set(tables["calibration"]["user_id"]):
        raise ValueError("Tuning and calibration users overlap")
    return tables, proc, path


def fit_calibration(rows, score):
    """Appendix B hit mapping, fit separately on each arm's exposed candidates."""
    validate_focal(rows, "calibration")
    model = HitProbabilityCalibrator()
    model.fit_expected_m(rows["observed_items"].map(len).to_numpy(), rows["target_items"].map(len).to_numpy())
    raw, labels = [], []
    for row in rows.itertuples(index=False):
        r = request(row)
        scored = score(r)
        targets = set(row.target_items)
        raw.append(raw_hit_probabilities([x.logp for x in scored], model.get_expected_m(len(r.observed))))
        labels.extend(x.item in targets for x in scored)
    if not any(labels) or all(labels):
        raise ValueError("Isotonic calibration needs both positive and negative labels")
    report = model.fit_isotonic(np.concatenate(raw), np.asarray(labels))

    def calibrate(r, values):
        return model.transform(raw_hit_probabilities(values, model.get_expected_m(len(r.observed))))

    return calibrate, dict(fit_split="val", fit_role="calibration", n_orders=len(rows),
                           n_candidates=report.n_samples, brier_raw=report.raw_brier,
                           brier_calibrated=report.calibrated_brier,
                           expected_m=model.expected_m_by_obs_len, global_m=model.global_expected_m,
                           isotonic_x=model.iso.X_thresholds_.tolist(), isotonic_y=model.iso.y_thresholds_.tolist())


def route_one(fit, features):
    if fit["feature"] == "never":
        return False
    value = features[fit["feature"]]
    return bool(value >= fit["threshold"] if fit["direction"] == "high" else value <= fit["threshold"])


def fit_route(rows, feature_fn, stored, cats, budget):
    """Fit a CatCov stump on tuning users using predeclared ex-ante features."""
    validate_focal(rows, "tuning")
    arms = (CHEAP, EXACT_CG)
    keys = guide.index_of(rows)
    lists = [stored.loc[stored["method"].eq(method)].set_index(KEYS).loc[keys, "slate"] for method in arms]
    features, gains = [], []
    for row, cheap, expensive in zip(rows.itertuples(index=False), *lists, strict=True):
        r, targets = request(row), set(row.target_items)
        features.append(feature_fn(r))
        gains.append(catcov_at_k(expensive, targets, cats, K) - catcov_at_k(cheap, targets, cats, K))
    x, gains = pd.DataFrame(features, columns=FEATURES), np.asarray(gains)
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Missing or nonfinite Stage A1 ex-ante feature")
    fit = dict(feature="never", direction="none", threshold=0.0, tuning_gain=0.0,
               n_routed=0, n_orders=len(rows), budget=budget, fit_split="val", fit_role="tuning",
               objective="CatCov@10", cheap=CHEAP, expensive=EXACT_CG)
    limit = min(int(budget * len(gains) + 1e-12), len(gains) - 1)
    for name in FEATURES:
        values = x[name].to_numpy()
        for direction in ("high", "low"):
            order = np.argsort(-values if direction == "high" else values, kind="stable")
            cumulative = np.cumsum(gains[order])
            # Thresholds cannot split ties. Order-independent decisions at test time.
            for n in range(1, limit + 1):
                threshold = values[order[n - 1]]
                if threshold != values[order[n]] and cumulative[n - 1] / len(gains) > fit["tuning_gain"]:
                    fit.update(feature=name, direction=direction, threshold=float(threshold), n_routed=n,
                               tuning_gain=float(cumulative[n - 1] / len(gains)))
    return fit


def cuda_hardware(args):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Stage B2 requires exactly one visible CUDA GPU")
    props = torch.cuda.get_device_properties(0)
    vram = props.total_memory / 1e9
    if args.require_gpu_substring.casefold() not in props.name.casefold():
        raise RuntimeError(f"GPU {props.name!r} does not match --require-gpu-substring")
    if "position_debias" in args.tasks and vram < 24:
        raise RuntimeError(f"Stage B2 7B reranking requires a 24 GB GPU; {props.name}: {vram:.2f} GB")
    return props.name, vram


class LiveServices:
    def __init__(self, args, tables, proc, hardware):
        from slate_basket.models.l0_frequency.tifu_knn import TIFUKNNRecommender
        from slate_basket.models.l1_independent.bct import BCTRecommender

        self.args, self.proc = args, proc
        self.hardware, self.gpu_vram_gb = hardware
        self.items = pd.read_parquet(proc / "items.parquet").set_index("item_idx", verify_integrity=True)
        if self.items[["category_id", "coarse_category_id"]].isna().any().any():
            raise ValueError("Incomplete native category catalog")
        self.cats = self.items["category_id"].to_dict()
        self.coarse = self.items["coarse_category_id"].to_dict()
        self.stats = load_training_statistics(proc)
        self.popular = self.stats.item_order_counts
        self.sid = None
        self.item_tokens = {}
        self.bct_path = ROOT / "outputs/checkpoints" / args.dataset / f"bct_seed{args.seed}.pt"
        self.bct = None
        bct_tasks = set(args.tasks) & {"speculative", "shortlist_routing", "position_debias"}
        if bct_tasks:
            if not self.bct_path.is_file():
                raise FileNotFoundError(f"BCT arms in {', '.join(sorted(bct_tasks))} require {self.bct_path}; "
                                        "select --tasks beam to run without a BCT checkpoint")
            self.bct = BCTRecommender.load(self.bct_path, device="cuda")
            if self.bct.n_items != len(self.items) or self.bct.seed != args.seed:
                raise ValueError("BCT checkpoint catalog/seed mismatch")
            self.bct._use_amp = lambda: False
            self.bct.model.float().eval()
        tifu_needed = bool(set(args.tasks) & {"speculative", "shortlist_routing"})
        routing_needed = "shortlist_routing" in args.tasks
        users = set(pd.concat(tables.values())["user_id"])
        # No test basket is read. Validation requests use strictly train history and bank.
        order_path = proc / "orders.parquet"
        cols = ["user_id", "order_seq", "items", "split"]
        filters = [[("split", "in", ["train", "val"])]]
        if not tifu_needed:
            filters[0].append(("user_id", "in", list(users)))
        orders = pd.read_parquet(order_path, columns=cols, filters=filters)
        train = orders.loc[orders["split"].eq("train")]
        if routing_needed:
            self.global_size = float(train["items"].str.len().mean())
        self.train_sizes, self.train_history, self.test_history = {}, {}, {}
        for split, user, _, items in orders.loc[orders["user_id"].isin(users),
                                               ["split", "user_id", "order_seq", "items"]].itertuples(
                                                   index=False, name=None):
            for table in (self.train_history, self.test_history) if split == "train" else (self.test_history,):
                hist = table.setdefault(user, {})
                for item in set(items):
                    hist[item] = hist.get(item, 0) + 1
            if split == "train" and routing_needed:
                n, size = self.train_sizes.get(user, (0, 0))
                self.train_sizes[user] = n + 1, size + len(items)
        if users - self.train_history.keys():
            raise ValueError("A focal user is missing pre-validation training history")
        self.banks = {}
        if tifu_needed:
            roles = {"test": orders}
            if routing_needed:
                roles["val"] = train
            for split, base in roles.items():
                bank = TIFUKNNRecommender(self.stats, self.stats.n_items, k_neighbors=100)
                bank.fit(base.sort_values(["user_id", "order_seq"], kind="stable"))
                self.banks[split] = bank

    def synchronize(self):
        torch.cuda.synchronize()

    def history(self, r):
        return (self.test_history if r.split == "test" else self.train_history)[r.user_id]

    def routing_features(self, r):
        hist = self.train_history[r.user_id]
        n, total = self.train_sizes[r.user_id]
        n_obs = len(r.observed)
        fine = len({self.cats[i] for i in r.observed})
        broad = len({self.coarse[i] for i in r.observed})
        return dict(zip(FEATURES, (n_obs / (total / n if n >= 2 else self.global_size), fine, broad,
                                   sum(i not in hist for i in r.observed) / n_obs,
                                   sum(c >= 2 for c in hist.values()) / len(hist), n_obs / fine), strict=True))

    def draft(self, name, r):
        if name == "BCT":
            scores = self.bct.score_batch_candidates([self.history(r)], [r.observed], [r.pool], batch_size=1)[0]
        else:
            scores = self.banks[r.split].score_pools_batch([str(r.user_id)], [r.observed], [r.pool], batch_size=1)[0][0]
        result = dict(zip(r.pool, map(float, scores), strict=True))
        if not np.isfinite(scores).all():
            raise ValueError(f"{name}: nonfinite draft scores")
        return result

    def priority(self, name, r):
        return {i: self.popular[i] for i in r.pool} if name == "TIFU-KNN" else None

    def load_sid(self):
        if self.sid is not None:
            return
        from slate_basket.models.l5_llm.llm_rerank import _encode
        from slate_basket.models.l5_llm.llm_sid_gen import LLMSIDGenRecommender
        from slate_basket.models.l5_llm.semantic_ids import load_semantic_ids

        path = self.args.sid_checkpoint.resolve(strict=True)
        base = self.args.model_1p5b.resolve(strict=True)
        meta = json.loads((path / "slate_config.json").read_text())["config"]
        if (meta["seed"] != self.args.seed or (ROOT / meta["model_path"]).resolve() != base):
            raise ValueError("Frozen SID adapter seed/backbone mismatch")
        sids, _ = load_semantic_ids(ROOT / "data/semantic_ids" / self.args.dataset / "semantic_ids.parquet")
        if sids.keys() != set(self.items.index):
            raise ValueError("Frozen SID mapping does not match the item catalog")
        # The SID basket prompt uses item titles, not the alignment-only category names.
        names = {c: str(c) for c in set(self.cats.values())}
        rec = LLMSIDGenRecommender.load(path, self.items.reset_index(), sids, category_names=names,
                                        model_path=str(base), device="cuda")
        rec.model.float().eval()
        rec.model.requires_grad_(False)
        if any(p.device.type != "cuda" or p.dtype != torch.float32
               for p in rec.model.parameters() if p.is_floating_point()):
            raise ValueError("The SID target must use FP32 weights on the allocated CUDA device")
        self.sid = rec
        (self.separator,) = _encode(rec.tokenizer, " ")
        if rec.config.max_new_tokens < 5 * K:
            raise ValueError("Frozen checkpoint token budget cannot emit K complete SIDs and EOS")

    def free_sid(self):
        self.sid = None
        self.item_tokens.clear()
        gc.collect()
        torch.cuda.empty_cache()

    def sid_parts(self, r, pool=None):
        from slate_basket.models.l5_llm.llm_rerank import _encode, _prompt_ids

        rec = self.sid
        pool = r.pool if pool is None else pool
        for item in pool:
            if item not in self.item_tokens:
                tokens = tuple(_encode(rec.tokenizer, rec.sids[item]))
                if len(tokens) != 4 or set(tokens) & {self.separator, rec.tokenizer.eos_token_id,
                                                     rec.tokenizer.pad_token_id}:
                    raise ValueError(f"{item}: expected four atomic SID tokens")
                self.item_tokens[item] = tokens
        budget = max(1, rec.config.max_seq_length - rec.config.max_new_tokens)
        prompt = _prompt_ids(rec.tokenizer, rec.format_prompt(self.history(r), r.observed, K))[-budget:]
        return self.item_tokens, rq5.CausalSIDTarget(rec.model, prompt, beam_batch=self.args.exact_batch)

    def exact(self, r, pool=None):
        items, target = self.sid_parts(r, pool)
        trie = rq5.SIDTrie(r.pool if pool is None else pool, items)
        batch = self.args.exact_batch if pool is None else len(pool)
        return rq5.exact4tok(trie, target.score_paths, chunk_size=batch), target.forward_passes

    def beam(self, r, width):
        items, target = self.sid_parts(r)
        return rq5.constrained_beam(rq5.SIDTrie(r.pool, items), target.edge_logprobs, width), target.forward_passes

    def decode(self, r, rng, temperature, draft=None, *, draft_temperature=None):
        items, target = self.sid_parts(r)
        trie = rq5.SIDTrie(r.pool, items)
        if draft is None:
            slate, audit = rq5.target_decode_sid_slate(trie, target, K, self.separator, rng,
                                                      temperature=temperature)
        else:
            slate, audit = rq5.speculative_decode_sid_slate(
                trie, target, draft, K, self.separator, rng, temperature=temperature,
                draft_temperature=self.args.draft_temperature if draft_temperature is None else draft_temperature,
            )
        return slate, target.forward_passes, audit

    def load_reranker(self, variant):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from slate_basket.models.l5_llm.llm_rerank import LLMRerankConfig, LLMRerankRecommender, _ensure_model

        is_small = variant == "1.5B"
        path = (self.args.model_1p5b if is_small else self.args.model_7b).resolve(strict=True)
        precision = "fp32" if is_small else self.args.rerank_7b_precision
        dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, local_files_only=True).to("cuda").eval()
        model.requires_grad_(False)
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        titles = self.items["product_name"].fillna("").to_dict()
        config = LLMRerankConfig(model_path=str(path), batch_size=1, device="cuda", max_prompt_tokens=3600)
        self.reranker = LLMRerankRecommender(titles, config, model=model, tokenizer=tokenizer)
        self.rerank_forwards = 0

        def count_forward(*_):
            self.rerank_forwards += 1

        model.register_forward_pre_hook(count_forward)
        _ensure_model(self.reranker)
        return str(path), precision

    def free_reranker(self):
        self.reranker = None
        gc.collect()
        torch.cuda.empty_cache()

    def rerank_io(self, r):
        from slate_basket.models.l5_llm.llm_rerank import _generate, _index, _raw_slate

        rec = self.reranker
        self.rerank_forwards = 0
        prompts = {}

        def prompt(shown, k):
            key = (shown, k)
            if key not in prompts:
                try:
                    prompts[key] = rec._compact_prompt_ids(self.history(r), r.observed, shown, k)
                except ValueError as err:
                    if str(err) != "Prompt token budget cannot fit all numbered candidates.":
                        raise
                    prompts[key] = None
            return prompts[key]

        def run(shown, k):
            ids = prompt(shown, k)
            if ids is None:
                raise rq5.PromptBudgetExceeded("Numbered presentation exceeds 3600 tokens")
            tokens, = _generate(rec.model, rec.tokenizer, [ids], rec.config.max_new_tokens)
            text = rec.config.assistant_prefill + rec.tokenizer.decode(tokens, skip_special_tokens=True)
            return [_index(value) for value in _raw_slate(text)]

        return run, lambda shown, k: prompt(shown, k) is not None


@dataclass
class Result:
    slate: list[int]
    forwards: int = 0
    candidates: list[int] = field(default_factory=list)
    audit: dict = field(default_factory=dict)
    anchor_latency_ms: float | None = None


@dataclass
class Arm:
    name: str
    run: object
    checkpoint: str
    precision: str
    level: str = "L5"
    warmup_run: object = None


AUDIT_FIELDS = ("proposed_tokens", "accepted_tokens", "proposed_items", "accepted_items",
                "raw_valid_count", "raw_copied_slots", "raw_slots", "fallback_slots", "shown_copy_rate",
                "orig_pool_copy_rate", "pool_head_coverage_fraction", "prompt_calls", "tournament", "routed")


def sid_dtype(args):
    return "synthetic" if args.synthetic else "fp32"


class AnchorCache:
    """Frozen inputs only; persist the original synchronized inference measurement."""

    def __init__(self, args, svc, pool_path):
        self.svc, self.enabled = svc, not args.no_anchor_cache
        self.counts = {}
        dtype = sid_dtype(args)
        # Use the repository's ignored runtime directory name for per-order artifacts.
        self.directory = (output_dirs(args)[1] / "cache" / args.run_tag / ".runtime" / args.dataset / f"seed{args.seed}"
                          / dtype / ("gpu-" + quote(svc.hardware, safe="")))
        self.scope = dict(version=1, run_tag=args.run_tag, dataset=args.dataset, seed=args.seed,
                          dtype=dtype, gpu_name=svc.hardware, synthetic=args.synthetic, k=K,
                          cohort=args.cohort, warmup_orders=args.warmup_orders, exact_batch=args.exact_batch,
                          checkpoint=str(args.sid_checkpoint.resolve()), model=str(args.model_1p5b.resolve()),
                          pool_tag=args.pool_tag, pool_path=str(pool_path.resolve()) if pool_path else None)

    def get(self, kind, role, r, compute):
        counters = self.counts.setdefault(f"{kind}/{role}", dict(hits=0, measured=0))
        metadata = dict(scope=self.scope, anchor=kind, role=role, split=r.split, user_id=str(r.user_id),
                        order_id=str(r.order_id), observed=list(r.observed), pool=list(r.pool))

        def measure_anchor():
            self.svc.synchronize()
            start = perf_counter_ns()
            payload = compute()
            self.svc.synchronize()
            latency_ms = (perf_counter_ns() - start) / 1e6
            counters["measured"] += 1
            return dict(metadata=metadata, payload=payload, latency_ms=latency_ms)

        if not self.enabled:
            return measure_anchor()
        directory = self.directory / kind / role / ("user-" + quote(str(r.user_id), safe=""))
        path = directory / ("order-" + quote(str(r.order_id), safe="") + ".json")

        def read():
            record = json.loads(path.read_text())
            if record["metadata"] != metadata:
                raise ValueError(f"Anchor cache input mismatch at {path}; use a fresh --run-tag or --no-anchor-cache")
            if not np.isfinite(record["latency_ms"]) or record["latency_ms"] <= 0:
                raise ValueError(f"Invalid anchor latency at {path}")
            counters["hits"] += 1
            return record

        if path.is_file():
            return read()
        directory.mkdir(parents=True, exist_ok=True)
        with (directory.parent / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.is_file():
                return read()
            record = measure_anchor()
            guide.write_artifact(path, record, exclusive=True)
            return record


def top(scored):
    return [x.item for x in scored[:K]]


def bench_sid(args, task, svc, tables, cache, tuning_path=None):
    checkpoint = "synthetic SID" if args.synthetic else str(args.sid_checkpoint.resolve())
    bct_path = "synthetic BCT" if args.synthetic else str(svc.bct_path.resolve())
    precision = sid_dtype(args)
    focal = tables["test"]
    calibration, policy, tuning_checks = {}, {}, {}

    def make_decode(temp, predictor=None):
        def run(r, rng):
            name = "TIFU-KNN" if predictor == "TIFU-zscore" else predictor
            draft = None if name is None else svc.draft(name, r)
            if predictor == "TIFU-zscore":
                scores = np.asarray([draft[i] for i in r.pool], dtype=np.float64)
                z = (scores - scores.mean()) / (scores.std() + 1e-6)
                draft = dict(zip(r.pool, map(float, z), strict=True))
            slate, forwards, audit = svc.decode(
                r, rng, temp, draft, draft_temperature=1.0 if predictor == "TIFU-zscore" else None,
            )
            return Result(slate, forwards, audit=audit)
        return run

    def make_rank(score, mapper=None, *, shortlist=False):
        def run(r, _rng):
            scored, n = score(r)
            slate = top(scored) if mapper is None else rq5.coverage_slate(
                scored, svc.cats, lambda values: mapper(r, values), K,
            )
            return Result(slate, n, [x.item for x in scored] if shortlist else [])
        return run

    def calibrate(name, score):
        mapper, calibration[name] = fit_calibration(tables["calibration"], lambda r: score(r)[0])
        return mapper

    def llm(name, run, level="L5", ckpt=checkpoint, *, warmup_run=None):
        return Arm(name, run, ckpt, precision, level, warmup_run)

    greedy_live = make_decode(0)

    def greedy(r, rng):
        def compute():
            value = greedy_live(r, rng)
            return dict(slate=value.slate, forwards=value.forwards, audit=value.audit)
        saved = cache.get("greedy", "test", r, compute)
        return Result(**saved["payload"], anchor_latency_ms=saved["latency_ms"])

    def exact(r, role):
        def compute():
            scored, forwards = svc.exact(r)
            return dict(scores=[[x.item, x.logp] for x in scored], forwards=forwards)
        saved = cache.get("exact4tok", role, r, compute)
        payload = saved["payload"]
        scored = [rq5.ScoredItem(*x) for x in payload["scores"]]
        if (len(scored) != len(r.pool) or {x.item for x in scored} != set(r.pool)
                or not all(np.isfinite(x.logp) for x in scored)):
            raise ValueError("Invalid cached Exact4Tok candidate scores")
        return scored, payload["forwards"], saved["latency_ms"]

    def timed_exact_rank(mapper=None):
        def run(r, _rng):
            scored, n, anchor_latency = exact(r, "test")
            start = perf_counter_ns()
            slate = top(scored) if mapper is None else rq5.coverage_slate(
                scored, svc.cats, lambda values: mapper(r, values), K,
            )
            return Result(slate, n, anchor_latency_ms=anchor_latency + (perf_counter_ns() - start) / 1e6)
        return run

    arms = [llm(GREEDY, greedy, warmup_run=greedy_live),
            llm(EXACT, timed_exact_rank(), warmup_run=make_rank(svc.exact))]
    if task in ("beam", "shortlist_routing"):
        exact_mapper = calibrate(EXACT, lambda r: exact(r, "calibration"))
        exact_cg = make_rank(svc.exact, exact_mapper)
        arms.append(llm(EXACT_CG, timed_exact_rank(exact_mapper), "L3xL5", warmup_run=exact_cg))

    if task == "beam":
        for width in BEAMS:
            name = f"Constrained beam B={width}"

            def score(r, b=width):
                return svc.beam(r, b)

            arms.extend((llm(name, make_rank(score)),
                         llm(name + " + CG", make_rank(score, calibrate(name, score)), "L3xL5")))
    elif task == "speculative":
        temperatures = (1.0, 0.0) + ((args.diagnostic_temperature,) if args.diagnostic_temperature else ())
        for temp in temperatures:
            label = "0" if temp == 0 else str(temp)
            if temp != 0:
                arms.append(llm(f"Target-only trie sampling (T={label})", make_decode(temp)))
            for predictor in (*DRAFTS, "TIFU-zscore") if temp == 1.0 else DRAFTS:
                name = f"Speculative ({predictor}, T={label})"
                arms.append(llm(name, make_decode(temp, predictor),
                                ckpt=f"{checkpoint} + {bct_path if predictor == 'BCT' else 'TIFU pre-test bank'}"))
    else:
        for predictor in DRAFTS:
            for size in SHORTLISTS:
                name = f"{predictor} Shortlist-M{size} + Exact4Tok + CG"

                def score(r, draft=predictor, m=size):
                    subset = rq5.shortlist_candidates(r.pool, svc.draft(draft, r), m, K,
                                                      tie_priority=svc.priority(draft, r))
                    return svc.exact(r, subset)

                ckpt = f"{checkpoint} + {bct_path if predictor == 'BCT' else 'TIFU pre-test bank'}"
                arms.append(llm(name, make_rank(score, calibrate(name, score), shortlist=True), "L3xL5", ckpt))

        def cheap(r, _rng):
            return Result(rq5.shortlist_candidates(r.pool, svc.draft("BCT", r), K, K))

        tuning = tables["tuning"]
        controls = [llm(CHEAP, cheap, "L1", bct_path), llm(EXACT_CG, exact_cg, "L3xL5")]
        fit_rows = measure(args, svc, tuning, tuning.iloc[:0], controls)
        fit_rows["val_role"] = "tuning"
        save_slates(fit_rows, tuning_path)
        fit_stored = pd.read_parquet(tuning_path)
        guide.require_metadata(fit_stored, split="val", val_role="tuning")
        tuning_checks = validate_stored(fit_stored, tuning, [arm.name for arm in controls])
        policy = fit_route(tuning, svc.routing_features, fit_stored, svc.cats, args.routing_budget)

        def routing(r, rng):
            routed = route_one(policy, svc.routing_features(r))
            result = exact_cg(r, rng) if routed else cheap(r, rng)
            result.audit["routed"] = int(routed)
            return result

        arms.append(llm(CHEAP, cheap, "L1", bct_path))
        arms.append(llm(ROUTED, routing, "Routing", f"{checkpoint} + {bct_path}"))
    return measure(args, svc, focal, tables["warmup"], arms), dict(
        calibration=calibration, routing=policy, tuning_appendix_c1=tuning_checks,
        anchor_cache=dict(enabled=cache.enabled, activity=cache.counts),
    )


def copy_slots(slate, presentation):
    return sum(a == b for a, b in zip(slate, presentation))


def bench_position(args, svc, tables):
    if len(tables["test"]) < args.rerank_orders:
        raise ValueError("--rerank-orders exceeds the paired test cohort")
    focal = tables["test"].iloc[:args.rerank_orders]
    prefix = Arm(PREFIX, lambda r, _: Result(list(r.pool[:K])), "frozen pool", "none", "Control")
    frames = [measure(args, svc, focal, tables["warmup"], [prefix])]
    for variant in ("1.5B", "7B"):
        checkpoint, precision = svc.load_reranker(variant)

        def rerank(r, rng, mode):
            shuffled = tuple(rng.permutation(r.pool).tolist())
            shown = shuffled if mode == "shuf" else r.pool
            run, fits = svc.rerank_io(r)
            # Same cheap fallback for all model arms. No fallback items vote.
            fallback = rq5.shortlist_candidates(shuffled, svc.draft("BCT", r), len(r.pool))
            result = rq5.position_consensus(
                shown, run, fallback=fallback, rotations=4 if mode == "rot4_sensitivity" else 1, fits=fits,
                chunk_size=args.tournament_chunk_size if mode == "tournament_fullcov" else None, rng=rng,
            )
            return Result(result.slate, svc.rerank_forwards, audit=dict(
                raw_valid_count=result.raw_valid_count, raw_copied_slots=result.raw_copied_slots,
                raw_slots=result.raw_slots, fallback_slots=result.fallback_slots, prompt_calls=result.prompt_calls,
                tournament=int(result.tournament), shown_copy_rate=result.shown_copy_rate,
                orig_pool_copy_rate=copy_slots(result.slate, r.pool) / K,
                pool_head_coverage_fraction=result.pool_head_coverage_fraction,
            ))

        arms = [Arm(f"LLM-Rerank {variant} ({mode})", lambda r, rng, m=mode: rerank(r, rng, m),
                    checkpoint, precision) for mode in POSITION_ARMS]
        frames.append(measure(args, svc, focal, tables["warmup"], arms))
        svc.free_reranker()
    return pd.concat(frames, ignore_index=True), dict(position_arm_definitions=POSITION_ARMS)


def measure(args, svc, focal, warmup, arms):
    rows = []
    cases = [(row, request(row)) for row in pd.concat([warmup, focal]).itertuples(index=False)]
    for arm in arms:
        for i, (row, r) in enumerate(cases):
            # Same per-order random stream across arms/subtask invocations.
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, i]))
            svc.synchronize()
            t0 = perf_counter_ns()
            warm = i < len(warmup)
            run = arm.warmup_run if warm and arm.warmup_run is not None else arm.run
            result = run(r, rng)
            svc.synchronize()
            latency = (perf_counter_ns() - t0) / 1e6
            if not warm:
                if result.audit.keys() - set(AUDIT_FIELDS):
                    raise ValueError("Unregistered benchmark audit field")
                rows.append(dict({key: getattr(row, key) for key in KEYS}, dataset=args.dataset,
                                 pool_id=args.pool_tag, seed=args.seed, method=arm.name, level=arm.level,
                                 checkpoint=arm.checkpoint, precision=arm.precision, k=K, slate=result.slate,
                                 latency_ms=latency if result.anchor_latency_ms is None else result.anchor_latency_ms,
                                 forward_passes=result.forwards, candidates=result.candidates,
                                 **{key: result.audit.get(key, 0) for key in AUDIT_FIELDS}))
        print(f"{arm.name}: {len(focal)} measured after {len(warmup)} warmup orders", flush=True)
    return pd.DataFrame(rows)


def validate_stored(rows, focal, methods):
    if not rows["k"].eq(K).all() or not rows["slate"].str.len().eq(K).all():
        raise ValueError("Every stored slate must contain exactly K=10 items")
    numeric = rows.select_dtypes(include="number").to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or not rows["latency_ms"].gt(0).all():
        raise ValueError("Nonfinite benchmark audit or invalid wall-clock latency")
    return guide.validate_slates(rows, focal, methods, k=K)


def speculative_t0_parity(rows, focal):
    keys = guide.index_of(focal)
    reference = rows.loc[rows["method"].eq(GREEDY)].set_index(KEYS).loc[keys, "slate"]
    by_arm = {}
    for draft in DRAFTS:
        name = f"Speculative ({draft}, T=0)"
        group = rows.loc[rows["method"].eq(name)].set_index(KEYS)["slate"]
        matches = (sum(np.array_equal(a, b) for a, b in zip(group.loc[keys], reference, strict=True))
                   if len(group) else 0)
        by_arm[name] = dict(exact_matches=matches, total_orders=len(keys))
        print(f"{name}: exact GREEDY (T=0) slate parity {matches}/{len(keys)}", flush=True)
    return dict(speculative_t0_exact_parity_passed=all(
        arm["exact_matches"] == arm["total_orders"] for arm in by_arm.values()
    ), speculative_t0_exact_parity=by_arm)


def comparison_pairs(task, methods):
    if task == "position_debias":
        pairs = [(method, PREFIX) for method in methods if method != PREFIX]
        pairs += [(method, method.rsplit(" (", 1)[0] + " (orig)") for method in methods
                  if method != PREFIX and not method.endswith(" (orig)")]
        return pairs
    pairs = [(EXACT, GREEDY)]
    if task == "speculative":
        for method in methods:
            if method.startswith("Speculative "):
                temp = method.rsplit("T=", 1)[1][:-1]
                pairs.append((method, GREEDY if temp == "0" else f"Target-only trie sampling (T={temp})"))
    elif task == "beam":
        pairs.append((EXACT_CG, EXACT))
        pairs += [(method, EXACT_CG if method.endswith(" + CG") else EXACT)
                  for method in methods if method.startswith("Constrained beam ")]
    elif task == "shortlist_routing":
        pairs += [(EXACT_CG, CHEAP), (ROUTED, CHEAP), (ROUTED, EXACT_CG)]
        pairs += [(method, EXACT_CG) for method in methods if " Shortlist-" in method]
    return pairs


def summarize(task, rows, focal, svc, *, synthetic):
    """Quality and ceilings are computed only after reloading persisted slates."""
    summary, audit, ci, metrics = [], [], [], {}
    focal_keys = guide.index_of(focal)
    targets = [set(t) for t in focal["target_items"]]
    explore = [t - svc.history(request(row)).keys()
               for t, row in zip(targets, focal.itertuples(index=False), strict=True)]
    eligible = np.array([bool(x) for x in explore])
    greedy_slates = (rows.loc[rows["method"].eq(GREEDY)].set_index(KEYS).loc[focal_keys, "slate"]
                     if task == "speculative" else None)
    for method, group in rows.groupby("method", sort=False):
        group = group.set_index(KEYS).loc[focal_keys]
        values = np.array([
            (recall_at_k(slate, t, K), ndcg_at_k(list(slate), t, K),
             catcov_at_k(slate, t, svc.cats, K), recall_at_k(slate, e, K))
            for slate, t, e in zip(group["slate"], targets, explore, strict=True)
        ])
        metrics[method] = values
        latency = group["latency_ms"].to_numpy()
        p50, p95 = map(float, np.percentile(latency, [50, 95]))
        means = values.mean(axis=0)
        means[-1] = values[eligible, -1].mean() if eligible.any() else 0.0
        summary.append(dict(task=task, method=method, checkpoint=group["checkpoint"].unique().item(),
                            precision=group["precision"].unique().item(), hardware=svc.hardware, batch=1,
                            n_orders=len(group), n_explore_orders=int(eligible.sum()), p50_ms=p50, p95_ms=p95,
                            gpu_sec_per_1k_orders=float(latency.mean()) if not synthetic and method != PREFIX else 0.0,
                            wall_sec_per_1k_orders=float(latency.mean()),
                            target_forward_passes_per_order=float(group["forward_passes"].mean()),
                            **dict(zip(METRICS, map(float, means), strict=True))))

        def log(metric, value):
            audit.append(dict(method=method, metric=metric, value=float(value)))

        if group["proposed_tokens"].sum():
            log("token_acceptance_rate", group["accepted_tokens"].sum() / group["proposed_tokens"].sum())
            log("full_item_acceptance_rate", group["accepted_items"].sum() / group["proposed_items"].sum())
            if method.endswith("T=0)"):
                log("greedy_exact_slate_match_rate", np.mean([
                    np.array_equal(a, b) for a, b in zip(group["slate"], greedy_slates, strict=True)
                ]))
        if group["candidates"].str.len().gt(0).any():
            recalls, coverages = [], []
            for chosen, slate, t, pool in zip(group["candidates"], group["slate"], targets,
                                              focal["candidate_pool"], strict=True):
                hits = set(chosen) & t
                if (len(chosen) != len(set(chosen)) or not set(slate) <= set(chosen)
                        or not set(chosen) <= set(pool)):
                    raise ValueError("Invalid shortlist or out-of-shortlist slate")
                recalls.append(min(K, len(hits)) / len(t))
                coverages.append(min(K, len({svc.cats[i] for i in hits})) / len({svc.cats[i] for i in t}))
            log("shortlist_size_mean", group["candidates"].str.len().mean())
            log("shortlist_oracle_recall@10", np.mean(recalls))
            log("shortlist_oracle_catcov@10", np.mean(coverages))
        if method == ROUTED:
            log("routed_fraction", group["routed"].mean())
        if group["prompt_calls"].sum():
            log("raw_valid_items_per_order", group["raw_valid_count"].mean())
            log("raw_valid_items_per_prompt", group["raw_valid_count"].sum() / group["prompt_calls"].sum())
            log("fallback_slots_per_order", group["fallback_slots"].mean())
            log("raw_position_copy_rate", group["raw_copied_slots"].sum() / group["raw_slots"].sum())
            for metric in ("orig_pool_copy_rate", "shown_copy_rate", "pool_head_coverage_fraction"):
                log(metric, group[metric].mean())
            log("prompt_calls_per_order", group["prompt_calls"].mean())
            log("tournament_fraction", group["tournament"].mean())
    for method, ref in comparison_pairs(task, metrics):
        blocks = ((slice(None), METRICS[:3]), (eligible, METRICS[3:]))
        for sl, columns in blocks:
            if isinstance(sl, np.ndarray) and not sl.any():
                continue
            positions = [METRICS.index(c) for c in columns]
            deltas = metrics[method][sl][:, positions] - metrics[ref][sl][:, positions]
            users = focal["user_id"].to_numpy()[sl]
            for metric, info in guide.paired_rows(deltas, users, columns).items():
                ci.append(dict(task=task, method=method, reference=ref, metric=metric, n_resamples=guide.N_BOOT,
                               **info))
    paired = pd.DataFrame(ci)
    families = paired.groupby(["task", "reference", "metric"])["p_value"]
    paired["p_holm"] = families.transform(guide.holm_bonferroni)
    paired["family_size"] = families.transform("size")
    return pd.DataFrame(summary), pd.DataFrame(audit, columns=["method", "metric", "value"]), paired


@dataclass(frozen=True)
class FixtureState:
    tokens: tuple
    logits: np.ndarray


class FixtureTarget:
    """Deterministic causal logits, testing runner wiring without loading any model."""

    def __init__(self):
        self.vocab = np.arange(20)
        self.root = self.state(())
        self.forward_passes = 1

    def state(self, tokens):
        return FixtureState(tokens, np.cos(0.73 * self.vocab + 0.22 * (sum(tokens) % 17)))

    def extend(self, state, tokens):
        self.forward_passes += 1
        states = [self.state(state.tokens + tokens[:i + 1]) for i in range(len(tokens))]
        return states[-1], [s.logits for s in states]

    def edge_logprobs(self, paths, children):
        if paths[0]:
            self.forward_passes += 1
        return [self.logprob(path)[list(ids)] for path, ids in zip(paths, children, strict=True)]

    def logprob(self, prefix):
        logits = self.state(prefix).logits
        return logits - np.logaddexp.reduce(logits)

    def score_paths(self, paths):
        self.forward_passes += 1
        return [sum(self.logprob(path[:j])[token] for j, token in enumerate(path)) for path in paths]


class FixtureServices(LiveServices):
    hardware = "synthetic CPU (not a latency benchmark)"
    gpu_vram_gb = None
    separator = 19

    def __init__(self, args):
        self.args, self.item_tokens = args, {
            i: (i // 27, i // 9 % 3 + 3, i // 3 % 3 + 6, i % 3 + 9) for i in range(1, 61)
        }
        self.cats = {i: i % 8 for i in range(64)}

    def history(self, r):
        return {0: 2, 1: 3, 17: 1}

    def routing_features(self, r):
        return dict(zip(FEATURES, (len(r.observed) / 4, 1, 1, 0, 2 / 3, len(r.observed)), strict=True))

    def draft(self, name, r):
        return {i: -abs(i - (5 if name == "BCT" else 12)) / 6 for i in r.pool}

    def priority(self, name, r):
        return None

    def synchronize(self):
        pass

    def load_sid(self):
        pass

    def free_sid(self):
        pass

    def sid_parts(self, r, pool=None):
        return self.item_tokens, FixtureTarget()

    def load_reranker(self, variant):
        return f"synthetic reranker {variant}", "synthetic"

    def free_reranker(self):
        pass

    def rerank_io(self, r):
        self.rerank_forwards = 0

        def run(shown, k):
            self.rerank_forwards += 1
            # A position-only dummy, including an invalid index and duplicate.
            return [*range(1, k + 1), k + 1 + len(shown), 1]

        return run, lambda shown, k: True


def fixture_cohorts(args):
    def frame(size, role):
        split = "test" if role == "test" else "val"
        result = []
        for i in range(size):
            pool = tuple(range(1, 61))
            result.append(dict(split=split, user_id=f"{role}-{i:03d}", order_id=f"{role}-{i:03d}", mask_id=MASK,
                               pool_id=args.pool_tag, observed_items=[0, 62] if i % 2 else [0], val_role=role,
                               target_items=list(range(1 + i % 2, 61, 2)) if role == "calibration" else [1, 12, 61],
                               candidate_pool=list(pool[i % 60:] + pool[:i % 60])))
        return pd.DataFrame(result)

    full = frame(max(args.orders or 4, args.rerank_orders) + args.warmup_orders, "test")
    test, warmup = split_cohorts(args, full, args.output_root)
    return dict(test=test, warmup=warmup, calibration=frame(4, "calibration"),
                tuning=frame(4, "tuning"), selection=frame(4, "selection"))


def _stem(args):
    return f"{args.run_tag}_{args.dataset}_{args.pool_tag}_s{args.seed}_{args.cohort}"


def identity(args, pool_path):
    return dict(
        dataset=args.dataset, pool_tag=args.pool_tag, seed=args.seed, cohort=args.cohort, run_tag=args.run_tag,
        synthetic=args.synthetic, pool_path=str(pool_path.resolve()) if pool_path else "synthetic fixture",
        batch=1, k=K, warmup_orders=args.warmup_orders, measured_order_cap=args.orders,
        rerank_orders=args.rerank_orders, calibration_order_cap=args.calibration_orders,
        tuning_order_cap=args.tuning_orders, target_temperature=1.0, draft_temperature=args.draft_temperature,
        diagnostic_temperature=args.diagnostic_temperature, routing_budget=args.routing_budget,
        exact_branch_batch=args.exact_batch, repetition_penalty=1.0, beam_widths=list(BEAMS),
        shortlist_sizes=list(SHORTLISTS), rotations=4, tournament_chunk_size=args.tournament_chunk_size,
        max_rerank_prompt_tokens=3600, rerank_7b_precision=args.rerank_7b_precision,
        model_1p5b=str(args.model_1p5b.resolve()), model_7b=str(args.model_7b.resolve()),
        sid_checkpoint=str(args.sid_checkpoint.resolve()),
    )


def output_dirs(args):
    root = args.output_root.resolve() if args.synthetic else ROOT
    return root, root / "outputs/tables/stage_b", root / "outputs/slates" / args.dataset / "stage_b"


def check_task_overwrite(args, receipt, task):
    if receipt.is_file():
        merged = json.loads(receipt.read_text())
        legacy = merged["tasks"].get("shortlist_routing")
        if (legacy is not None and (legacy.get("routing") or {}).get("fit_role") != "tuning"
                and not (task == "shortlist_routing" and args.overwrite_task)):
            raise ValueError(f"Legacy shortlist_routing in {receipt}; rerun --tasks shortlist_routing --overwrite-task with a tuning fit")
        if merged["tasks"].get(task, {}).get("status") == "ok" and not args.overwrite_task:
            raise FileExistsError(f"Task {task} is already successful in {receipt}; pass --overwrite-task")
        return merged
    return None


def publish_task(args, task, rows, focal, svc, evidence, study, tuning_path=None):
    """Publish immutable task artifacts, then atomically merge their receipt pointer."""
    if task == "shortlist_routing" and evidence.get("routing", {}).get("fit_role") != "tuning":
        raise ValueError("Refusing to publish shortlist_routing without a tuning fit")
    root, tables, slates = output_dirs(args)
    receipt = tables / f"{_stem(args)}_receipt.json"
    check_task_overwrite(args, receipt, task)
    for directory in (tables, slates):
        directory.mkdir(parents=True, exist_ok=True)
    # mkdtemp's suffix is only a unique publication token (no content digests).
    table_dir = Path(mkdtemp(prefix=f"{_stem(args)}_{task}_", dir=tables))
    slate_path = slates / (table_dir.name + ".parquet")
    methods = rows["method"].unique()
    # Gate before publishing and after the parquet round trip.
    validate_stored(rows, focal, methods)
    with TemporaryDirectory(dir=slates) as staging:
        staged = Path(staging) / "slates.parquet"
        save_slates(rows, staged)
        stored = pd.read_parquet(staged)
        diagnostics = validate_stored(stored, focal, methods)
        if task == "speculative":
            evidence.update(speculative_t0_parity(stored, focal), speculative_orders=args.speculative_orders)
        elif task == "position_debias":
            coverage = stored.loc[stored["method"].ne(PREFIX)].groupby("method")["pool_head_coverage_fraction"]
            evidence["pool_head_coverage_fraction"] = coverage.mean().to_dict()
            finalists = coverage.min().loc[lambda x: x.index.str.endswith(" (tournament_fullcov)")]
            if len(finalists) != 2 or not finalists.eq(1.0).all():
                raise ValueError("Tournament full-coverage gate failed")
        summary, audit, comparisons = summarize(task, stored, focal, svc, synthetic=args.synthetic)
        os.link(staged, slate_path)
    files = dict(summary=table_dir / "summary.csv", audits=table_dir / "audits.csv",
                 paired_bootstrap=table_dir / "paired_bootstrap.csv")
    for frame, path in zip((summary, audit, comparisons), files.values(), strict=True):
        if frame.isna().any().any() or not np.isfinite(frame.select_dtypes(include="number").to_numpy()).all():
            raise ValueError(f"Nonfinite B2 table: {path.name}")
        guide.write_artifact(path, frame, exclusive=True)
    if tuning_path is not None:
        files["tuning_slates"] = slates / (table_dir.name + "_tuning.parquet")
        os.link(tuning_path, files["tuning_slates"])
    passed = evidence.get("speculative_t0_exact_parity_passed", True)
    dtype = sid_dtype(args)
    if task == "position_debias":
        dtype = {variant: rows.loc[rows["method"].str.startswith(f"LLM-Rerank {variant} "), "precision"].unique().item()
                 for variant in ("1.5B", "7B")}
    record = dict(status="ok" if passed else "failed",
                  slurm_job_id=None if args.synthetic else os.environ["SLURM_JOB_ID"],
                  gpu_name=svc.hardware, gpu_vram_gb=svc.gpu_vram_gb, dtype=dtype,
                  n_orders=len(focal), methods=list(methods), appendix_c1=diagnostics,
                  files={k: str(v.relative_to(root)) for k, v in dict(slates=slate_path, **files).items()},
                  **evidence)
    with receipt.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        merged = check_task_overwrite(args, receipt, task)
        if merged is not None:
            old_study = merged["study"]
            if "selection_order_cap" in old_study and "tuning_order_cap" not in old_study:
                old_study["tuning_order_cap"] = old_study.pop("selection_order_cap")
            if merged["receipt_version"] != 2 or old_study != study:
                raise ValueError("Conflicting run configuration; choose a fresh --run-tag")
        else:
            merged = dict(receipt_version=2, study=study, tasks={}, notes=dict(
                static_score="sum of full-vocabulary SID token log probabilities; no generated item prefix",
                sampling="masked on unused valid children; preservation is relative to the matched target temperature",
                calibration="per-arm Appendix B expected-m then Isotonic (temperature 1), val/calibration only",
                b1="greedy autoregressive baseline; one static beam cannot feed ten-slot CG",
                timing="synchronized wall-clock batch=1; cached anchors retain original measurements, "
                       "excluding cache I/O; compare latency only on the same GPU model and dtype",
                forwards="actual target model calls including prefill; fixed SID separators can share a call",
                gpu_cost="wall seconds per 1k for GPU-backed arms; zero for CPU-only control/synthetic rows",
                explore="not in pre-focal history; macro over eligible orders; zero with n_explore_orders=0",
                ceiling="min(K, reachable hidden items or categories) divided by the full hidden target support",
                copy="raw uses generated indices per prompt; shown compares the final slate to each actual "
                     "shown prefix, averaged equally over passes; orig_pool compares to the frozen pool prefix",
                position_gate="tournament requires every candidate in at least one actual prompt head",
                inference="B=2000 paired user-cluster bootstrap; Holm by task, reference and metric",
            ))
        cross = []
        for name, artifact in merged["tasks"].items():
            if name == task or name == "position_debias" or task == "position_debias":
                continue
            old = pd.read_parquet(root / artifact["files"]["slates"], filters=[("method", "==", GREEDY)],
                                  columns=KEYS)
            new = stored.loc[stored["method"].eq(GREEDY), KEYS]
            old_keys, new_keys = guide.index_of(old), guide.index_of(new)
            if "speculative" in (task, name):
                spec_keys, sid_keys = (new_keys, old_keys) if task == "speculative" else (old_keys, new_keys)
                paired = spec_keys.equals(sid_keys[:len(spec_keys)])
            else:
                paired = old_keys.equals(new_keys)
            if not paired:
                raise ValueError(f"Task {name} has a different measured SID cohort")
            cross.append(name)
        record["paired_cohort_checked_against"] = cross
        merged["tasks"][task] = record
        # Same receipt snapshot; task cohorts and GPU models may differ.
        overview = table_dir / "head_to_head.csv"
        guide.write_artifact(overview, pd.concat([
            pd.read_csv(root / merged["tasks"][name]["files"]["summary"])
            for name in TASKS if name in merged["tasks"]
        ], ignore_index=True), exclusive=True)
        merged["head_to_head"] = str(overview.relative_to(root))
        atomic_write_json(receipt, merged, allow_nan=False)
    print(f"{task}: Appendix C.1 PASS; receipt {receipt}", flush=True)
    if not passed:
        raise RuntimeError(f"Speculative T=0 exact slate parity failed; see {receipt}")
    return receipt


def main(argv=None):
    args = parse_args(argv)
    for task in args.tasks:
        check_task_overwrite(args, output_dirs(args)[1] / f"{_stem(args)}_receipt.json", task)
    if args.synthetic:
        if args.output_root.resolve() == ROOT:
            raise ValueError("The synthetic fixture requires an isolated workspace outside the repository root")
        tables, svc, pool_path = fixture_cohorts(args), FixtureServices(args), None
    else:
        if not os.environ.get("SLURM_JOB_ID"):
            raise RuntimeError("Run through Slurm, never on the login node")
        hardware = cuda_hardware(args)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        tables, proc, pool_path = frozen_cohorts(args)
        svc = LiveServices(args, tables, proc, hardware)
    study = identity(args, pool_path)
    if "speculative" in args.tasks and args.speculative_orders > len(tables["test"]):
        raise ValueError("--speculative-orders exceeds the measured SID cohort")
    threads = int(os.getenv("SLURM_CPUS_PER_TASK", "1"))
    with threadpool_limits(limits=threads), torch.inference_mode():
        for task in args.tasks:
            staging = nullcontext(None)
            if task == "shortlist_routing":
                slate_dir = output_dirs(args)[2]
                slate_dir.mkdir(parents=True, exist_ok=True)
                staging = TemporaryDirectory(dir=slate_dir)
            with staging as directory:
                focal = tables["test"]
                tuning_path = Path(directory) / "tuning.parquet" if directory else None
                if task == "position_debias":
                    svc.free_sid()
                    focal = focal.iloc[:args.rerank_orders]
                    rows, evidence = bench_position(args, svc, tables)
                else:
                    if task == "speculative" and args.speculative_orders:
                        focal = focal.iloc[:args.speculative_orders]
                    svc.load_sid()
                    cache = AnchorCache(args, svc, pool_path)
                    rows, evidence = bench_sid(args, task, svc, {**tables, "test": focal}, cache, tuning_path)
                publish_task(args, task, rows, focal, svc, evidence, study, tuning_path)


if __name__ == "__main__":
    main()
