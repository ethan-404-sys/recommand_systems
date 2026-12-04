"""Table 10: legacy five L5 ablations or Step 7 frozen decoder decomposition."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
import re
import time
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("l5_step4_shared", ROOT / "scripts/11_run_l5_sharded_infer.py")
common = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(common)

from slate_basket.data.registry import get_dataset_spec

PARENT = "LLM-SID-Gen"
TRAINED = ("no_item_text", "no_alignment_stage")
ABLATIONS = (*TRAINED, "no_generated_context", "no_constrained_decoding", "memorization_probe")
CONTROLS = ("probe_random", "probe_pop")
LEVELS = {**dict.fromkeys((PARENT, *ABLATIONS), "L5"), **dict.fromkeys(CONTROLS, "Control")}
TRAIN_OPTIONS = {
    "train_batch_size": "train_batch_size", "grad_accum_steps": "gradient_accumulation_steps",
    "epochs": "epochs", "sid_align_examples": "alignment_examples", "sid_align_epochs": "alignment_epochs",
    "sid_sft_examples": "sft_examples", "include_history_counts": "include_history_counts",
}
SID = re.compile(r"<s0_[0-9]+><s1_[0-9]+><s2_[0-9]+><s3_[0-9]+>")
# A malformed attempt consumes an uninterrupted fragment, but never consumes
# the start of the next complete SID (even when there is no separator).
ATTEMPT = re.compile(SID.pattern + r"|(?:(?!" + SID.pattern + r")\S)+")

DECODER_ARMS = (
    "arm_a_greedy_prefix_rep1p1",
    "arm_b_greedy_prefix_rep1p0",
    "arm_c_exact4tok_prefix_rep1p0",
    "arm_d_exact4tok_noprefix_rep1p0",
    "arm_e_covrl_greedy_prefix_rep1p0",
)
ARM_A, ARM_B, ARM_C, ARM_D, ARM_E = DECODER_ARMS
ARM_E0 = "arm_e0_covrl_greedy_prefix_rep1p1"
COVRL = "LLM-SID-Gen+CovRL"
DECODER_BASES = {"BCT": "L1", "Coverage-Greedy": "L3", "AR-Gen": "L4"}
LOCKED_COHORT_SIZE = {name: 2000 if name == "instacart" else get_dataset_spec(name).frozen_test_users
                      for name in ("online_retail_ii", "instacart", "complete_journey")}
LOCKED_MODEL_DIR = Path("data/models/Qwen2.5-1.5B-Instruct")
SLOT1_ATOL = 1e-4
SLOT_COLUMNS = (
    "method", "slot", "n_orders", "marginal_item_hit_rate", "marginal_new_category_hit_rate",
    "cumulative_recall", "cumulative_catcov", "repeat_item_selection_rate",
    "new_item_selection_rate", "unique_category_count",
)


def paths(args):
    out = common.ROOT / "outputs"
    tag = f"{args.run_tag}_{args.dataset}"
    return (
        out / "slates" / args.dataset / f"slates_phase4_l5_ablations_{args.run_tag}.parquet",
        out / "tables" / args.dataset / f"table10_l5_ablations_{tag}.csv",
        out / "tables" / args.dataset / f"l5_ablations_summary_{tag}.json",
    )


def adapter_path(args, variant):
    return common.ROOT / "outputs" / "checkpoints" / args.dataset / f"phase4_sid_{args.run_tag}_{variant}"


def ablation_config(reference, variant, args):
    if variant not in TRAINED or not reference.use_item_text or not reference.use_alignment_stage:
        raise ValueError("Training ablations require the locked two-stage, text-enabled reference")
    return replace(reference,
                   use_item_text=variant != TRAINED[0], use_alignment_stage=variant != TRAINED[1],
                   device="cuda", batch_size=args.infer_batch_size)


def training_rows(args, users):
    import pandas as pd

    proc = common.proc_dir(args)
    train = pd.read_parquet(proc / "orders.parquet", columns=["user_id", "order_seq", "split", "items"],
                            filters=[("split", "==", "train")])
    tuning = users.loc[users["val_role"].eq("tuning"), ["user_id", "val_role"]]
    val = pd.read_parquet(proc / "masks.parquet", filters=[
        ("split", "==", "val"), ("mask_id", "==", common.MASK), ("user_id", "in", tuning["user_id"].tolist()),
    ])
    if (train.empty or val.empty or not train["split"].eq("train").all() or not val["split"].eq("val").all()
            or not val["user_id"].isin(tuning["user_id"]).all() or not val["user_id"].is_unique):
        raise ValueError("Training requires train-only orders and one validation mask per tuning user")
    return train, val, tuning


def fit_ablation(variant, args, reference, items, names, sids, train):
    import torch
    from slate_basket.models.l5_llm import llm_cat_item as cat, llm_sid_gen as sid

    cfg = ablation_config(reference, variant, args)
    cfg.model_path = str(common.ROOT / args.model_dir)
    rec = sid.LLMSIDGenRecommender(items, sids, cfg, category_names=names)
    start = time.perf_counter()
    examples, tuning = rec.build_sft_examples(*train)
    token_ids = rec._prepare_vocabulary()
    rec.model = cat._adapter(rec.model, cfg, token_indices=token_ids,
                             adapt_head=not rec.model.config.tie_word_embeddings)
    aligned = 0
    if cfg.use_alignment_stage:
        dataset = cat._make_dataset(rec.tokenizer, rec.build_alignment_examples(), cfg.max_seq_length)
        aligned = len(dataset)
        cat._train_stage(rec.model, rec.tokenizer, cfg, dataset, epochs=cfg.alignment_epochs)
        del dataset
    fitted = common.stage()._fit_tuning_stage(rec, examples, tuning, rec._encode_basket_target)
    torch.cuda.synchronize()
    metadata = dict(fitted, variant=variant, config=asdict(cfg), n_alignment_examples=aligned,
                    training_split="train", val_role="tuning", training_seconds=time.perf_counter() - start)
    path = adapter_path(args, variant)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        rec.save(staged)
        (staged / "step4_training.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n",
                                                  encoding="utf-8")
        staged.rename(path)
    return rec, metadata


def branch_cache(cache, size, prefix_length):
    """Fork an immutable prompt cache into batched, independent candidate branches.

    Modern Qwen uses mutable DynamicCache layers. Clone the containers but
    expand (view) the prefix tensors, so Qwen's append operates on the fork.
    """
    def expand(tensor):
        if tensor.shape[0] != 1 or tensor.shape[-2] != prefix_length:
            raise ValueError("Expected a complete single-order SID prefix cache")
        return tensor.expand(size, *tensor.shape[1:])

    if isinstance(cache, tuple):
        return tuple((expand(key), expand(value)) for key, value in cache)
    if not hasattr(cache, "layers") or not cache.layers:
        raise ValueError("Model did not return a supported prompt KV cache")
    fork = copy.copy(cache)
    fork.layers = []
    for layer in cache.layers:
        branch = copy.copy(layer)
        branch.keys, branch.values = expand(layer.keys), expand(layer.values)
        fork.layers.append(branch)
    return fork


def cached_sid_logprobs(model, prompt_ids, sid_ids, *, chunk_size=32):
    """Exact full-vocabulary log P(SID | prefix), one prompt prefill per order."""
    import torch

    if not prompt_ids or not sid_ids or chunk_size < 1 or any(len(ids) != 4 for ids in sid_ids):
        raise ValueError("Expected a nonempty prompt and four atomic tokens per candidate")

    def token_logp(logits, tokens):
        logits = logits.float()
        return logits.gather(-1, tokens.unsqueeze(-1)).squeeze(-1) - logits.logsumexp(-1)

    device = model.device
    prompt = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    sids = torch.tensor(sid_ids, dtype=torch.long, device=device)
    with torch.inference_mode():
        prefill = model(input_ids=prompt, attention_mask=torch.ones_like(prompt), use_cache=True, logits_to_keep=1)
        first = prefill.logits[0, -1].float().log_softmax(-1)
        scores = []
        for chunk in sids.split(chunk_size):
            count = len(chunk)
            # The logits after t0, t1, t2 predict t1, t2, t3 respectively.
            out = model(
                input_ids=chunk[:, :3].contiguous(),
                attention_mask=torch.ones((count, prompt.shape[1] + 3), dtype=torch.long, device=device),
                past_key_values=branch_cache(prefill.past_key_values, count, prompt.shape[1]),
                # Qwen updates the cache even with use_cache=False when a cache is supplied.
                use_cache=True, logits_to_keep=3,
            )
            scores.append(first[chunk[:, 0]] + token_logp(out.logits[:, -3:], chunk[:, 1:]).sum(-1))
        result = torch.cat(scores).tolist()
    if not all(map(math.isfinite, result)):
        raise ValueError("Nonfinite candidate SID log-likelihood")
    return result


def basket_prompt(rec, history, observed):
    from slate_basket.models.l5_llm.llm_rerank import _prompt_ids

    return _prompt_ids(rec.tokenizer, rec.format_prompt(history, observed, common.K))[
        -max(1, rec.config.max_seq_length - rec.config.max_new_tokens):
    ]


def order_only_prompt(order_id):
    return f"Order ID: {order_id}"


def no_generated_context(rec, chunk_size):
    from slate_basket.models.l5_llm.llm_rerank import _encode

    token_cache = {}

    def generate(histories, observed, pools, scores, order_ids):
        slates, audits = [], []
        for h, o, pool in zip(histories, observed, pools, strict=True):
            excluded = set(o)
            eligible = [i for i in dict.fromkeys(pool) if i not in excluded]
            if len(eligible) < common.K:
                raise ValueError("Not enough unobserved pool candidates")
            tokens = []
            for item in eligible:
                if item not in token_cache:
                    token_cache[item] = _encode(rec.tokenizer, rec.sids[item])
                tokens.append(token_cache[item])
            log_probs = cached_sid_logprobs(rec.model, basket_prompt(rec, h, o), tokens, chunk_size=chunk_size)
            # Stable pool order breaks ties; BCT does not participate.
            slates.append([eligible[i] for i in sorted(range(len(log_probs)), key=log_probs.__getitem__, reverse=True)
                           [:common.K]])
            audits.append(dict(zip(common.AUDIT, (common.K, 0, 0, 0))))
        return slates, audits

    return generate


def parse_free_output(text, sid_to_item, pool, observed, bct_scores):
    """Count every attempt before clipping to K; categories are disjoint.

    Canonical allowed first occurrences count as valid. Unknown full SIDs,
    repeated allowed SIDs, and non-whitespace malformed fragments count as
    invalid/duplicate. Known but ineligible SIDs count separately (including
    repeated ineligible SIDs). EOS/left padding are removed before this parser.
    """
    from slate_basket.models.l5_llm.llm_rerank import _bct_rank, _fill

    eligible = set(pool) - set(observed)
    accepted, seen = [], set()
    invalid = outside = 0
    for match in ATTEMPT.finditer(text):
        token = match.group()
        item = sid_to_item.get(token)
        if item is None:
            invalid += 1
        elif item not in eligible:
            outside += 1
        elif item in seen:
            invalid += 1
        else:
            accepted.append(item)
            seen.add(item)
    chosen = accepted[:common.K]
    fallback = common.K - len(chosen)
    slate = _fill(chosen, _bct_rank(pool, observed, bct_scores, common.K), common.K) if fallback else chosen
    return slate, dict(zip(common.AUDIT, (len(accepted), invalid, outside, fallback)))


def decode_suffix(tokenizer, tokens):
    # SID symbols are special tokens. Stripping all special tokens would delete
    # precisely the output we are trying to measure.
    eos, pad = tokenizer.eos_token_id, tokenizer.pad_token_id
    kept = []
    for token in tokens:
        if token == eos:
            break
        if token != pad:
            kept.append(token)
    return tokenizer.decode(kept, skip_special_tokens=False)


def free_decoder(rec, *, order_only=False):
    from slate_basket.models.l5_llm.llm_rerank import _generate, _prompt_ids

    sid_to_item = {value: key for key, value in rec.sids.items()}

    def generate(histories, observed, pools, scores, order_ids):
        if order_only:
            # No catalog, candidates, H, O, format instructions or assistant prefill.
            prompts = [_prompt_ids(rec.tokenizer, order_only_prompt(order)) for order in order_ids]
        else:
            prompts = [basket_prompt(rec, h, o) for h, o in zip(histories, observed, strict=True)]
        emitted = _generate(rec.model, rec.tokenizer, prompts, rec.config.max_new_tokens)
        parsed = [parse_free_output(decode_suffix(rec.tokenizer, tokens), sid_to_item, pool, obs, bct)
                  for tokens, pool, obs, bct in zip(emitted, pools, observed, scores, strict=True)]
        return tuple(zip(*parsed, strict=True))

    return generate


def control_rows(args, focal, base):
    import numpy as np
    import pandas as pd

    # Same oracle-free frozen-pool exclusion rule; no BCT ranks. Uniform without replacement.
    rng = np.random.default_rng(args.seed)
    random = []
    for row in focal.itertuples(index=False):
        observed = set(row.observed_items)
        eligible = [int(i) for i in dict.fromkeys(row.candidate_pool) if i not in observed]
        random.append(rng.choice(eligible, common.K, replace=False).tolist())
    # Keep the actual stored training-Pop K-prefix and its original measured latency.
    pop = base.copy()
    random_rows = focal[common.KEYS].assign(
        dataset=args.dataset, checkpoint="uniform_frozen_pool", seed=args.seed,
        pool_id=args.pool_tag, k=common.K, slate=random, latency_ms=0.0, forward_passes=0,
    )
    return pd.concat([random_rows.assign(method=CONTROLS[0]), pop.assign(method=CONTROLS[1], k=common.K)],
                     ignore_index=True).assign(level="Control", run_tag=args.run_tag)


def raw_probe(stored, focal):
    """Compare the probe's stored non-fallback prefix to matched control prefixes."""
    import numpy as np

    methods = ("memorization_probe", *CONTROLS)
    groups = [stored.loc[stored["method"].eq(m)].set_index("user_id").reindex(focal["user_id"])
              for m in methods]
    lengths = groups[0]["raw_valid_count"].clip(upper=common.K).astype(int).to_numpy()
    targets = [set(t) for t in focal["target_items"]]
    points = np.array([[len(set(slate[:k]) & target) / len(target)
                        for slate, k, target in zip(g["slate"], lengths, targets, strict=True)]
                       for g in groups]).T
    # Matched raw budget for every order, including orders with zero accepted SIDs.
    # Collapse the bootstrap to two paired differences to keep the working set small.
    delta = points[:, :1] - points[:, 1:]
    rng = np.random.default_rng(common.BOOTSTRAP_SEED)
    draws = np.empty((common.N_BOOTSTRAP, len(CONTROLS)))
    for i in range(common.N_BOOTSTRAP):
        draws[i] = delta[rng.integers(len(focal), size=len(focal))].mean(axis=0)
    return dict(
        comparison="Order-ID-only free output, eligible prefix before BCT fill vs same-length control prefixes; "
                   "not proof of pretraining contamination",
        n_nonempty=int((lengths > 0).sum()), mean_accepted_slots=float(lengths.mean()),
        recall={m: float(v) for m, v in zip(methods, points.mean(axis=0), strict=True)},
        paired_delta_recall={
            name: dict(mean=float(delta[:, i].mean()), ci_low=float(np.quantile(draws[:, i], .025)),
                       ci_high=float(np.quantile(draws[:, i], .975))) for i, name in enumerate(CONTROLS)
        },
    )


def run(args, job_id):
    import gc
    import pandas as pd
    import torch
    from slate_basket.models.l5_llm.llm_sid_gen import LLMSIDGenConfig

    outputs = paths(args)
    with common.exclusive(args, "ablations", *outputs, *(adapter_path(args, m) for m in TRAINED)):
        ref_path, config = common.checkpoint_config(args, PARENT)
        require_matching_options(args, config)
        reference = LLMSIDGenConfig(**config)
        full, users = common.eligible_cohort(args)
        focal = common.stage().select_test_cohort(full.drop(columns="val_role"), users, args.max_test_orders)
        subset = len(focal) < len(full)
        focal = common.with_pools(args, focal, subset=subset)
        items, names, sids = common.catalog(args, need_sids=True, need_names=True)
        base = common.read_base(args, focal, {"Pop": "L0"}, subset=subset)
        histories = common.histories_for(args, focal, subset=subset)
        inputs = common.model_inputs(args, focal, histories, items)
        results, training = [], {}

        def append(method, checkpoint, generator):
            generated = common.generate_rows(args, method, str(checkpoint), focal, inputs, generator,
                                             synchronize=torch.cuda.synchronize)
            common.audit_summary(generated)
            results.append(generated)
            print(f"{method}: {len(generated):,} orders", flush=True)

        train = training_rows(args, users)
        for variant in TRAINED:
            torch.manual_seed(args.seed)
            rec, training[variant] = fit_ablation(variant, args, reference, items, names, sids, train)
            append(variant, adapter_path(args, variant), common.normal_generator(PARENT, rec))
            del rec
            gc.collect()
            torch.cuda.empty_cache()
        del train
        rec = common.load_recommender(PARENT, args, items, names, sids)
        append(PARENT, ref_path, common.normal_generator(PARENT, rec))
        append("no_generated_context", ref_path, no_generated_context(rec, args.sid_score_batch_size))
        append("no_constrained_decoding", ref_path, free_decoder(rec))
        append("memorization_probe", ref_path, free_decoder(rec, order_only=True))
        del rec, inputs
        gc.collect()
        torch.cuda.empty_cache()
        rows = pd.concat([*results, control_rows(args, focal, base)], ignore_index=True)
        del results, base
        metric_inputs = common.metric_input(args, items)

        def evaluate_stored(stored):
            common.check_coverage(stored, focal, LEVELS)
            checks = common.diagnostics(stored, focal)
            table, report = common.evaluate(stored, focal, histories, metric_inputs, LEVELS, PARENT, ABLATIONS)
            audit = {m: common.audit_summary(stored.loc[stored["method"].eq(m)]) for m in (PARENT, *ABLATIONS)}
            table = table.join(pd.DataFrame.from_dict(audit, orient="index"), on="method")
            probe = raw_probe(stored, focal)
            table["probe_pre_fill_matched_recall"] = table["method"].map(probe["recall"])
            table["latency_source"] = table["method"].map(
                lambda m: {"probe_pop": "stored_phase3_l4", "probe_random": "not_timed_no_model"}.get(
                    m, "measured_batch_wall_ms_per_order"
                )
            )
            return table, dict(report, diagnostics=checks, l5_audit=audit, memorization_probe_pre_fill=probe)

        common.publish(args, outputs, rows, evaluate_stored, dict(
            kind="l5_ablations", n_eligible_users=len(full), n_users=len(focal), n_test_orders=len(focal),
            max_test_orders=args.max_test_orders, ref_checkpoint=str(ref_path),
            probe_pop_baseline_path=str(common.baseline_path(args)),
            training=training, infer_batch_size=args.infer_batch_size, sid_score_batch_size=args.sid_score_batch_size,
            latency_definition="CUDA-synchronized batch wall time divided by actual batch size; excludes model load "
                               "and BCT scoring. Pop: inherited. Random: untimed (no model).",
        ), job_id)
        verify_outputs(args, job_id=job_id)
        print(f"PASS: five ablations × {len(focal):,} orders; {outputs[1]}; {outputs[2]}", flush=True)


def require_matching_options(args, reference):
    for option, key in TRAIN_OPTIONS.items():
        value = getattr(args, option)
        if value is not None and value != reference[key]:
            raise ValueError(f"--{option.replace('_', '-')} must match the locked reference ({reference[key]!r})")


def verify_outputs(args, *, job_id=None):
    from pyarrow.parquet import ParquetFile

    full = ParquetFile(common.proc_dir(args) / "users.parquet").metadata.num_rows
    n = min(args.max_test_orders or full, full)
    report = common.verify_receipt(args, paths(args), kind="l5_ablations", levels=LEVELS,
                                   audits=(PARENT, *ABLATIONS), rows_per_method=n, job_id=job_id)
    if (report["n_eligible_users"] != full or report["max_test_orders"] != args.max_test_orders
            or report["probe_pop_baseline_path"] != str(common.baseline_path(args))
            or report["ref_checkpoint"] != str((common.ROOT / args.sft_checkpoint).resolve())
            or report["infer_batch_size"] != args.infer_batch_size
            or report["sid_score_batch_size"] != args.sid_score_batch_size
            or report["paired_reference"] != PARENT
            or set(report["paired_deltas"]) != set(ABLATIONS) or set(report["training"]) != set(TRAINED)):
        raise ValueError("Receipt Table 10 provenance mismatch")
    for variant, log in report["training"].items():
        cfg = log["config"]
        require_matching_options(args, cfg)
        if (log["val_role"] != "tuning" or log["training_split"] != "train"
                or cfg["use_item_text"] != (variant != TRAINED[0])
                or cfg["use_alignment_stage"] != (variant != TRAINED[1])
                or (log["n_alignment_examples"] > 0) != cfg["use_alignment_stage"]
                or min(log["n_train_examples"], log["n_tuning_examples"]) < 1
                or not (adapter_path(args, variant) / "step4_training.json").is_file()
                or not (adapter_path(args, variant) / "adapter_model.safetensors").is_file()):
            raise ValueError(f"Receipt training isolation mismatch: {variant}")
    probe = report["memorization_probe_pre_fill"]
    if (not 0 <= probe["n_nonempty"] <= n or not 0 <= probe["mean_accepted_slots"] <= common.K
            or set(probe["recall"]) != {"memorization_probe", *CONTROLS}
            or any(not 0 <= v <= 1 for v in probe["recall"].values())
            or set(probe["paired_delta_recall"]) != set(CONTROLS)):
        raise ValueError("Receipt is missing the pre-fill memorization comparison")
    return report


class GreedyPenaltyModel:
    """Forward a single per-call generate override without changing the shared model."""

    def __init__(self, model, penalty):
        self.model, self.penalty = model, penalty
        self.device = model.device

    def eval(self):
        self.model.eval()
        return self

    def generate(self, **kwargs):
        return self.model.generate(**kwargs, repetition_penalty=self.penalty)


def greedy_decoder(rec, penalty):
    # Call the original recommender and _generate, including its batching,
    # left-padding, EOS, token cap, Trie, tie breaks and BCT-only fallback.
    view = copy.copy(rec)
    view.model = GreedyPenaltyModel(rec.model, penalty)
    return common.normal_generator(PARENT, view)


def exact_decoder(rec, *, keep_prefix, chunk_size, on_slot1=None, scorer=cached_sid_logprobs):
    """Full-vocabulary log P(4 SID tokens); legality masks items, not softmax."""
    from slate_basket.models.l5_llm.llm_rerank import _encode

    (space,) = _encode(rec.tokenizer, " ")
    eos = rec.tokenizer.eos_token_id
    forbidden = {space, eos, rec.tokenizer.pad_token_id}
    if eos is None or space == eos or rec.config.max_new_tokens < 5 * common.K:
        raise ValueError("Token cap must allow 10 four-token SIDs, nine separators and EOS")
    encoded = {}
    n_completed = 0

    def generate(histories, observed, pools, scores, order_ids):
        nonlocal n_completed
        slates, audits = [], []
        for history, obs, pool, order in zip(histories, observed, pools, order_ids, strict=True):
            excluded = set(obs)
            # Preserve frozen-pool order for tie breaks, as in no_generated_context.
            legal = [item for item in dict.fromkeys(pool) if item not in excluded]
            if len(legal) < common.K:
                raise ValueError(f"{order}: insufficient distinct legal candidates")
            for item in legal:
                if item not in encoded:
                    sid = rec.sids[item]
                    ids = _encode(rec.tokenizer, sid)
                    if not SID.fullmatch(sid) or len(ids) != 4 or forbidden.intersection(ids):
                        raise ValueError(f"{item}: SID must encode to four atomic non-delimiter tokens")
                    encoded[item] = tuple(ids)
            if len({encoded[item] for item in legal}) != len(legal):
                raise ValueError(f"{order}: ambiguous legal SID mapping")
            prompt = basket_prompt(rec, history, obs)

            def score():
                values = scorer(rec.model, prompt, [encoded[i] for i in legal], chunk_size=chunk_size)
                if len(values) != len(legal) or not all(map(math.isfinite, values)):
                    raise ValueError(f"{order}: incomplete or nonfinite exact SID scores")
                return values

            selected = []
            if not keep_prefix:
                values = score()
                score_by_item = dict(zip(legal, values, strict=True))
                selected = sorted(legal, key=score_by_item.__getitem__, reverse=True)[:common.K]
                if on_slot1:
                    on_slot1(order, prompt, legal, values, selected[0])
            else:
                for slot in range(1, common.K + 1):
                    values = score()
                    best = max(range(len(values)), key=values.__getitem__)
                    item = legal[best]
                    if slot == 1 and on_slot1:
                        on_slot1(order, prompt, legal, values, item)
                    legal.pop(best)
                    selected.append(item)
                    if slot < common.K:
                        # Same token IDs emitted by TokenTrieLogitsProcessor in
                        # the original one-shot generate: SID + atomic space.
                        # No EOS, text re-tokenization or prompt re-truncation.
                        prompt = [*prompt, *encoded[item], space]
            slates.append(selected)
            audits.append(dict(zip(common.AUDIT, (common.K, 0, 0, 0), strict=True)))
            n_completed += 1
            if keep_prefix and n_completed % 128 == 0:
                print(f"{ARM_C}: completed {n_completed:,} orders", flush=True)
        return slates, audits

    return generate


class Slot1Audit:
    """Independently score C and D and compare aligned candidates, not just winners."""

    def __init__(self):
        self.c = {}
        self.diffs = {}

    def record_c(self, order, prompt, items, scores, winner):
        if order in self.c:
            raise ValueError(f"Duplicate C slot-1 order: {order}")
        self.c[order] = (tuple(prompt), tuple(items), tuple(scores), winner)

    def compare_d(self, order, prompt, items, scores, winner):
        p, candidates, c_scores, c_winner = self.c.pop(order)
        if p != tuple(prompt) or candidates != tuple(items):
            raise ValueError(f"{order}: C/D slot-1 prompt or candidate order differs")
        diff = max(abs(c - d) for c, d in zip(c_scores, scores, strict=True))
        self.diffs[order] = diff
        if diff > SLOT1_ATOL or c_winner != winner:
            raise ValueError(f"{order}: C/D slot-1 invariant failed: max_abs_score_diff={diff:.8g}, "
                             f"item_match={c_winner == winner}")


def slot1_report(stored, focal, args):
    if not {ARM_C, ARM_D}.issubset(args.arms):
        return dict(slot1_audit_status="not_run_both_exact_arms_required", slot1_orders_checked=0,
                    slot1_exact_item_match_rate=None, slot1_max_abs_score_diff=None, slot1_atol=SLOT1_ATOL)
    target = focal.set_index(common.KEYS).index
    c, d = [stored.loc[stored["method"].eq(m)].set_index(common.KEYS, verify_integrity=True).loc[target]
            for m in (ARM_C, ARM_D)]
    match = float(c["slate"].str[0].eq(d["slate"].str[0]).mean())
    diffs = d["slot1_abs_score_diff"].tolist()
    if match != 1.0 or not all(math.isfinite(x) and 0 <= x <= SLOT1_ATOL for x in diffs):
        raise ValueError("Stored C/D slot-1 equivalence failed")
    return dict(slot1_audit_status="PASS", slot1_orders_checked=len(focal), slot1_exact_item_match_rate=match,
                slot1_max_abs_score_diff=max(diffs), slot1_atol=SLOT1_ATOL)


def slot_diagnostics(stored, focal, histories, cats):
    import numpy as np
    import pandas as pd

    lookup = {tuple(key): set(t) for key, t in zip(focal[common.KEYS].itertuples(index=False, name=None),
                                                  focal["target_items"], strict=True)}
    records = []
    for method, rows in stored.groupby("method", sort=False):
        accum = np.zeros((common.K, len(SLOT_COLUMNS) - 3))
        for row in rows.itertuples(index=False):
            targets = lookup[tuple(getattr(row, key) for key in common.KEYS)]
            target_cats = {cats[t] for t in targets}
            history = histories[row.user_id]
            seen_cats, hit_cats = set(), set()
            n_hit = 0
            for slot, item in enumerate(row.slate):
                category = cats[item]
                seen_cats.add(category)
                hit = item in targets
                new_hit_cat = hit and category not in hit_cats
                if hit:
                    n_hit += 1
                    hit_cats.add(category)
                repeat = item in history
                accum[slot] += (hit, new_hit_cat, n_hit / len(targets), len(hit_cats) / len(target_cats),
                                repeat, not repeat, len(seen_cats))
        records.extend((method, i, len(rows), *vals) for i, vals in enumerate(accum / len(rows), 1))
    return pd.DataFrame.from_records(records, columns=SLOT_COLUMNS)


def decoder_paths(args):
    out = common.ROOT / "outputs"
    tag = f"_{args.run_tag}"
    tables = out / "tables" / args.dataset
    return (out / "slates" / args.dataset / f"slates_step7_decoder_decomp{tag}.parquet",
            tables / f"table10_decoder_decomposition{tag}.csv",
            tables / f"decoder_slot_diagnostics{tag}.csv",
            tables / f"decoder_decomposition_summary{tag}.json")


def decoder_levels(args):
    return {**dict.fromkeys((*args.arms, ARM_E0), "L5"), **DECODER_BASES}


def decoder_contrasts(args):
    available = decoder_levels(args)
    requested = [(ARM_B, ARM_A), (ARM_C, ARM_B), (ARM_D, ARM_C), (ARM_D, ARM_A),
                 (ARM_E, ARM_E0), (ARM_E, ARM_B)]
    requested += [(arm, ref) for arm in (*args.arms, ARM_E0) for ref in ("BCT", "Coverage-Greedy")]
    return [(left, right) for left, right in requested if left in available and right in available]


def decoder_statistics(stored, focal, histories, metric_inputs, args):
    import numpy as np
    import pandas as pd
    from slate_basket.analysis.study1_misalignment import score_stored_slates

    cats, prices, stats = metric_inputs
    methods = decoder_levels(args)
    n = len(focal)
    # Exactly one focal order per user, so draw n user clusters with replacement.
    if n == 0 or not focal["user_id"].is_unique:
        raise ValueError("Expected one focal order per user cluster")
    values = np.empty((n, len(methods), len(common.METRICS)))
    records = []
    keys = focal.set_index(common.KEYS).index
    for i, (method, level) in enumerate(methods.items()):
        rows = stored.loc[stored["method"].eq(method)]
        scored = score_stored_slates(rows, focal, cats, histories, stats, item_to_price=prices, k=common.K)
        scored = scored.set_index(common.KEYS, verify_integrity=True).loc[keys]
        values[:, i] = scored[list(common.METRICS)].to_numpy(dtype=float)
        timings = scored["latency_ms"].to_numpy(float)
        if not np.isfinite(timings).all() or (timings < 0).any() or (method not in DECODER_BASES and timings.mean() <= 0):
            raise ValueError(f"{method}: missing or invalid latency telemetry")
        sec_per_order = float(timings.mean()) / 1000
        source = ("stored_phase3_l4" if method in DECODER_BASES else
                  "stored_covrl" if method == ARM_E0 and not args.fresh_covrl_reference else "measured_this_run")
        fallback = 0.0 if method in DECODER_BASES else common.audit_summary(rows)["fallback_rate"]
        records.append(dict(method=method, level=level, k=common.K, n_orders=n, fallback_rate=fallback,
                            fallback_applicable=method not in DECODER_BASES, appendix_c1="PASS",
                            p50_latency_ms=float(np.median(timings)), sec_per_order=sec_per_order,
                            orders_per_min=60 / sec_per_order if sec_per_order else None, latency_source=source))
    valid = np.isfinite(values)
    if np.isinf(values).any() or not valid[:, :, :2].all() or not (valid == valid[:, :1]).all():
        raise ValueError("Expected finite and matched eligibility across arms")
    valid = valid[:, 0].astype(float)
    totals = np.nan_to_num(values, copy=False).reshape(n, -1)

    def means(sums, counts):
        sums = sums.reshape(-1, len(methods), len(common.METRICS))
        return np.divide(sums, counts[:, None, :], out=np.full_like(sums, np.nan), where=counts[:, None, :] > 0)

    point = means(totals.sum(axis=0), valid.sum(axis=0, keepdims=True))[0]
    draws = np.empty((common.N_BOOTSTRAP, len(methods), len(common.METRICS)))
    rng = np.random.default_rng(common.BOOTSTRAP_SEED)
    for start in range(0, len(draws), 32):
        weights = np.stack([np.bincount(rng.integers(n, size=n), minlength=n)
                            for _ in range(min(32, len(draws) - start))]).astype(float)
        draws[start:start + len(weights)] = means(weights @ totals, weights @ valid)

    indexes = {name: i for i, name in enumerate(methods)}
    contrasts = {}
    for left, right in decoder_contrasts(args):
        i, j = indexes[left], indexes[right]
        diff = draws[:, i] - draws[:, j]
        results = {}
        for k, metric in enumerate(common.METRICS):
            sample = diff[np.isfinite(diff[:, k]), k]
            low, high = map(float, np.quantile(sample, [.025, .975])) if len(sample) else (None, None)
            delta = point[i, k] - point[j, k]
            results[metric] = dict(mean=float(delta) if np.isfinite(delta) else None, ci_low=low, ci_high=high,
                                   n_users=int(valid[:, k].sum()), n_valid_resamples=len(sample))
        contrasts[f"{left} - {right}"] = results
    for i, row in enumerate(records):
        row.update({metric: float(v) if np.isfinite(v) else None
                    for metric, v in zip(common.METRICS, point[i], strict=True)})
    return pd.DataFrame.from_records(records), contrasts


def locked_variant(args):
    return "qwen1p5b_pilot2k_full" if args.dataset == "instacart" else "qwen1p5b_full"


def decoder_focal(args):
    full, users = common.eligible_cohort(args)
    size = LOCKED_COHORT_SIZE[args.dataset]
    locked = (common.stage().select_test_cohort(full.drop(columns="val_role"), users, size)
              if args.dataset == "instacart" else full)
    if len(locked) != size:
        raise ValueError(f"Expected the locked {size:,}-order {args.dataset} cohort")
    # Keep established batch boundaries for A, including on the 128-order
    # OR2 smoke. Do not independently resample the old Instacart 2k cohort.
    focal = locked.iloc[:args.max_orders] if args.max_orders else locked
    subset = len(focal) < len(full)
    focal = common.with_pools(args, focal, subset=subset)
    if not focal["order_id"].is_unique:
        raise ValueError("Step 7 requires unique focal order IDs for the decoder audit")
    return focal, subset


def reference_paths(args):
    out = common.ROOT / "outputs" / "slates" / args.dataset
    variant = locked_variant(args)
    suffix = "_n2000" if args.dataset == "instacart" else ""
    parent = (out / f"slates_phase4_l5_ablations_{variant}.parquet" if args.dataset != "complete_journey"
              else out / f"slates_l5_{variant}_{args.pool_tag}_seed{args.seed}.parquet")
    return parent, out / f"slates_l5_covrl_{variant}_{args.pool_tag}_seed{args.seed}{suffix}.parquet"


def stored_reference(path, args, focal, method, checkpoint):
    import pandas as pd

    rows = pd.read_parquet(path, filters=[
        *common.TEST_FILTER, ("method", "==", method), ("user_id", "in", focal["user_id"].tolist()),
    ])
    common.require_metadata(rows, dataset=args.dataset, pool_id=args.pool_tag, seed=args.seed, k=common.K)
    if not rows["checkpoint"].map(lambda p: p in (checkpoint.name, str(checkpoint))).all():
        raise ValueError(f"{path}: reference checkpoint differs from frozen adapter")
    common.check_coverage(rows, focal, {method: "L5"})
    return rows


def endpoint_report(stored, args, focal):
    parent, _ = reference_paths(args)
    report = {}
    for arm, reference in ((ARM_A, PARENT), (ARM_D, "no_generated_context")):
        if arm not in args.arms:
            continue
        if arm == ARM_D and args.dataset == "complete_journey":
            report[arm] = {"status": "not_available_no_historical_table10_arm"}
            continue
        baseline = stored_reference(parent, args, focal, reference, args.sft_checkpoint.resolve())
        actual = stored.loc[stored["method"].eq(arm)].set_index(common.KEYS, verify_integrity=True)
        ref = baseline.set_index(common.KEYS, verify_integrity=True)
        n_match = int(actual["slate"].map(tuple).loc[ref.index].eq(ref["slate"].map(tuple)).sum())
        print(f"{arm} historical endpoint: {n_match:,}/{len(ref):,} identical ordered slates", flush=True)
        if n_match != len(ref):
            raise ValueError(f"{arm}: failed historical endpoint reproduction ({n_match}/{len(ref)})")
        report[arm] = dict(status="PASS", n_orders=len(ref), n_identical_slates=n_match, source=str(parent))
    return report


def verify_decoder_smoke(run_tag):
    """Require the OR2 128-order all-arm receipt before a full OR2/IC submission."""
    argv = ["--mode", "decoder_decomp", "--dataset", "online_retail_ii", "--max-orders", "128", "--run-tag", run_tag]
    _, args = parse_args(argv)
    report = common.read_json(decoder_paths(args)[3])
    argv += ["--infer-batch-size", str(report["infer_batch_size"]), "--exact-batch-size", str(report["exact_batch_size"])]
    if report["fresh_covrl_reference"] is True:
        argv += ["--fresh-covrl-reference"]
    _, args = parse_args(argv)
    verify_decoder_outputs(args)
    print(f"PASS: verified all-arm OR2 128-order smoke ({run_tag})", flush=True)


def decoder_identity(args):
    return dict(common.identity(args), kind="decoder_decomp", arms=list(args.arms), max_orders=args.max_orders,
                infer_batch_size=args.infer_batch_size, exact_batch_size=args.exact_batch_size,
                fresh_covrl_reference=args.fresh_covrl_reference)


def covrl_reference(args, focal, checkpoint):
    rows = stored_reference(reference_paths(args)[1], args, focal, COVRL, checkpoint)
    # Step 3 stores the other three counters; the constrained decoder cannot
    # emit a parsed out-of-pool/observed SID. C.1 also checks actual slates.
    if "out_of_pool_or_observed_count" not in rows:
        rows = rows.assign(out_of_pool_or_observed_count=0)
    common.audit_summary(rows)
    return rows.assign(method=ARM_E0, checkpoint=str(checkpoint))


def run_decoder_decomposition(args, job_id):
    import gc
    import pandas as pd
    import torch
    from slate_basket.evaluation.slate_store import load_slates, save_slates

    slate_path, table_path, slot_path, summary_path = decoder_paths(args)
    with common.exclusive(args, "decoder-decomp", slate_path, table_path, slot_path, summary_path):
        sft_path, _ = common.checkpoint_config(args, PARENT)
        covrl_path, _ = common.checkpoint_config(args, COVRL)
        generation_config = common.read_json(common.ROOT / args.model_dir / "generation_config.json")
        if generation_config["repetition_penalty"] != 1.1:
            raise ValueError("Frozen backbone no longer has the historical repetition_penalty=1.1")
        focal, subset = decoder_focal(args)
        base = common.read_base(args, focal, DECODER_BASES, subset=subset)
        results = []
        if not args.fresh_covrl_reference:
            results.append(covrl_reference(args, focal, covrl_path))
        items, names, sids = common.catalog(args, need_sids=True, need_names=True)
        histories = common.histories_for(args, focal, subset=subset)
        if any(arm in args.arms for arm in (ARM_A, ARM_B, ARM_E)) or args.fresh_covrl_reference:
            inputs = common.model_inputs(args, focal, histories, items)
        else:
            inputs = ([histories[u] for u in focal["user_id"]], focal["observed_items"].map(list).tolist(),
                      focal["candidate_pool"].map(list).tolist(), [None] * len(focal))
        audit = Slot1Audit() if {ARM_C, ARM_D}.issubset(args.arms) else None

        def generate(arm, checkpoint, decoder, *, exact=False):
            print(f"{arm}: starting {len(focal):,} orders", flush=True)
            timing_args = copy.copy(args)
            if exact:
                # Exact scoring is order-local: record genuine per-order latency.
                timing_args.infer_batch_size = 1
            rows = common.generate_rows(timing_args, arm, str(checkpoint), focal, inputs, decoder,
                                        synchronize=torch.cuda.synchronize)
            if arm == ARM_D and audit is not None:
                if audit.c or len(audit.diffs) != len(focal):
                    raise ValueError("Incomplete C/D slot-1 comparison")
                rows = rows.assign(slot1_abs_score_diff=rows["order_id"].map(audit.diffs))
            common.audit_summary(rows)
            print(f"{arm}: {len(rows):,} orders, {60_000 / rows['latency_ms'].mean():.2f} orders/min", flush=True)
            results.append(rows)

        if any(arm in args.arms for arm in DECODER_ARMS[:4]):
            sft = common.load_recommender(PARENT, args, items, names, sids)
            for arm, penalty in ((ARM_A, 1.1), (ARM_B, 1.0)):
                if arm in args.arms:
                    generate(arm, sft_path, greedy_decoder(sft, penalty))
            for arm, keep_prefix in ((ARM_C, True), (ARM_D, False)):
                if arm in args.arms:
                    callback = (audit.record_c if keep_prefix else audit.compare_d) if audit else None
                    generate(arm, sft_path, exact_decoder(sft, keep_prefix=keep_prefix,
                                                         chunk_size=args.exact_batch_size, on_slot1=callback),
                             exact=True)
            del sft
            gc.collect()
            torch.cuda.empty_cache()
        if ARM_E in args.arms or args.fresh_covrl_reference:
            covrl = common.load_recommender(COVRL, args, items, names, sids)
            if ARM_E in args.arms:
                generate(ARM_E, covrl_path, greedy_decoder(covrl, 1.0))
            if args.fresh_covrl_reference:
                generate(ARM_E0, covrl_path, greedy_decoder(covrl, 1.1))
            del covrl
            gc.collect()
            torch.cuda.empty_cache()

        rows = pd.concat([*results, base], ignore_index=True).assign(run_tag=args.run_tag, step7_job_id=job_id)
        slate_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=slate_path.parent) as tmp:
            staged = Path(tmp) / slate_path.name
            save_slates(rows, staged)
            stored = load_slates(staged)
            common.check_coverage(stored, focal, decoder_levels(args))
            checks = common.diagnostics(stored, focal)
            slot1 = slot1_report(stored, focal, args)
            print(f"C/D slot 1: {json.dumps(slot1, allow_nan=False)}", flush=True)
            endpoints = endpoint_report(stored, args, focal)
            metric_inputs = common.metric_input(args, items)
            table, contrasts = decoder_statistics(stored, focal, histories, metric_inputs, args)
            slots = slot_diagnostics(stored, focal, histories, metric_inputs[0])
            validate_decoder_tables(table, slots, args, len(focal))
            throughput = {}
            for row in table.itertuples(index=False):
                if row.method in DECODER_BASES:
                    continue
                throughput[row.method] = dict(
                    latency_source=row.latency_source, orders_per_min=row.orders_per_min,
                    sec_per_order=row.sec_per_order, projected_full_or2_seconds=2770 * row.sec_per_order,
                    projected_full_ic2k_seconds=2000 * row.sec_per_order,
                )
            total = sum(r["sec_per_order"] for r in throughput.values() if r["latency_source"] == "measured_this_run")
            summary = dict(
                decoder_identity(args), **slot1, slurm_job_id=job_id, n_orders=len(focal),
                n_bootstrap=common.N_BOOTSTRAP, bootstrap_seed=common.BOOTSTRAP_SEED, ci_level=.95,
                paired_contrasts=contrasts, diagnostics=checks, endpoint_reproduction=endpoints,
                throughput=throughput, projected_generated_arms_or2_seconds=2770 * total,
                projected_generated_arms_ic2k_seconds=2000 * total, cuda_device=torch.cuda.get_device_name(),
                latency_definition="CUDA-synchronized ms per order; greedy latency amortized over each batch. "
                                   "Exact arms timed individually. Projections exclude model load, BCT and evaluation.",
                slot_hit_definition="New category hit requires a target item whose category was not hit earlier.",
                repeat_definition="Item appeared in history (train and val orders before focal test order).",
                sft_checkpoint=str(sft_path), covrl_checkpoint=str(covrl_path),
                covrl_rep1p1_source=("measured_this_run" if args.fresh_covrl_reference else
                                     str(reference_paths(args)[1])),
                base_path=str(common.baseline_path(args)), slate_path=str(slate_path), table_path=str(table_path),
                slot_path=str(slot_path),
            )
            os.link(staged, slate_path)
        common.atomic(table_path, lambda tmp: table.to_csv(tmp, index=False))
        common.atomic(slot_path, lambda tmp: slots.to_csv(tmp, index=False))
        common.atomic(summary_path, lambda tmp: tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                                              encoding="utf-8"))
    print(f"PASS: Step 7, {len(focal):,} orders; {summary_path}", flush=True)


def validate_decoder_tables(table, slots, args, n):
    import numpy as np

    methods = decoder_levels(args)
    if (not table["method"].is_unique or set(table["method"]) != set(methods)
            or not table["n_orders"].eq(n).all() or not table["appendix_c1"].eq("PASS").all()
            or not table["level"].eq(table["method"].map(methods)).all()):
        raise ValueError("Incorrect Step 7 table method set, order count or C.1 status")
    if (tuple(slots.columns) != SLOT_COLUMNS or set(slots["method"]) != set(methods)
            or not slots["n_orders"].eq(n).all() or not np.isfinite(slots.iloc[:, 3:].to_numpy()).all()):
        raise ValueError("Incomplete Step 7 slot diagnostics")
    for row in table.itertuples(index=False):
        group = slots.loc[slots["method"].eq(row.method)].sort_values("slot")
        if group["slot"].tolist() != list(range(1, common.K + 1)):
            raise ValueError(f"{row.method}: incomplete slot diagnostics")
        cumulative = group[["cumulative_recall", "cumulative_catcov", "unique_category_count"]]
        if ((np.diff(cumulative.to_numpy(), axis=0) < -1e-12).any()
                or not np.allclose(cumulative.iloc[-1, :2], (row.recall, row.catcov), rtol=0, atol=1e-12)):
            raise ValueError(f"{row.method}: inconsistent cumulative metrics")


def verify_decoder_outputs(args, *, job_id=None):
    """CPU-only acceptance of this job's four outputs; never infer or bootstrap again."""
    import pandas as pd
    from slate_basket.evaluation.slate_store import load_slates

    slate_path, table_path, slot_path, summary_path = decoder_paths(args)
    report = common.read_json(summary_path)
    expected = dict(decoder_identity(args), n_bootstrap=common.N_BOOTSTRAP, bootstrap_seed=common.BOOTSTRAP_SEED,
                    ci_level=.95, slate_path=str(slate_path), table_path=str(table_path), slot_path=str(slot_path))
    if (any(report.get(k) != v for k, v in expected.items()) or not report.get("slurm_job_id")
            or (job_id is not None and report["slurm_job_id"] != job_id)):
        raise ValueError("Step 7 receipt provenance mismatch")
    focal, _ = decoder_focal(args)
    stored = load_slates(slate_path)
    common.require_metadata(stored, dataset=args.dataset, pool_id=args.pool_tag, seed=args.seed,
                            k=common.K, run_tag=args.run_tag, step7_job_id=report["slurm_job_id"])
    common.check_coverage(stored, focal, decoder_levels(args))
    slot1 = slot1_report(stored, focal, args)
    if (report["n_orders"] != len(focal) or any(report[k] != v for k, v in slot1.items())
            or report["diagnostics"] != common.diagnostics(stored, focal)
            or report["endpoint_reproduction"] != endpoint_report(stored, args, focal)
            or set(report["paired_contrasts"]) != {f"{a} - {b}" for a, b in decoder_contrasts(args)}):
        raise ValueError("Step 7 receipt is missing required diagnostic evidence")
    validate_decoder_tables(pd.read_csv(table_path), pd.read_csv(slot_path), args, len(focal))
    return report


def parse_args(argv=None):
    p = common.arg_parser(__doc__)
    p.set_defaults(infer_batch_size=None)
    p.add_argument("--mode", choices=("ablations", "decoder_decomp"), default="ablations")
    p.add_argument("--max-orders", type=int, help="Step 7 only: 0/default = locked full cohort (IC: fixed 2,000)")
    p.add_argument("--exact-batch-size", type=int, help="Step 7 only: candidate suffixes per KV-cache fork (default 32)")
    p.add_argument("--arms", nargs="+", choices=DECODER_ARMS, help="Step 7 only: default all five generated arms")
    p.add_argument("--fresh-covrl-reference", action="store_true", help="Step 7 small-run only: generate CovRL rep=1.1")
    p.add_argument("--max-test-orders", type=int, default=0, help="0 = full cohort; positive = stratified pilot")
    p.add_argument("--sid-score-batch-size", type=int, default=32, help="Candidate suffixes per KV-cache fork")
    for name in TRAIN_OPTIONS:
        flag = "--" + name.replace("_", "-")
        if name == "include_history_counts":
            p.add_argument(flag, action="store_true", default=None, help="Assert the reference uses history counts")
        else:
            p.add_argument(flag, type=int, help="Assert the value in the locked reference's training config")
    args = p.parse_args(argv)
    if args.infer_batch_size is None:
        args.infer_batch_size = 16 if args.mode == "decoder_decomp" else 8
    common.validate_common(p, args)
    if args.mode == "decoder_decomp":
        if (args.seed != 13 or args.pool_tag != "main_N200"
                or (common.ROOT / args.model_dir).resolve() != (common.ROOT / LOCKED_MODEL_DIR).resolve()):
            p.error("Step 7 requires the frozen Qwen2.5-1.5B backbone, main_N200 and seed 13")
        if (args.max_test_orders != 0 or args.sid_score_batch_size != 32
                or any(getattr(args, o) is not None for o in TRAIN_OPTIONS)):
            p.error("Use --max-orders and --exact-batch-size; Step 7 does not train")
        args.max_orders = 0 if args.max_orders is None else args.max_orders
        args.exact_batch_size = 32 if args.exact_batch_size is None else args.exact_batch_size
        if not 0 <= args.max_orders <= LOCKED_COHORT_SIZE[args.dataset] or args.exact_batch_size < 1:
            p.error("Invalid Step 7 order cap or exact batch size")
        if args.fresh_covrl_reference and not 0 < args.max_orders <= 128:
            p.error("--fresh-covrl-reference requires an explicit --max-orders in 1..128")
        chosen = args.arms or DECODER_ARMS
        if len(chosen) != len(set(chosen)):
            p.error("--arms must not repeat any arm")
        args.arms = tuple(arm for arm in DECODER_ARMS if arm in chosen)
        ckpt = common.ROOT / "outputs" / "checkpoints" / args.dataset
        v = locked_variant(args)
        locked = ckpt / f"llm_sid_gen_{v}_seed{args.seed}"
        if args.sft_checkpoint is not None and (common.ROOT / args.sft_checkpoint).resolve() != locked.resolve():
            p.error("Step 7 cannot override the frozen SFT adapter")
        args.sft_checkpoint = locked
        args.covrl_checkpoint = ckpt / f"llm_sid_gen_covrl_{v}_{args.pool_tag}_seed{args.seed}"
        return p, args
    if (args.max_orders is not None or args.exact_batch_size is not None or args.arms is not None
            or args.fresh_covrl_reference):
        p.error("Step 7 options require --mode decoder_decomp")
    if args.sft_checkpoint is None:
        p.error("--sft-checkpoint is required")
    if args.max_test_orders < 0 or args.sid_score_batch_size < 1:
        p.error("Invalid cohort cap or SID candidate batch size")
    return p, args


def main(argv=None):
    p, args = parse_args(argv)
    decoder = args.mode == "decoder_decomp"
    if args.verify_only:
        verify = verify_decoder_outputs if decoder else verify_outputs
        print(json.dumps(verify(args, job_id=os.getenv("EXPCTL_SLURM_JOB_ID")), allow_nan=False))
        return
    import torch

    job_id = os.getenv("SLURM_JOB_ID")
    if not job_id or not torch.cuda.is_available():
        p.error("Table 10 requires a Slurm GPU allocation")
    (run_decoder_decomposition if decoder else run)(args, job_id)


if __name__ == "__main__":
    main()
