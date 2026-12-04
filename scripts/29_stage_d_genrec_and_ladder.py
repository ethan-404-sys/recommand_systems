#!/usr/bin/env python3
"""Stage D cross-model next-item and controlled ladder; no downloads or implicit inputs."""

from __future__ import annotations

import fcntl
import itertools
import os
import re
import stat
import sys
from collections import Counter
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from slate_basket.evaluation.ladder_diagnostics import (
    inspect_stage_d_artifacts,
    normalized_stage_d_arguments,
    parse_stage_d_args,
    verify_stage_d_receipt,
)

# Reuse the frozen Stage C receipt, physical compartment and chronology checks.
C = import_module("27_stage_c_amazon_relational")
PROTOCOL = "stage_d_genrec_and_ladder/v5"


def _verify_receipt_cli(argv):
    """Lightweight batch epilogue: only stdlib, no model runtime or plotting."""
    parser, args = parse_stage_d_args(argv, "Verify the receipt against the original Stage D invocation")
    try:
        receipt = C._strict_object(args.output_dir / "receipt.json")
        verify_stage_d_receipt(receipt, args, dataset=C.DATASET, protocol=PROTOCOL, job_id=os.environ.get("SLURM_JOB_ID"))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"STAGE_D_RECEIPT_OK {args.output_dir / 'receipt.json'}")
    return 0


if __name__ == "__main__" and sys.argv[1:2] == ["--verify-receipt"]:
    raise SystemExit(_verify_receipt_cli(sys.argv[2:]))

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from torch import nn
from torch.nn import functional as F

from slate_basket.data.amazon_relational import (
    TRAIN_COMPAT_RULE_SOURCE,
    AmazonModelData,
    AmazonRelationalData,
    CompatibilityOracle,
    NextItemEvent,
    TrainCompatibilityTable,
    extract_text_interfaces,
    fit_train_compatibility,
    make_prediction_request,
    train_group_ends,
)
from slate_basket.evaluation.compatibility import (
    RELATION_DEFINITION,
    FrozenDualTowerScorer,
    fit_leaf_strictness_threshold,
    freeze_stage_c_pools,
    r6a_excluded_items,
)
from slate_basket.evaluation.ladder_diagnostics import (
    DEPLOYMENT_PAIRS,
    comparison_a_slates,
    comparison_b_slates,
    compute_return_proxy_correlation,
    diagnostic_slate_path,
    diagnostic_slot_contexts,
    evaluate_ladder_deployment_contrasts,
    expand_r0_collision_buckets,
    finish_ladder_diagnostics,
    fit_price_tiers,
    fit_stage_d_rq,
    freeze_ladder_slot_pools,
    lc_rec_training_budget,
    paired_pie_contrasts,
    rank_candidate_buckets,
    run_capacity_sweep,
    score_stage_d_slates,
    split_reference_parents_70_10_20,
    stage_d_capacity_sizes,
    stage_d_rq_reconstruct,
    stage_d_rq_sids,
    summarize_stage_d_metrics,
    write_diagnostic_rows,
)
from slate_basket.models.l1_independent.hstu import HSTUConfig, HSTUNextItemRecommender
from slate_basket.models.l4_generative.diger import DIGERRecommender
from slate_basket.models.l4_generative.etegrec import ETEGRecRecommender
from slate_basket.models.l4_generative.t5_sid_backbone import T5SIDBackbone, T5SIDConfig
from slate_basket.models.l4_generative.tiger import (
    NextItemFitConfig,
    _next_item_batches,
    _prepare_sequences,
)
from slate_basket.models.l5_llm.lc_rec import LCRecConfig, LCRecRecommender
from slate_basket.models.l5_llm.semantic_ids import encode_item_texts, strict_amazon_item_texts
from slate_basket.models.tokenizers.attr_sid import (
    AttributePrependedSIDTokenizer,
    attribute_variance_and_probe_diagnostics,
    matched_attribute_salience_doses,
    primary_attribute,
    project_train_attribute_vocabulary,
)
from slate_basket.models.tokenizers.rq_vae import RQVAEConfig


def synthetic_data(args):
    n = 60
    idx = list(range(n))
    titles = [f"{'body' if i % 2 == 0 else 'adapter'} {'USB-C' if i % 4 < 2 else 'Micro USB'} model {i}"
              for i in idx]
    items = pd.DataFrame({"item_idx": idx, "asin": [f"i{i}" for i in idx], "parent_asin": [f"p{i}" for i in idx],
                              "title": titles, "bullet_points": "", "description": [f"series {i % 9}" for i in idx],
                              "leaf_category": ["accessory" if i % 2 else "body" for i in idx],
                              "price": [None if i % 13 == 0 else float(i + 1) for i in idx]})
    mapping = {"body": ("accessory",), "accessory": ("body",)}
    train = {f"u{i}": tuple((i + j) % n for j in (-7, -6, -5, -4, -3, -2, -1)) for i in idx}
    compat, leaves = fit_train_compatibility(items, train, accessory_leaves_by_anchor_leaf=mapping)
    model = AmazonModelData(items, train, compat, leaves, "preregistered", 2, {})
    comp = frozenset((i, i + 1 if i % 2 == 0 else i - 1) for i in idx)
    sub = frozenset((i, (i + 4) % n) for i in idx)
    oracle_items = pd.DataFrame({"item_idx": idx, "mixed_parent": False, "oracle_parent_asin": items.parent_asin,
                                     "spec__connector": [["usb-c" if i % 4 < 2 else "micro-usb"] for i in idx]})
    oracle = CompatibilityOracle(oracle_items, sub, comp)
    events = tuple(NextItemEvent(f"u{i}", (*train[f"u{i}"], i),
                                (i + 4) % n if i % 3 == 0 else i + 1 if i % 2 == 0 else i - 1, "test")
                   for i in idx)
    return AmazonRelationalData(model, oracle, (), events, args.interaction_source, False, 0)


def _encoding(args, items, train_ids):
    baseline = strict_amazon_item_texts(items)
    if args.synthetic:
        encoder = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", dtype=np.float32)
        encoder.fit([baseline[i] for i in train_ids])
        return baseline, lambda texts: encoder.transform(texts).toarray()

    def encode(texts):
        return encode_item_texts(pd.DataFrame({"title": texts}), args.text_model, device=args.device,
                                 batch_size=args.batch_size, text_columns=("title",))
    return baseline, encode


def _t5_config(synthetic):
    if synthetic:
        return T5SIDConfig(d_model=16, d_ff=32, n_heads=2, d_kv=8, n_encoder_layers=1, n_decoder_layers=1,
                           dropout=0, user_buckets=8, max_history=6, score_batch_size=128)
    return T5SIDConfig(d_model=512, d_ff=2048, n_heads=8, d_kv=64, n_encoder_layers=6, n_decoder_layers=6)


def _ladder_train(data, items, canonical_parents, seed):
    classified = items.leaf_category.map(lambda value: isinstance(value, str) and bool(value.strip()))
    reference = split_reference_parents_70_10_20(items.loc[classified], canonical_parents=canonical_parents, seed=seed)
    train_items = set(reference.loc[reference.split.eq("train"), "item_idx"])
    sequences, group_sizes = {}, {}
    for user, history in data.model.train_sequences.items():
        ends = train_group_ends(history, (data.model.train_group_sizes or {}).get(user))
        ends = ends if ends is not None else tuple(range(1, len(history) + 1))
        # Keep contiguous train-only runs of whole timestamp groups; never turn
        # a gap or a tied target into an artificial new training transition.
        runs = [[]]
        for start, end in zip((0, *ends), ends):
            group = history[start:end]
            if all(i in train_items for i in group):
                runs[-1].append(group)
            elif runs[-1]:
                runs.append([])
        for j, groups in enumerate(runs):
            if len(groups) >= 2:
                key = user if j == 0 else f"{len(user)}:{user}:segment:{j}"
                if j and key in data.model.train_sequences:
                    raise ValueError("Training segment ID collides with a user ID")
                sequences[key] = tuple(i for g in groups for i in g)
                group_sizes[key] = tuple(map(len, groups))
    observed = {i for seq in sequences.values() for i in seq}
    if not observed:
        raise ValueError("Parent-disjoint training has no usable chronological transitions")
    mapping = data.model.complement_leaves_by_leaf if data.model.accessory_source == "preregistered" else None
    train_compat, accessory = fit_train_compatibility(
        items, sequences, train_group_sizes=group_sizes, accessory_leaves_by_anchor_leaf=mapping,
        min_train_cooc_count=data.model.min_train_cooc_count,
    )
    projected = project_train_attribute_vocabulary(items, train_compat.item_attributes)
    return reference, sorted(train_items), sequences, group_sizes, train_compat, projected, accessory


def _fit_towers(args, features, seqs, train_ids, seed):
    """One train-only next-item contrastive scoring head; no graph or oracle inputs."""
    torch.manual_seed(seed)
    e = torch.as_tensor(features, dtype=torch.float32, device=args.device)
    d = min(e.shape[1], 128)
    anchor, candidate = (nn.Linear(e.shape[1], d, bias=False).to(args.device) for _ in range(2))
    optimizer = torch.optim.AdamW([*anchor.parameters(), *candidate.parameters()], lr=.001)
    rng = np.random.default_rng(seed)
    for _ in range(args.epochs):
        for _, histories, targets in _next_item_batches(seqs, args.batch_size, 1, rng):
            left, pos = [h[-1] for h in histories], list(targets)
            neg = rng.choice(train_ids, size=len(pos)).tolist()
            a, b, c = anchor(e[left]), candidate(e[pos]), candidate(e[neg])
            usable = torch.as_tensor([p != n for p, n in zip(pos, neg)], device=args.device)
            if usable.any():
                loss = F.softplus(((a * c).sum(-1) - (a * b).sum(-1))[usable]).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
    if not all(torch.isfinite(p).all() for tower in (anchor, candidate) for p in tower.parameters()):
        raise FloatingPointError("Non-finite relation scorer")
    return e, FrozenDualTowerScorer(anchor, candidate)


def _quantizer(features, train_ids, codebook, seed, levels=3):
    return fit_stage_d_rq(features, levels, codebook, seed=seed, train_rows=train_ids)


def _fit_backbone(args, buckets, config, seqs, trial, sizes):
    torch.manual_seed(trial)
    model = T5SIDBackbone(buckets.representative_sids, config, level_sizes=sizes).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    rng = np.random.default_rng(trial)
    reps = buckets.item_to_representative
    for _ in range(args.epochs):
        model.train()
        for users, histories, targets in _next_item_batches(seqs, args.batch_size, config.max_history, rng):
            loss = model.training_loss(users, [[reps[i] for i in h] for h in histories], [reps[t] for t in targets])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite controlled T5 training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model.eval()


def _text_probe(items, reference, feature):
    true_labels = [primary_attribute(extract_text_interfaces(t)) for t in strict_amazon_item_texts(items)]
    result = {}
    for leaf, group in reference.groupby("leaf_category"):
        train = group.loc[group.split.eq("train"), "item_idx"].tolist()
        val = group.loc[group.val_role.eq("tuning"), "item_idx"].tolist()
        result[leaf] = attribute_variance_and_probe_diagnostics(feature, true_labels, train, val) if train and val else None
    train = reference.loc[reference.split.eq("train"), "item_idx"].tolist()
    val = reference.loc[reference.val_role.eq("tuning"), "item_idx"].tolist()
    return {"overall": attribute_variance_and_probe_diagnostics(feature, true_labels, train, val) if val else None,
            "by_leaf": result}


def _latency(device, predict, *args, **kwargs):
    if device == "cuda":
        torch.cuda.synchronize()
    t = perf_counter()
    ranked = predict(*args, **kwargs)
    if device == "cuda":
        torch.cuda.synchronize()
    return [i for i, _ in ranked], (perf_counter() - t) * 1000


def _rank_ladder_arm(model, request, buckets, arm, build_veto, k, beam_width):
    veto = build_veto() if arm in {"R5_5B", "R6a", "R6c"} else None
    blocked = veto if arm in {"R6a", "R6c"} else None
    limit = 5 * k if arm == "R5_5B" else k
    ranked = rank_candidate_buckets(model, request, buckets, k=limit, beam_width=beam_width, excluded_items=blocked)
    return [row for row in ranked if row[0] not in veto][:k] if arm == "R5_5B" else ranked


def _ladder(args, data, items, leaves, prices, qualified, stage, diagnostics, evaluation):
    oracle_ids = data.compatibility_oracle.metadata
    if "oracle_parent_asin" not in oracle_ids or not oracle_ids.item_idx.is_unique:
        raise ValueError("Prepared oracle requires unique canonical parent mappings")
    canonical = dict(zip(oracle_ids.item_idx, oracle_ids.oracle_parent_asin, strict=True))
    ref, ids, train, sizes, train_compat, projected, accessory = _ladder_train(data, items, canonical, args.seed)
    split_audit = ref[["item_idx", "parent_asin", "leaf_category", "split", "val_role"]]
    C._csv(stage / "parent_split.csv", split_audit.assign(oracle_parent_asin=ref.item_idx.map(canonical)).to_dict("records"))
    test_items = set(ref.loc[ref.split.eq("test"), "item_idx"])
    events = [e for e in data.test if e.history[-1] in test_items
              and (qualified is None or leaves[e.history[-1]] in qualified)]
    if not events:
        raise ValueError("No held-out reference-parent events after audit admission")
    baseline, encode = _encoding(args, items, ids)
    seqs = _prepare_sequences(train, set(leaves), sizes)
    pools = freeze_ladder_slot_pools(leaves, accessory)
    tiers = fit_price_tiers(ids, leaves, prices)
    evaluation.update(pools=pools, tiers=tiers, accessory=accessory, canonical_parents=canonical,
                      strictness_train_table=train_compat)
    native = freeze_stage_c_pools(leaves, {}, Counter(i for seq in train.values() for i in seq), args.pool_size).native
    C._json(stage / "slot_pools.json", {**pools.as_dict(), "native_next_item": native})
    contexts = list(diagnostic_slot_contexts(events, leaves, pools))
    if not contexts:
        raise ValueError("No nonempty catalog-defined diagnostic slots")
    evaluation["diagnostic_contexts"] = contexts
    slots = [slot for _, slot in contexts]
    # Keep the compatibility rule/leaf policy fixed after train fitting. The
    # attribute lookup is the same projection used by R4, R6b and R6c.
    compat = TrainCompatibilityTable(projected, train_compat.co_purchase_counts)
    key_size = args.codebook_size
    config = _t5_config(args.synthetic)
    diagnostics.update({"backbone": asdict(config), "comparison_b_pool": "complete_anchor_defined_slot_leaf",
                        "reference_cohort": {"n_items_excluded_without_leaf": len(items) - len(ref),
                                             "n_events_admitted": len(events), "n_events_total": len(data.test)},
                        "capacity_sweep": {},
                        "comparison_a": {}, "comparison_b": {}, "index": {},
                        "comparison_a_random_floor": "one uniform without-replacement slate per slot, shared by seed",
                        "salience": {},
                        "budget": {"epochs": args.epochs, "batch_size": args.batch_size, "beam": args.beam_width,
                                   "k": args.k, "pool": "separate_complete_leaf_slots", "K": key_size},
                        "gain_policy": "linear 0/1/2; same-leaf substitute graph or structured compatibility; "
                                       "extra gain for a match in train-fitted relative leaf price terciles"})
    metadata = {}

    def store_a(trial, variant, head, raw, quantized, refitted):
        write_diagnostic_rows(diagnostic_slate_path(stage, trial, variant), comparison_a_slates(
            head, raw, quantized, slots, refitted_scorer=refitted, k=args.k, seed=trial))

    def index_sources():
        e = encode(baseline)
        for trial in args.seeds:
            e_tensor, scorer = _fit_towers(args, e, seqs, ids, trial)
            diagnostics["capacity_sweep"][trial] = run_capacity_sweep(
                e, train_rows=ids, continuous_features=e_tensor, scorer=scorer, slots=slots,
                codebook_sizes=stage_d_capacity_sizes(args.synthetic), seed=trial, k=args.k, slate_directory=stage)
            book = _quantizer(e, ids, key_size, trial, levels=4)
            reconstructed, fit_head = _fit_towers(
                args, stage_d_rq_reconstruct(book, e, 3, device=args.device), seqs, ids, trial)
            store_a(trial, "identity", scorer, e_tensor, e_tensor, scorer)
            store_a(trial, "R0", scorer, e_tensor, reconstructed, fit_head)
            del reconstructed, fit_head
            with torch.inference_mode():
                # Train-only candidate tower provides the R3 task projection.
                task_feature = scorer.candidate_tower(e_tensor).cpu().numpy()
            del e_tensor, scorer
            raw = stage_d_rq_sids(book, e, 3)
            yield trial, "R0", expand_r0_collision_buckets(raw), [key_size] * 3
            attr = AttributePrependedSIDTokenizer().fit(train_compat.item_attributes)
            yield (trial, "R6b", expand_r0_collision_buckets(attr.transform(raw, projected), expected_length=4),
                   [1 + len(attr.attribute_codes_), *([key_size] * 3)])
            del raw
            yield trial, "R1_L4", expand_r0_collision_buckets(stage_d_rq_sids(book, e, 4), expected_length=4), [key_size] * 4
            wide = _quantizer(e, ids, 4 * key_size, trial)
            yield trial, "R1_K4", expand_r0_collision_buckets(stage_d_rq_sids(wide, e, 3)), [4 * key_size] * 3
            task_book = _quantizer(task_feature, ids, key_size, trial)
            yield trial, "R3", expand_r0_collision_buckets(stage_d_rq_sids(task_book, task_feature, 3)), [key_size] * 3
            del task_feature
        del e
        # A single structured encoding, delayed until all baseline fits are done.
        structured = [("Interface: " + "; ".join(f"{key} = {v}" for key, vs in sorted(projected[i].items())
                                                  for v in sorted(vs)) + ". Product: " + text)
                      if projected[i] else text for i, text in enumerate(baseline)]
        e_struct = encode(structured)
        del structured
        for trial in args.seeds:
            book = _quantizer(e_struct, ids, key_size, trial)
            yield trial, "R4", expand_r0_collision_buckets(stage_d_rq_sids(book, e_struct, 3)), [key_size] * 3

    for trial, source, buckets, level_sizes in index_sources():
        model = _fit_backbone(args, buckets, config, seqs, trial, level_sizes)
        checkpoint = f"seed{trial}/{source}"
        if source == "R0":
            requests = (make_prediction_request(event.user_id, event.history, slot["candidates"],
                                                request_id=event.user_id, pool_id=slot["pool_id"])
                        for event, slot in contexts)
            write_diagnostic_rows(diagnostic_slate_path(stage, trial), comparison_b_slates(
                model, requests, buckets, beam_width=args.beam_width, k=args.k, slots=slots))
        diagnostics["index"].setdefault(trial, {})[source] = {
            "n_paths": len(buckets.buckets), "sid_tokens": len(level_sizes), "item_count": len(items),
            "collision_rate": buckets.collision_rate, "mean_bucket_size": buckets.mean_bucket_size,
            "model_parameters": sum(p.numel() for p in model.parameters())}
        arms = (("R0", "R2", "R2_5B", "R5", "R5_5B", "R6a") if source == "R0" else
                ("R6b", "R6c") if source == "R6b" else (source,))
        for arm in arms:
            width = args.beam_width * (5 if arm in {"R2", "R2_5B", "R5_5B"} else 1)
            metadata[trial, arm] = {"checkpoint_id": checkpoint, "beam_width": width,
                                    "sid_length": len(level_sizes), "budget": diagnostics["budget"]}
        for event in events:
            a = event.history[-1]
            jobs = itertools.chain(pools.for_anchor(a, leaves[a]), (("native_next_item", None, native),))
            for relation, leaf, pool in jobs:
                request = make_prediction_request(event.user_id, event.history, pool, request_id=event.user_id,
                                                  pool_id=f"deployment:{relation}:{leaf}")
                def build_veto():
                    return r6a_excluded_items(a, pool, leaves, accessory, compat)

                base = {}
                for arm in arms:
                    width = metadata[trial, arm]["beam_width"]
                    if arm == "R2_5B":
                        slate, latency = base["R2"]
                    elif arm == "R5":
                        t = perf_counter()
                        veto = build_veto()
                        slate = [i for i in base["R0"][0] if i not in veto]
                        latency = base["R0"][1] + (perf_counter() - t) * 1000
                    else:
                        slate, latency = _latency(args.device, _rank_ladder_arm, model, request, buckets,
                                                  arm, build_veto, args.k, width)
                    base[arm] = (slate, latency)
                    yield {"seed": trial, "event_id": event.user_id, "anchor": a, "arm": arm, "slate": slate,
                           "section": "native_next_item" if leaf is None else "slot",
                           "relation": relation, "slot_leaf": leaf, "latency_ms": latency, "model": "t5_small"}
        del model, buckets
    # Load only one dose matrix at a time; reuse it across seeds before releasing it.
    for r, texts in matched_attribute_salience_doses(
            items, projected, model_path=None if args.synthetic else args.text_model).items():
        feature = encode(texts)
        diagnostics["salience"][r] = _text_probe(items, ref, feature)
        for trial in args.seeds:
            raw, head = _fit_towers(args, feature, seqs, ids, trial)
            small = _quantizer(feature, ids, key_size, trial)
            q, refitted = _fit_towers(args, stage_d_rq_reconstruct(small, feature, 3, device=args.device), seqs, ids, trial)
            store_a(trial, f"R4_r{r}", head, raw, q, refitted)
            del raw, head, q, refitted, small
        del feature
    shares = [value["overall"] for value in diagnostics["salience"].values()]
    shares = [x["between_group_variance_share"] if x is not None else None for x in shares]
    diagnostics["salience_increasing"] = (all(b >= a for a, b in itertools.pairwise(shares)) and shares[-1] > shares[0]
                                         if all(x is not None for x in shares) else None)
    diagnostics["arm_metadata"] = [{"seed": s, "arm": a, **m} for (s, a), m in metadata.items()]


def _cross_model(args, data, items, leaves, qualified, diagnostics):
    train, groups = data.model.train_sequences, data.model.train_group_sizes
    popularity = Counter(i for seq in train.values() for i in seq)
    pools = freeze_stage_c_pools(leaves, data.model.complement_leaves_by_leaf, popularity, args.pool_size)
    events = [e for e in data.test if qualified is None or leaves[e.history[-1]] in qualified]
    if not events or not pools.native:
        raise ValueError("Cross-model needs admitted next-item test events and a frozen native pool")
    texts, encode = _encoding(args, items, sorted(popularity))
    features = encode(texts)
    budget = NextItemFitConfig(args.epochs, args.batch_size)
    # Use the frozen Batch 1 model-specific contracts; the controlled architecture is for ladder only.
    config = _t5_config(True) if args.synthetic else None
    rq = RQVAEConfig(input_dim=features.shape[1], n_levels=3, codebook_size=args.codebook_size,
                     latent_dim=8 if args.synthetic else 128, hidden_dims=() if args.synthetic else (256,))
    lc_rq = RQVAEConfig(input_dim=rq.input_dim, n_levels=4, codebook_size=rq.codebook_size,
                        latent_dim=rq.latent_dim, hidden_dims=rq.hidden_dims)
    lc_budget = lc_rec_training_budget(args)
    atomic = HSTUConfig(d_model=16 if args.synthetic else 128, n_heads=2 if args.synthetic else 4,
                        n_layers=1 if args.synthetic else 2, epochs=args.epochs, batch_size=args.batch_size,
                        use_full_softmax=args.synthetic)
    diagnostics["cross_model"] = {}
    for trial in args.seeds:
        torch.manual_seed(trial)
        builders = [
            lambda: HSTUNextItemRecommender(len(items), atomic, device=args.device),
            lambda: ETEGRecRecommender(tokenizer_config=rq, backbone_config=config, fit_config=budget,
                                      tokenizer_fit=budget, device=args.device),
            lambda: DIGERRecommender(tokenizer_config=rq, backbone_config=config, fit_config=budget,
                                    tokenizer_fit=budget, device=args.device)]
        if lc_budget:
            builders.append(lambda: LCRecRecommender(model_path=args.lc_rec_weights, device=args.device,
                                                     config=LCRecConfig(**lc_budget)))
        for build in builders:
            model = build()
            fit = {"seed": trial, "train_group_sizes": groups}
            if isinstance(model, HSTUNextItemRecommender):
                losses = model.fit_next_item_sequences(train, **fit)
            elif isinstance(model, LCRecRecommender):
                losses = model.fit_next_item_sequences(train, features, items_df=items, rqvae_config=lc_rq,
                                                       tokenizer_fit=budget, **fit)
            else:
                losses = model.fit_next_item_sequences(train, features, **fit)
            diagnostics["cross_model"][f"{trial}/{model.model_id}"] = {
                "train_losses": losses, "implementation": "in_repo_reimplementation", "reproduction_verified": False}
            if isinstance(model, LCRecRecommender):
                diagnostics["cross_model"][f"{trial}/{model.model_id}"].update(training=lc_budget, rqvae=asdict(lc_rq))
            for event in events:
                a = event.history[-1]
                req = make_prediction_request(event.user_id, event.history, pools.native, request_id=event.user_id,
                                              pool_id="native_next_item")
                decode = {} if isinstance(model, HSTUNextItemRecommender) else {"beam_width": args.beam_width}

                def predict(arm):
                    veto = r6a_excluded_items(a, req.candidate_pool, leaves, data.model.complement_leaves_by_leaf,
                                              data.model.train_compat_table) if arm == "R6a" else None
                    return model.recommend_next_item(req, args.k, excluded_items=veto, **decode)

                for arm in ("base", "R6a"):
                    slate, latency = _latency(args.device, predict, arm)
                    yield {"seed": trial, "event_id": event.user_id, "anchor": a, "arm": arm,
                           "slate": slate, "latency_ms": latency, "model": model.model_id}
            del model


def _score_and_report(args, data, stage, diagnostics, leaves, prices, parents, evaluation):
    accessory = evaluation.pop("accessory", data.model.complement_leaves_by_leaf)
    train_table = evaluation.pop("strictness_train_table", data.model.train_compat_table)
    strictness = fit_leaf_strictness_threshold(train_table, leaves, accessory)
    diagnostics.update(compat_rule_source=train_table.source, relation_definition=RELATION_DEFINITION, leaf_strictness={
        "fit_cohort": "parent_disjoint_train_text" if args.mode == "ladder" else "train_text",
        "definition": "incompatible_fraction_of_known_train_pairs_by_target_leaf",
        "median_threshold": strictness.threshold, "comparison": ">=",
        "by_leaf": dict(strictness.strictness_by_leaf), "known_pairs_by_leaf": dict(strictness.known_pairs_by_leaf),
    })
    metrics, exposure = score_stage_d_slates(
        C._jsonl_read(stage / "slates.jsonl"), data.test, data.compatibility_oracle, leaves, prices, parents,
        accessory, data.model.accessory_source, k=args.k, leaf_strictness=strictness, **evaluation,
    )
    if not metrics:
        raise ValueError("No stored test slates to evaluate")
    C._csv(stage / "metrics.csv", metrics)
    summary = summarize_stage_d_metrics(metrics)
    for section, name in (("slot", "summary"), ("native_next_item", "native_next_item_summary")):
        if selected := [row for row in summary if row["section"] == section]:
            C._csv(stage / f"{name}.csv", selected)
    pie_pairs = ((*DEPLOYMENT_PAIRS, ("R1_L4", "R0"), ("R1_K4", "R0")) if args.mode == "ladder"
                 else (("R6a", "base"),))
    C._csv(stage / "pie_contrasts.csv", paired_pie_contrasts(metrics, pie_pairs))
    if args.mode == "ladder":
        arm_metadata = {(r["seed"], r["arm"]): r for r in diagnostics["arm_metadata"]}
        contrasts = evaluate_ladder_deployment_contrasts(
            (row for row in metrics if row["section"] == "slot"), arm_metadata, seed=args.seed)
        C._csv(stage / "deployment_contrasts.csv", contrasts)
        diagnostics["comparison_c"] = contrasts
        diagnostics["return_proxy"] = (
            {"status": "descriptive_proxy", "exposure": "R0 known-spec leaf incompatibility share",
             **compute_return_proxy_correlation(exposure, C._strict_object(args.reviews_by_leaf), seed=args.seed)}
            if args.reviews_by_leaf else {"status": "not_estimable", "reason": "no_review_groups_supplied"})
    return len(metrics)


def _run(args, stage, preflight):
    _, qualified, manifest = preflight
    data = C._load_prepared(args) if args.prepared else synthetic_data(args)
    if manifest is not None and C._prepared_manifest(args.prepared) != manifest:
        raise ValueError("Prepared cohort payloads changed during loading")
    if not args.synthetic and args.device != "cuda":
        raise ValueError("Only synthetic training may run on CPU")
    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    items = data.model.items_model
    leaves = dict(zip(items.item_idx, items.leaf_category, strict=True))
    prices = dict(zip(items.item_idx, items.price, strict=True))
    parents = dict(zip(items.item_idx, items.parent_asin, strict=True))
    diagnostics, evaluation = {}, {}
    predictions = (_ladder(args, data, items, leaves, prices, qualified, stage, diagnostics, evaluation)
                   if args.mode == "ladder" else _cross_model(args, data, items, leaves, qualified, diagnostics))
    C._jsonl_write(stage / "slates.jsonl", predictions)
    if args.mode == "ladder":
        finish_ladder_diagnostics(args, stage, diagnostics, evaluation.pop("diagnostic_contexts"),
                                  data.compatibility_oracle, evaluation["tiers"], leaves, evaluation["accessory"])
    count = _score_and_report(args, data, stage, diagnostics, leaves, prices, parents, evaluation)
    C._json(stage / "diagnostics.json", diagnostics)
    return count


def _run_config(args, preflight):
    """Bind normalized flags, actual budgets, and local input identity without reading weight contents."""
    def identity(path):
        st = path.stat()
        return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]

    config = normalized_stage_d_arguments(args)
    inputs = {}
    for key in ("text_model", "lc_rec_weights", "reviews_by_leaf", "audit_receipt"):
        value = config[key] or (preflight[0].get(key) if key == "audit_receipt" else None)
        if value is not None:
            path = Path(value)
            inputs[key] = {"path": value, "stat": identity(path),
                           "files": {p.relative_to(path).as_posix(): identity(p) for p in sorted(path.rglob("*"))
                                     if p.is_file()} if path.is_dir() else None}
    return {"arguments": config, "training": asdict(NextItemFitConfig(args.epochs, args.batch_size)),
            "lc_rec_training": lc_rec_training_budget(args),
            "decoding": {"beam_width": args.beam_width, "k": args.k, "pool_size": args.pool_size,
                         "length_penalty": 0.0, "repetition_penalty": 1.0},
            "ladder_backbone": asdict(_t5_config(args.synthetic)) if args.mode == "ladder" else None,
            "local_inputs": inputs, "prepared_manifest": preflight[2]}


def _publish(args, preflight):
    admission = preflight[0]
    output = args.output_dir.absolute()
    if output.is_symlink():
        raise ValueError("Refusing a symlink output directory")
    resolved = output.resolve()
    if any(resolved == ROOT / name or (ROOT / name) in resolved.parents for name in ("data", "manuscript")):
        raise ValueError("Refusing to publish into a protected input or manuscript directory")
    if args.prepared:
        input_dir = args.prepared.resolve().parent
        if resolved == input_dir or input_dir in resolved.parents:
            raise ValueError("Refusing to publish into the prepared audit cohort")
    output.mkdir(parents=True, exist_ok=True)
    fd = os.open(output, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        locked = Path(f"/proc/self/fd/{fd}")

        def check_inode():
            here, opened = output.lstat(), os.fstat(fd)
            if (here.st_dev, here.st_ino) != (opened.st_dev, opened.st_ino):
                raise ValueError("Output directory inode changed during publication")

        check_inode()
        run_config = _run_config(args, preflight)
        owner = {"dataset": C.DATASET, "protocol": PROTOCOL, "mode": args.mode, "seed": args.seed,
                     "seeds": args.seeds, "synthetic": args.synthetic, "interaction_source": args.interaction_source,
                     "compat_rule_source": TRAIN_COMPAT_RULE_SOURCE,
                     "allow_cross_period_text": args.allow_cross_period_text,
                     "prepared": str(args.prepared.resolve()) if args.prepared else None, "run_config": run_config}
        if any(locked.iterdir()):
            if not args.overwrite:
                raise FileExistsError("Output directory is occupied; an owned run requires --overwrite")
            try:
                old = C._strict_object(locked / "receipt.json")
            except (ValueError, OSError) as exc:
                raise ValueError("Refusing overwrite of a foreign directory without an owned Stage D receipt") from exc
            if old.get("status") != "ok" or any(old.get(k) != v for k, v in owner.items()) or any(
                    p.name != "receipt.json" and (not re.fullmatch(r"run_[a-z0-9_]+", p.name)
                                                  or not stat.S_ISDIR(p.lstat().st_mode))
                    for p in locked.iterdir()):
                raise ValueError("Different or foreign Stage D run configuration; use a new output directory")
        with TemporaryDirectory(prefix=".stage_d_", dir=locked) as tmp:
            temp = Path(tmp)
            stage = temp / "artifacts"
            stage.mkdir()
            count = _run(args, stage, preflight)
            artifact_counts = inspect_stage_d_artifacts(stage, args, count)
            if run_config != _run_config(args, preflight):
                raise ValueError("Stage D input configuration changed during the run")
            generation = "run_" + temp.name.removeprefix(".stage_d_")
            reasons = [message for enabled, message in (
                (args.synthetic, "synthetic_run"), (not admission["scientific_gate_verified"], "audit_not_verified"),
                (args.allow_cross_period_text, "cross_period_text"),
                (args.mode == "cross_model", "cross_model_reproduction_not_verified"),
                (args.mode == "ladder" and len(args.seeds) != 3, "not_three_seeds"),
            ) if enabled]
            receipt = {**owner, **admission, "status": "ok", "generation": generation, "n_slates": count,
                       "artifact_record_counts": artifact_counts,
                       "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "stage_d_gate_verified": False,
                       "exploratory_only": True, "exploratory_reasons": [*reasons, "stage_d_gate_not_assessed"],
                       "scientific_acceptance": {"passed": None, "status": "not_assessed"},
                       "artifacts": {path.stem: f"{generation}/{path.name}" for path in sorted(stage.iterdir())}}
            C._json(temp / "receipt.json", receipt)
            check_inode()
            os.replace(stage, locked / generation)
            os.replace(temp / "receipt.json", locked / "receipt.json")
    finally:
        os.close(fd)
    print(f"STAGE_D_{args.mode.upper()}_OK {output / 'receipt.json'}")


def main(argv=None):
    if argv is not None and argv[:1] == ["--verify-receipt"]:
        return _verify_receipt_cli(argv[1:])
    parser, args = parse_stage_d_args(argv, __doc__)
    try:
        if args.prepared and args.allow_synthetic_unverified and not (args.prepared.parent / "receipt.json").is_file():
            raise ValueError("Synthetic prepared fixtures need a regular receipt identifying them as synthetic")
        preflight = C._verify_audit(args)
        if args.prepared and preflight[2] is None:
            preflight = (*preflight[:2], C._prepared_manifest(args.prepared))
        if not args.synthetic and not (args.text_model and args.text_model.is_dir()):
            raise ValueError("Audited training requires a local --text-model directory")
        _publish(args, preflight)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
