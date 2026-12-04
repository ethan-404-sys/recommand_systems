#!/usr/bin/env python3
"""Stage C audit / next-item bridge. No implicit data paths, downloads, or submission."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import re
import stat
import sys
import tempfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DATASET = "amazon_relational"
PROTOCOL_PREFIX = "stage_c_amazon_relational/"
PROTOCOL = PROTOCOL_PREFIX + "v5"
PREPARED_FILES = frozenset({"items_model.jsonl", "oracle_items.jsonl", "train.jsonl", "val.jsonl", "test.jsonl",
                            "substitute.jsonl", "complement.jsonl", "cohort.json"})


def _strict_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _finite_number(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON numbers are forbidden")
    return number


def _strict_object(path):
    """Never follow receipt symlinks, open devices, or accept permissive JSON."""
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"Expected a regular non-symlink JSON object: {path}")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, encoding="utf-8") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f"Expected a regular receipt: {path}")
        obj = json.load(stream, object_pairs_hook=_strict_pairs, parse_constant=_finite_number,
                        parse_float=_finite_number)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return obj


def _prepared_manifest(path):
    if not stat.S_ISDIR(path.lstat().st_mode) or {p.name for p in path.iterdir()} != PREPARED_FILES:
        raise ValueError("Invalid prepared cohort directory or payload names")
    manifest = {}
    for filename in sorted(PREPARED_FILES):
        st = (path / filename).lstat()
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Prepared payload must be a regular non-symlink file: {filename}")
        manifest[filename] = [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]
    return manifest


def _verify_audit(args):
    department = getattr(args, "department", None)
    if args.allow_synthetic_unverified:
        if args.prepared:
            provenance = args.prepared.parent / "receipt.json"
            if os.path.lexists(provenance):
                source = _strict_object(provenance)
                if source.get("synthetic") is not True or source.get("interaction_source") != args.interaction_source:
                    raise ValueError("Synthetic bypass cannot load a real or different-source prepared cohort")
        return {"scientific_gate_verified": False}, None, None
    if args.prepared is None:
        raise ValueError("eval_bridge requires audited --prepared or an explicit synthetic CPU bypass")
    path = args.prepared.absolute()
    receipt_path = (args.audit_receipt or (path.parent / "receipt.json")).absolute()
    receipt_path = receipt_path.parent.resolve() / receipt_path.name
    try:
        receipt = _strict_object(receipt_path)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Missing or invalid audit_join receipt: {receipt_path}: {exc}") from exc
    if (receipt.get("dataset"), receipt.get("protocol"), receipt.get("mode"), receipt.get("status")) != (
            DATASET, PROTOCOL, "audit_join", "ok"):
        raise ValueError("Expected a matching Stage C audit_join receipt")
    if receipt.get("scientific_gate_passed") is not True:
        raise ValueError("audit_join receipt did not pass the scientific gate")
    cohort, artifacts = receipt.get("cohort"), receipt.get("artifacts")
    root = path.parent.parent.resolve()
    if (not isinstance(cohort, str) or not re.fullmatch(r"run_[a-z0-9_]+", cohort)
            or not isinstance(artifacts, dict) or artifacts.get("prepared") != f"{cohort}/prepared"
            or path.parent.is_symlink() or path.resolve() != root / cohort / "prepared"
            or receipt_path not in {root / "receipt.json", root / cohort / "receipt.json"}
            or receipt.get("seed") != args.seed or receipt.get("interaction_source") != args.interaction_source
            or receipt.get("allow_cross_period_text") is not args.allow_cross_period_text
            or receipt.get("synthetic") is not args.synthetic):
        raise ValueError("audit_join receipt does not match the prepared cohort, department, source, text policy, seed or mode")
    manifest = _prepared_manifest(path)
    if manifest != receipt.get("prepared_manifest"):
        raise ValueError("Prepared cohort payloads changed since the audit")
    prepared_policy = _strict_object(path / "cohort.json")
    prepared_department = prepared_policy.get("department")
    if ("department" not in receipt or "department" not in prepared_policy
            or (prepared_department is not None and (not isinstance(prepared_department, str) or not prepared_department.strip()))
            or receipt["department"] != prepared_department
            or (department is not None and department != prepared_department)):
        raise ValueError("Audit receipt department does not match the prepared cohort or requested department")
    leaves = receipt.get("qualified_anchor_leaves")
    if not isinstance(leaves, list) or not leaves or any(not isinstance(leaf, str) or not leaf for leaf in leaves):
        raise ValueError("Passed audit_join receipt has no qualified anchor leaves")
    return {"scientific_gate_verified": True, "audit_cohort": cohort, "audit_receipt": str(receipt_path),
            "department": prepared_department}, set(leaves), manifest


def _json(path, data):
    with path.open("w", encoding="utf-8") as dst:
        json.dump(data, dst, allow_nan=False, indent=2, default=_json_value)
        dst.write("\n")


def _json_value(value):
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    raise TypeError(f"Unexpected JSON value: {type(value).__name__}")


def _jsonl_write(path, rows):
    with path.open("w", encoding="utf-8") as dst:
        for row in rows:
            dst.write(json.dumps(row, allow_nan=False, default=_json_value) + "\n")


def _jsonl_read(path):
    with path.open(encoding="utf-8") as src:
        for line in src:
            yield json.loads(line)


def _csv(path, rows, columns=None):
    if columns is None:
        columns = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as dst:
        writer = csv.DictWriter(dst, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _export_prepared(stage, data, policy):
    # Separate on disk as well: the model catalog and train interactions can
    # be read without opening the specifications, graph or held-out labels.
    path = stage / "prepared"
    path.mkdir()
    _json(path / "cohort.json", {**policy, "interaction_source": data.interaction_source,
                                "allow_cross_period_text": data.allow_cross_period_text,
                                "department": data.department,
                                "n_users_excluded_timestamp_tie": data.n_users_excluded_timestamp_tie})
    items = data.items_model.astype(object).where(data.items_model.notna(), None)
    _jsonl_write(path / "items_model.jsonl", (dict(zip(items.columns, row, strict=True))
                                            for row in items.itertuples(index=False, name=None)))
    _jsonl_write(path / "oracle_items.jsonl", data.compatibility_oracle.item_records())
    group_sizes = data.model.train_group_sizes or {}
    _jsonl_write(path / "train.jsonl", ({"user_id": u, "history": h, "group_sizes": group_sizes.get(u)}
                                       for u, h in data.model.train_sequences.items()))
    for filename, edges in (("substitute.jsonl", data.compatibility_oracle.substitute_edges),
                            ("complement.jsonl", data.compatibility_oracle.complement_edges)):
        _jsonl_write(path / filename, sorted(edges))
    for split, events in (("val", data.validation), ("test", data.test)):
        _jsonl_write(path / f"{split}.jsonl", (asdict(e) for e in events))


def _load_prepared(args):
    import pandas as pd

    from slate_basket.data.amazon_relational import (
        MODEL_COLUMNS,
        AmazonModelData,
        AmazonRelationalData,
        CompatibilityOracle,
        NextItemEvent,
        fit_train_compatibility,
        normalize_department,
        validate_accessory_leaves,
    )
    from slate_basket.models.l5_llm.semantic_ids import strict_amazon_item_texts

    path = args.prepared
    cohort = _strict_object(path / "cohort.json")
    tie_count = cohort.get("n_users_excluded_timestamp_tie")
    minimum = cohort.get("min_train_cooc_count")
    department = normalize_department(cohort.get("department"))
    requested = getattr(args, "department", None)
    accessory_map = validate_accessory_leaves(cohort.get("accessory_leaves_by_anchor_leaf"))
    if (cohort.get("interaction_source") != args.interaction_source
            or cohort.get("allow_cross_period_text") is not args.allow_cross_period_text
            or (requested is not None and requested != department)
            or type(tie_count) is not int or tie_count < 0
            or (args.accessory_leaves is not None and args.accessory_leaves != accessory_map)
            or (args.min_train_cooc_count is not None and args.min_train_cooc_count != minimum)):
        raise ValueError("Prepared cohort does not match the requested department, period, text or frozen accessory policy")
    items = pd.DataFrame.from_records(_jsonl_read(path / "items_model.jsonl"))
    if set(items.columns) != set(MODEL_COLUMNS) or items.empty:
        raise ValueError("Prepared items_model violates the physical Stage C catalog allowlist")
    items = items.loc[:, list(MODEL_COLUMNS)].sort_values("item_idx", ignore_index=True)
    strict_amazon_item_texts(items)
    if items.item_idx.tolist() != list(range(len(items))):
        raise ValueError("Expected contiguous unique prepared item IDs")
    train_rows = list(_jsonl_read(path / "train.jsonl"))
    train = {row["user_id"]: tuple(row["history"]) for row in train_rows}
    if len(train_rows) != len(train):
        raise ValueError("Duplicate prepared training users")
    if any("group_sizes" not in row for row in train_rows):
        raise ValueError("Prepared training rows must preserve timestamp group sizes")
    group_sizes = {row["user_id"]: tuple(row["group_sizes"]) for row in train_rows if row["group_sizes"] is not None}
    compat, leaves = fit_train_compatibility(items, train, accessory_leaves_by_anchor_leaf=accessory_map,
                                            train_group_sizes=group_sizes,
                                            min_train_cooc_count=minimum)
    policy = _accessory_policy(accessory_map, minimum)
    model = AmazonModelData(items, train, compat, leaves, policy["accessory_leaf_source"], minimum, group_sizes)
    oracle = CompatibilityOracle.from_item_records(_jsonl_read(path / "oracle_items.jsonl"),
                                                   frozenset(map(tuple, _jsonl_read(path / "substitute.jsonl"))),
                                                   frozenset(map(tuple, _jsonl_read(path / "complement.jsonl"))))

    def events(split):
        rows = list(_jsonl_read(path / f"{split}.jsonl"))
        result = [NextItemEvent(str(r["user_id"]), tuple(r["history"]), r["target_item"], r["split"], r["val_role"])
                  for r in rows]
        if len({e.user_id for e in result}) != len(result):
            raise ValueError(f"Expected at most one prepared {split} event per user")
        for e in result:
            prefix = train.get(e.user_id)
            if (prefix is None or not e.history or e.split != split
                    or any(not 0 <= i < len(items) for i in e.history) or not -1 <= e.target_item < len(items)
                    or (split == "test" and (e.val_role is not None or e.history[:-1] != prefix))
                    or (split == "val" and (e.val_role not in {"tuning", "calibration", "selection"}
                                            or e.history != prefix
                                            or group_sizes.get(e.user_id, (1,))[-1] != 1))):
                raise ValueError(f"Invalid prepared {split} event or nonchronological train/holdout boundary")
        return tuple(result)

    val, test = events("val"), events("test")
    val_by_user = {e.user_id: e for e in val}
    if any(e.user_id in val_by_user and e.history[-1] != val_by_user[e.user_id].target_item for e in test):
        raise ValueError("Prepared test history does not end at the earlier validation item")
    return AmazonRelationalData(model, oracle, val, test, args.interaction_source, args.allow_cross_period_text,
                                tie_count, department)


def _accessory_policy(mapping, minimum):
    source = "preregistered" if mapping is not None else "train_cross_leaf_cooc"
    metric = "recommended_accessory_leaf_coverage_at_k" if mapping is not None else "cross_leaf_cooc_coverage_proxy"
    return {"accessory_leaf_source": source, "coverage_metric": metric, "min_train_cooc_count": minimum,
            "accessory_leaves_by_anchor_leaf": mapping}


def _run_audit(args, stage):
    from slate_basket.data.amazon_relational import (
        TRAIN_COMPAT_RULE_SOURCE,
        audit_amazon_cross_version_files,
        audit_amazon_cross_version_join,
    )

    policy = _accessory_policy(args.accessory_leaves, args.min_train_cooc_count or 2)
    policy["compat_rule_source"] = TRAIN_COMPAT_RULE_SOURCE
    if args.export_prepared:
        data = _raw_inputs(args)
        audit = audit_amazon_cross_version_join(data)
    else:
        audit = audit_amazon_cross_version_files(
            args.meta_2018, args.reviews_2018, args.meta_2023, args.ratings_2023, scratch_dir=args.scratch_dir,
            interaction_source=args.interaction_source, allow_cross_period_text=args.allow_cross_period_text,
            accessory_leaves_by_anchor_leaf=args.accessory_leaves, min_train_cooc_count=args.min_train_cooc_count or 2,
            department=args.department)
    _json(stage / "audit.json", {**audit, **policy})
    _csv(stage / "audit.csv", audit["leaves"], list(audit["leaves"][0]) if audit["leaves"] else ["leaf_category"])
    files = {"audit": "audit.json", "leaf_audit": "audit.csv"}
    counts = {**policy, **{key: audit[key] for key in ("n_test_events", "n_complement_test_events",
                                                     "scientific_gate_passed", "n_users_excluded_timestamp_tie",
                                                     "department", "relation_definition")}}
    counts["qualified_anchor_leaves"] = [r["leaf_category"] for r in audit["leaves"]
                                         if r["spec_gate_passed"] is True and r["mixed_parent_gate_passed"] is True]
    if args.export_prepared:
        _export_prepared(stage, data, policy)
        files["prepared"] = "prepared"
        counts["prepared_manifest"] = _prepared_manifest(stage / "prepared")
    return files, counts


def _model_setup(args, model_data, native_pool, tuning_events):
    import torch
    from sklearn.feature_extraction.text import HashingVectorizer

    from slate_basket.data.amazon_relational import make_prediction_request
    from slate_basket.models.l1_independent.sasrec import SASRecConfig
    from slate_basket.evaluation.metrics import ndcg_at_k
    from slate_basket.models.l4_generative.letter import LETTERTIGERRecommender, select_letter_regularization
    from slate_basket.models.l4_generative.t5_sid_backbone import T5SIDConfig
    from slate_basket.models.l4_generative.tiger import NextItemFitConfig, OriginalTIGERRecommender, SASRecNextItemAdapter
    from slate_basket.models.l5_llm.semantic_ids import (
        AMAZON_ALLOWED_TEXT_COLS,
        encode_item_texts,
        strict_amazon_item_texts,
    )
    from slate_basket.models.tokenizers import LETTERConfig, RQVAEConfig

    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; no automatic CPU fallback")
    items = model_data.items_model
    train = model_data.train_sequences
    group_sizes = model_data.train_group_sizes
    texts = strict_amazon_item_texts(items)
    epochs = args.epochs or (1 if args.synthetic else 20)
    book = args.codebook_size or (4 if args.synthetic else 256)
    fit = NextItemFitConfig(epochs=epochs, batch_size=args.batch_size)
    teacher_dim = 8 if args.synthetic else 32
    if args.synthetic:
        features = HashingVectorizer(n_features=32, alternate_sign=False).transform(texts).toarray()
        feature_source = "synthetic_only_text_projection"
        tc = T5SIDConfig(d_model=16, d_ff=24, n_heads=2, d_kv=8, n_encoder_layers=1,
                         n_decoder_layers=1, dropout=0, user_buckets=8, max_history=8)
    else:
        # Use local content weights, never a pretrained generative T5 or
        # an externally precomputed array of unknown field provenance.
        features = encode_item_texts(items, args.text_model, device=args.device, text_columns=AMAZON_ALLOWED_TEXT_COLS)
        feature_source = "local_encoder_allowlisted_text"
        tc = T5SIDConfig()
    del texts
    sas = SASRecNextItemAdapter(len(items), SASRecConfig(
        d_model=teacher_dim, n_heads=2 if args.synthetic else 4, n_layers=1 if args.synthetic else 2,
        max_len=tc.max_history, epochs=epochs, batch_size=args.batch_size,
    ), device=args.device)
    sas_losses = sas.fit_next_item_sequences(train, seed=args.seed, train_group_sizes=group_sizes)
    teacher = sas.frozen_item_embeddings()
    quant = dict(input_dim=features.shape[1], codebook_size=book, latent_dim=teacher_dim,
                 hidden_dims=(16,) if args.synthetic else (256, 128))
    t5 = dict(device=args.device, backbone_config=tc, fit_config=fit, tokenizer_fit=fit)
    tiger = OriginalTIGERRecommender(tokenizer_type=args.tiger_tokenizer, tokenizer_config=RQVAEConfig(**quant), **t5)
    tiger.fit_next_item_sequences(train, features, seed=args.seed, train_group_sizes=group_sizes)

    def fit_letter(cf, div):
        model = LETTERTIGERRecommender(tokenizer_config=LETTERConfig(
            **quant, teacher_dim=teacher_dim, n_clusters=min(10, book // 2), cf_weight=cf, div_weight=div), **t5)
        model.fit_next_item_sequences(train, features, seed=args.seed, teacher_embeddings=teacher,
                                      train_group_sizes=group_sizes)
        return model

    def measure_letter(model, events):
        score = 0.0
        for event in events:
            raw = model.score_next_item_request(make_prediction_request(event.user_id, event.history, native_pool))
            slate = sorted(native_pool, key=lambda i: -raw[i])[:args.k]
            score += ndcg_at_k(slate, {event.target_item}, args.k)
        return score / len(events)

    if args.letter_weight_grid:
        letter, tuning = select_letter_regularization(tuning_events, args.letter_weight_grid, fit_letter, measure_letter)
    else:
        letter, tuning = fit_letter(1.0, 1.0), []
    report = {"feature_source": feature_source, "tiger_tokenizer": args.tiger_tokenizer,
              "epochs": epochs, "batch_size": args.batch_size, "codebook_size": book,
              "losses": {sas.model_id: sas_losses, tiger.model_id: tiger.train_losses, letter.model_id: letter.train_losses},
              "tokenizer_history": {m.model_id: m.tokenizer_history for m in (tiger, letter)},
              "train_code_usage": {m.model_id: m.train_code_usage for m in (tiger, letter)}}
    report["letter_regularization"] = {"cf_weight": letter.tokenizer_config.cf_weight,
                                        "div_weight": letter.tokenizer_config.div_weight,
                                        "selection_role": "tuning" if tuning else None, "trials": tuning}
    report["warnings"] = [f"{m.model_id} level {j + 1} uses only one code on train items"
                          for m in (tiger, letter) for j, usage in enumerate(m.train_code_usage) if usage == 1]
    return (sas, tiger, letter), report


def _run_bridge(args, stage, preflight):
    import numpy as np
    import pandas as pd

    from slate_basket.data.amazon_relational import make_prediction_request
    from slate_basket.evaluation.compatibility import (
        RELATION_DEFINITION,
        CompatibilityGrader,
        assess_stage_c_scientific_acceptance,
        classify_next_item_relation,
        evaluate_r6a_cg_grid,
        fit_bridge_calibration,
        fit_leaf_strictness_threshold,
        freeze_stage_c_pools,
        r6a_excluded_items,
        report_h1a_native,
        report_substitute_side,
        score_stored_compatibility_slate,
        strict_complement_leaf,
    )

    admission, qualified, manifest = preflight
    data = _load_prepared(args) if args.prepared else _raw_inputs(args)
    if manifest is not None and _prepared_manifest(args.prepared) != manifest:
        raise ValueError("Prepared cohort payloads changed during loading")
    if admission["scientific_gate_verified"] and admission["department"] != data.department:
        raise ValueError("Prepared department does not match the audit receipt")
    model_data = data.model
    accessory_map = model_data.complement_leaves_by_leaf if model_data.accessory_source == "preregistered" else None
    policy = _accessory_policy(accessory_map, model_data.min_train_cooc_count)
    leaves = dict(zip(model_data.items_model.item_idx, model_data.items_model.leaf_category, strict=True))
    complements = model_data.complement_leaves_by_leaf
    compat = model_data.train_compat_table
    policy.update(department=data.department, compat_rule_source=compat.source, relation_definition=RELATION_DEFINITION)
    popularity = Counter(i for seq in model_data.train_sequences.values() for i in seq)
    pools = freeze_stage_c_pools(leaves, complements, popularity, args.pool_size)
    events = [e for e in data.test if qualified is None or leaves.get(e.history[-1]) in qualified]
    if len(pools.native) < 2 or not events:
        raise ValueError("Bridge requires at least two candidates and nonempty test events")
    pool_ids = ("native_next_item", "accessory_bridge")

    def pool_for(kind, anchor):
        return pools.native if kind == "native_next_item" else pools.accessory(anchor, leaves)

    cal = [e for e in data.validation if e.val_role == "calibration"]
    cal_inputs = {}
    for kind in pool_ids:
        nonempty = [(e, pool) for e in cal if (pool := pool_for(kind, e.history[-1]))]
        labels = [np.asarray([i == e.target_item for i in pool], dtype=int) for e, pool in nonempty]
        if not labels or np.unique(np.concatenate(labels)).tolist() != [0, 1]:
            raise ValueError(f"{kind} calibration needs positive and negative reachable candidates")
        focal = pd.DataFrame({"user_id": [e.user_id for e, _ in nonempty], "split": "val",
                              "val_role": [e.val_role for e, _ in nonempty], "n_observed": 0, "n_target": 1})
        cal_inputs[kind] = nonempty, focal, labels
    calibrators = {}
    models, training = _model_setup(args, model_data, pools.native,
                                    [e for e in data.validation if e.val_role == "tuning"])
    for model in models:
        for kind, (nonempty, focal, labels) in cal_inputs.items():
            raws = [model.score_next_item_request(make_prediction_request(e.user_id, e.history, pool, pool_id=kind))
                    for e, pool in nonempty]
            calibrators[model.model_id, kind] = fit_bridge_calibration(focal, [
                np.asarray([raw[i] for i in pool]) for raw, (_, pool) in zip(raws, nonempty, strict=True)
            ], labels)

    def predict():
        for event in events:
            anchor = event.history[-1]
            for kind in pool_ids:
                pool = pool_for(kind, anchor)
                request = make_prediction_request(event.user_id, event.history, pool, pool_id=kind)
                for model in models:
                    scores = model.score_next_item_request(request)
                    arms = evaluate_r6a_cg_grid(anchor, pool, scores, calibrators[model.model_id, kind][0],
                                                leaves, complements, compat, k=args.k)
                    for arm, result in arms.items():
                        yield {"user_id": request.user_id, "anchor_item": anchor, "model": model.model_id,
                               "pool": kind, "arm": arm, "slate": result.slate, "latency_ms": result.latency_ms}

    _jsonl_write(stage / "slates.jsonl", predict())
    _json(stage / "candidate_pool.json", {"native_next_item": pools.native,
                                         "accessory_by_anchor_leaf": dict(pools.accessory_by_anchor_leaf)})
    grader = CompatibilityGrader(data.compatibility_oracle)
    strictness = fit_leaf_strictness_threshold(compat, leaves, complements)
    test = {e.user_id: e for e in events}
    labels_by_user = {}
    for user, event in test.items():
        anchor, target = event.history[-1], event.target_item
        relation = classify_next_item_relation(anchor, target, data.compatibility_oracle, leaves, complements)
        labels_by_user[user] = {"relation": relation,
                                "strict_complement_leaf": strict_complement_leaf(relation, leaves.get(target), strictness),
                                "pair_hard_interface_match": grader.pair_hard_interface_match(anchor, target, relation, leaves)}
    metrics, unique = [], set()
    for row in _jsonl_read(stage / "slates.jsonl"):
        user, kind, arm, slate = row["user_id"], row["pool"], row["arm"], row["slate"]
        event = test[user]
        anchor = event.history[-1]
        pool = pool_for(kind, anchor)
        pool_set = set(pool)
        banned = r6a_excluded_items(anchor, pool, leaves, complements, compat) if arm.startswith("R6a") else set()
        key = user, row["model"], kind, arm
        if (kind not in pool_ids or row["anchor_item"] != anchor or key in unique or not set(slate) <= (pool_set - banned)
                or len(slate) != min(args.k, len(pool_set) - len(banned))):
            raise ValueError("Stored-slate pool, mask, identity or fill contract failed")
        unique.add(key)
        metrics.append({"user_id": user, "model": row["model"], "pool": kind, "arm": arm, **labels_by_user[user],
                        "target_in_pool": event.target_item in pool_set, "latency_ms": row["latency_ms"],
                        **score_stored_compatibility_slate(slate, anchor, event.target_item, grader,
                                                           leaves, complements, args.k,
                                                           coverage_source=model_data.accessory_source)})
    if len(metrics) != len(test) * len(models) * len(pool_ids) * 4:
        raise ValueError("Stored-slate arm/request coverage failed")
    native = [row for row in metrics if row["pool"] == "native_next_item"]
    h1a = report_h1a_native(row for row in native if row["arm"] == "Top-K")
    h1a.update(relation_definition=RELATION_DEFINITION, leaf_strictness={
        "source": compat.source, "definition": "incompatible_fraction_of_known_train_pairs_by_target_leaf",
        "median_threshold": strictness.threshold, "comparison": ">=",
        "by_leaf": dict(strictness.strictness_by_leaf), "known_pairs_by_leaf": dict(strictness.known_pairs_by_leaf),
    })
    acceptance = assess_stage_c_scientific_acceptance(
        h1a, metrics, audit_verified=admission["scientific_gate_verified"], accessory_source=model_data.accessory_source,
        allow_cross_period_text=args.allow_cross_period_text, synthetic=args.synthetic,
    )
    scientific = {"exploratory_only": acceptance["exploratory_only"], "scientific_acceptance": acceptance}
    frame = pd.DataFrame.from_records(row for row in metrics if row["pool"] == "accessory_bridge")
    groups = frame.groupby(["model", "arm"], sort=True)
    summary = groups[["incompat_at_k", "unknown_at_k", "fill_at_k", "ndcg_at_k", policy["coverage_metric"],
                      "mixed_parent_exclusions", "target_in_pool"]].mean()
    summary = summary.rename(columns={"target_in_pool": "target_in_pool_rate"})
    summary["n_events"] = groups.size()
    for p in (50, 95):
        summary[f"latency_p{p}_ms"] = groups.latency_ms.quantile(p / 100)
    summary = summary.reset_index()
    _csv(stage / "event_metrics.csv", metrics)
    _csv(stage / "h1a.csv", h1a["groups"])
    _json(stage / "h1a.json", h1a)
    summary.to_csv(stage / "bridge.csv", index=False)
    _json(stage / "bridge.json", {
        "summary": summary.to_dict("records"),
        "latency_scope": "arm_mask_and_selection_after_shared_scoring_and_calibration",
        **policy,
        **scientific,
        "substitute_side_native_control": report_substitute_side(native),
        "calibration": {f"{model_id}/{kind}": asdict(value[1]) for (model_id, kind), value in calibrators.items()},
        "training": training,
    })
    files = dict(summary="bridge.json", summary_csv="bridge.csv", metrics="event_metrics.csv",
                 h1a="h1a.json", h1a_csv="h1a.csv", slates="slates.jsonl", candidate_pool="candidate_pool.json")
    return files, {"n_test_events": len(test), "n_calibration_users": len(cal), "n_stored_slates": len(metrics),
                   "n_users_excluded_timestamp_tie": data.n_users_excluded_timestamp_tie,
                   "stored_slate_contract": "passed", "k": args.k, "pool_size": len(pools.native),
                   **admission, **policy, **scientific}


def _raw_inputs(args):
    from slate_basket.data.amazon_relational import load_amazon_relational

    return load_amazon_relational(args.meta_2018, args.reviews_2018, args.meta_2023, args.ratings_2023,
                                  seed=args.seed, scratch_dir=args.scratch_dir, interaction_source=args.interaction_source,
                                  allow_cross_period_text=args.allow_cross_period_text,
                                  accessory_leaves_by_anchor_leaf=args.accessory_leaves,
                                  min_train_cooc_count=args.min_train_cooc_count or 2,
                                  department=getattr(args, "department", None))


def _publish(args):
    preflight = _verify_audit(args) if args.mode == "eval_bridge" else None
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Directory inode lock: even a refusal leaves no new lock file in a
    # foreign directory. All writers hold this through pointer publication.
    lock = os.open(out, os.O_DIRECTORY | os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt_path = out / "receipt.json"
        if any(out.iterdir()):
            if not args.overwrite:
                raise FileExistsError(f"Artifacts already exist: {out}; use --overwrite")
            try:
                existing = _strict_object(receipt_path)
            except (OSError, ValueError) as exc:
                raise ValueError(f"Refusing overwrite without an owned regular receipt: {exc}") from exc
            protocol = existing.get("protocol")
            if (existing.get("dataset") != DATASET or existing.get("mode") != args.mode
                    or not isinstance(protocol, str) or not protocol.startswith(PROTOCOL_PREFIX)
                    or existing.get("status") != "ok"
                    or existing.get("interaction_source") != args.interaction_source
                    or existing.get("synthetic") is not args.synthetic):
                raise ValueError("Refusing overwrite of a foreign Stage C dataset, protocol, mode or cohort source")
        with tempfile.TemporaryDirectory(prefix=".stage_c_", dir=out) as workspace:
            temp = Path(workspace)
            stage = temp / "artifacts"
            stage.mkdir()
            files, counts = (_run_audit(args, stage) if preflight is None else _run_bridge(args, stage, preflight))
            generation = f"run_{temp.name.removeprefix('.stage_c_')}"
            receipt = {"receipt_version": 5, "dataset": DATASET, "protocol": PROTOCOL, "cohort": generation,
                       "interaction_source": args.interaction_source,
                       "allow_cross_period_text": args.allow_cross_period_text,
                       "status": "ok", "mode": args.mode, "seed": args.seed,
                       "synthetic": args.synthetic, **counts,
                       "artifacts": {k: f"{generation}/{v}" for k, v in files.items()}}
            _json(temp / "receipt.json", receipt)
            if args.mode == "audit_join":
                _json(stage / "receipt.json", receipt)
            # Immutable payloads first, then atomic pointer replacement. A
            # reader of an old receipt continues to see its original artifacts.
            os.replace(stage, out / generation)
            os.replace(temp / "receipt.json", receipt_path)
    finally:
        os.close(lock)
    print(f"STAGE_C_{args.mode.upper()}_OK {receipt_path}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("audit_join", "eval_bridge"), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    for field in ("meta-2018", "reviews-2018", "meta-2023", "ratings-2023", "prepared", "text-model", "scratch-dir",
                  "audit-receipt"):
        parser.add_argument(f"--{field}", type=Path)
    parser.add_argument("--interaction-source", choices=("2018", "2023"), default="2018")
    parser.add_argument("--department", help="match a leaf/category path token before joining or splitting Amazon data")
    parser.add_argument("--allow-cross-period-text", action="store_true",
                        help="sensitivity only: use matched other-period text, never expand the item universe")
    parser.add_argument("--accessory-leaves-by-anchor-leaf", dest="accessory_leaves", type=Path,
                        help="strict JSON pre-registered accessory leaf mapping; frozen in prepared cohorts")
    parser.add_argument("--min-train-cooc-count", type=int, help="minimum directed train leaf transitions (default 2)")
    parser.add_argument("--export-prepared", action="store_true")
    parser.add_argument("--synthetic", action="store_true", help="use only tiny smoke-test model configurations")
    parser.add_argument("--allow-synthetic-unverified", action="store_true",
                        help="bypass the audit only for synthetic CPU eval_bridge, marking evidence unverified")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--pool-size", type=int, default=200)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--codebook-size", type=int)
    parser.add_argument("--tiger-tokenizer", choices=("rq_vae", "rq_kmeans"), default="rq_vae")
    parser.add_argument("--letter-weight-grid", type=float, nargs=2, action="append", metavar=("CF", "DIV"),
                        help="optional pairs selected only by val/tuning next-item NDCG")
    args = parser.parse_args(argv)
    if args.mode == "eval_bridge" and args.batch_size < 2:
        parser.error("eval_bridge requires --batch-size >= 2")
    raw = (args.meta_2018, args.reviews_2018, args.meta_2023, args.ratings_2023)
    if args.prepared:
        if args.mode != "eval_bridge" or any(raw):
            parser.error("--prepared is exclusive with raw inputs and requires eval_bridge")
    elif (not args.meta_2018 or not args.meta_2023
          or not (args.reviews_2018 if args.interaction_source == "2018" else args.ratings_2023)
          or (args.mode == "eval_bridge" and not args.allow_synthetic_unverified)):
        parser.error("Supply both metadata files and the selected interaction source, or use audited --prepared")
    if args.allow_synthetic_unverified and (
            args.mode != "eval_bridge" or not args.synthetic or args.device != "cpu" or args.audit_receipt):
        parser.error("--allow-synthetic-unverified is only for synthetic CPU eval_bridge without --audit-receipt")
    if args.audit_receipt and (args.mode != "eval_bridge" or not args.prepared):
        parser.error("--audit-receipt requires prepared eval_bridge inputs")
    if args.export_prepared and args.mode != "audit_join":
        parser.error("--export-prepared only applies to audit_join")
    if args.mode == "eval_bridge" and not args.synthetic and not (args.text_model and args.text_model.is_dir()):
        parser.error("Prepared eval_bridge requires a local --text-model directory")
    if (min(args.threads, args.pool_size, args.k, args.batch_size) < 1
            or (args.epochs is not None and args.epochs < 1)
            or (args.codebook_size is not None and args.codebook_size < 4)
            or (args.min_train_cooc_count is not None and args.min_train_cooc_count < 2)):
        parser.error("Invalid training/decoding budget; LETTER needs at least four codes per level")
    try:
        if args.department is not None:
            from slate_basket.data.amazon_relational import normalize_department

            args.department = normalize_department(args.department)
        if args.accessory_leaves is not None:
            from slate_basket.data.amazon_relational import validate_accessory_leaves

            args.accessory_leaves = validate_accessory_leaves(_strict_object(args.accessory_leaves))
        return _publish(args)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
