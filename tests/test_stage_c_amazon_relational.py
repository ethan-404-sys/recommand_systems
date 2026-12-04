"""Fast offline Stage C mechanism tests. All Amazon files are made under tmp_path."""

import ast
import csv
import gzip
import json
import subprocess
import sys
from collections import Counter
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from slate_basket.evaluation import compatibility
from slate_basket.data.amazon_relational import (
    MODEL_COLUMNS,
    CompatibilityOracle,
    TrainCompatibilityTable,
    audit_amazon_cross_version_files,
    audit_amazon_cross_version_join,
    compare_interfaces,
    extract_text_interfaces,
    fit_train_compatibility,
    load_amazon_relational,
    make_prediction_request,
)
from slate_basket.evaluation.compatibility import (
    CompatibilityGrader,
    FrozenDualTowerScorer,
    assess_stage_c_scientific_acceptance,
    classify_next_item_relation,
    evaluate_r6a_cg_grid,
    fit_bridge_calibration,
    fit_leaf_strictness_threshold,
    freeze_stage_c_pools,
    r6a_excluded_items,
    relation_difference_in_differences,
    report_h1a_native,
    report_substitute_side,
    residual_quantization_mse_curve,
    score_stored_compatibility_slate,
    strict_complement_leaf,
)
from slate_basket.evaluation.metrics import ndcg_at_k
from slate_basket.methods.registry import METHOD_REGISTRY, STAGE_C_METHOD_REGISTRY, formal_methods
from slate_basket.models.l1_independent.sasrec import SASRecConfig
from slate_basket.models.l4_generative.letter import LETTERTIGERRecommender, select_letter_regularization
from slate_basket.models.l4_generative.t5_sid_backbone import T5SIDBackbone, T5SIDConfig
from slate_basket.models.l4_generative.tiger import (
    NextItemFitConfig,
    OriginalTIGERRecommender,
    SASRecNextItemAdapter,
    _next_item_batches,
    _prepare_sequences,
)
from slate_basket.models.l5_llm.semantic_ids import strict_amazon_item_texts
from slate_basket.models.tokenizers import LETTERConfig, LETTERTokenizer, RQKMeansTokenizer, RQVAEConfig
from slate_basket.models.tokenizers.rq_vae import disambiguate_codes


@pytest.fixture(scope="module", autouse=True)
def _single_thread_cpu():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


CATALOG = {
    "ANCHOR": ("body", "Nikon Z mirrorless camera"),
    "BODY": ("body", "Nikon Z alternate body"),
    "CASE": ("case", "Nikon Z waterproof case"),
    "CABLE": ("cable", "USB-C remote lead"),
    "BATTERY": ("battery", "EN-EL15 battery pack"),
    "MOUNT": ("lens", "Canon RF lens adapter"),
}
ANCHOR, BODY, CASE, CABLE, BATTERY, MOUNT = CATALOG


def inputs(folder, *, variant_ids=False, mixed=False, sentinel=False, camera=False):
    folder.mkdir()
    m18, r18, m23, r23 = (folder / name for name in ("meta.json.gz", "reviews.json.gz", "meta.jsonl", "ratings.csv.gz"))
    with gzip.open(m18, "wt") as f18, m23.open("w") as f23:
        for asin, (leaf, title) in CATALOG.items():
            legacy = {"asin": "LEGACY_CASE" if variant_ids and asin == CASE else asin,
                      "category": [leaf], "title": title}
            if asin == ANCHOR:
                legacy["also_view"] = [BODY if not sentinel else MOUNT]
                legacy["related"] = {"also_bought": ["LEGACY_CASE" if variant_ids else CASE]} if not sentinel else {}
                legacy["bought_together"] = [CABLE] if not sentinel else [BATTERY]
            modern = {"parent_asin": asin, "categories": [leaf], "title": title,
                      "bullet_points": ["lightweight", "kit"], "description": "sample catalog", "price": 14.0}
            if camera:
                # Keep the explicit leaf stable while exercising both category path formats.
                legacy.update(leaf_category=leaf, category=[["Electronics", "Camera &amp; Photo", leaf]])
                modern.update(leaf_category=leaf, categories=["Electronics > Camera & Photo", leaf])
            f18.write(repr(legacy) + "\n")
            if asin == CASE and variant_ids:
                modern["child_asins"] = ["LEGACY_CASE", "ANOTHER_CASE"] if mixed else ["LEGACY_CASE"]
            if asin in (ANCHOR, BODY, CASE, MOUNT):
                modern["details"] = {"Lens Mount": "Nikon Z", "Battery Required": "Yes",
                                     "Batteries": "No", "Mounting Type": "Wall mount"}
            if asin == CASE:
                modern["spec__mount"] = ["Canon RF"] if mixed else ["Nikon Z"]
                if sentinel:
                    modern["details"]["Lens Mount"] = "Canon RF"
                    modern["spec__mount"] = "Canon RF"
            f23.write(json.dumps(modern) + "\n")
    with gzip.open(r18, "wt") as f18, gzip.open(r23, "wt", newline="") as f23:
        writer = csv.DictWriter(f23, fieldnames=["user_id", "asin", "parent_asin", "timestamp"])
        writer.writeheader()
        for n in range(10):
            train = (ANCHOR, CASE, BODY, CABLE, ANCHOR, BATTERY, MOUNT, CABLE)
            user = f"u{n}"
            seq = (*train, ANCHOR, MOUNT if sentinel else (BODY if n % 2 else CASE))
            for t, asin in enumerate(seq, 1):
                f18.write(json.dumps({"reviewerID": user, "asin": "LEGACY_CASE" if variant_ids and asin == CASE else asin,
                                      "unixReviewTime": t}) + "\n")
            # Deliberately colliding IDs, completely separate history.
            for t, asin in enumerate((ANCHOR, MOUNT, CASE, CABLE, BATTERY, MOUNT), 100):
                writer.writerow({"user_id": user, "asin": asin, "parent_asin": asin, "timestamp": 1000*t})
    return m18, r18, m23, r23


def _tiny():
    return T5SIDConfig(d_model=16, d_ff=24, d_kv=8, n_heads=2, n_encoder_layers=1,
                       n_decoder_layers=1, user_buckets=4, dropout=0.0, score_batch_size=3)


def _fit():
    return NextItemFitConfig(epochs=1, batch_size=8)


def test_sentinel_invariance_reranks_not_outcomes(tmp_path):
    base = load_amazon_relational(*inputs(tmp_path / "base", variant_ids=True))
    twin = load_amazon_relational(*inputs(tmp_path / "twin", variant_ids=True, sentinel=True))
    assert tuple(base.items_model.columns) == MODEL_COLUMNS
    pd.testing.assert_frame_equal(base.items_model, twin.items_model)
    assert base.model.train_sequences == twin.model.train_sequences
    assert base.model.train_compat_table == twin.model.train_compat_table
    assert base.model.complement_leaves_by_leaf == twin.model.complement_leaves_by_leaf
    a, b = strict_amazon_item_texts(base.items_model), strict_amazon_item_texts(twin.items_model)
    assert a == b
    assert Counter(e.val_role for e in base.validation) == {"tuning": 4, "calibration": 3, "selection": 3}
    assert len({e.user_id for e in base.validation}) == len(base.validation)
    by_asin = base.items_model.set_index("parent_asin").item_idx
    anchor, case = by_asin[ANCHOR], by_asin["LEGACY_CASE"]
    assert base.compatibility_oracle.relation(anchor, case) == "complement"
    assert twin.compatibility_oracle.relation(anchor, case) == "unknown"
    assert CompatibilityGrader(base.compatibility_oracle).grade(anchor, case).grade == "compatible"
    assert CompatibilityGrader(twin.compatibility_oracle).grade(anchor, case).grade == "incompatible"
    assert base.model.train_sequences["u0"][1] == case  # historical ID, oracle joined to 2023 parent
    pool = list(base.items_model.item_idx)
    predictions, ndcgs, sids = [], [], []
    for data, texts in ((base, a), (twin, b)):
        # Deterministic numerical content representation only from the permitted text.
        x = np.asarray([[len(s), s.count("Z"), s.count("case"), s.count("RF")] for s in texts], dtype=np.float32) / 20
        recommender = OriginalTIGERRecommender(
            tokenizer_type="rq_kmeans", tokenizer_config=RQVAEConfig(4, codebook_size=3),
            backbone_config=_tiny(), fit_config=_fit(), device="cpu")
        recommender.fit_next_item_sequences(data.model.train_sequences, x, seed=7)
        sids.append(recommender.item_sids)
        event = data.test[0]
        req = make_prediction_request(event.user_id, event.history, pool)
        assert len(fields(req)) == 12 and req.metadata == {} and req.observed_items == []
        assert req.history_items[-1] == anchor and "target_item" not in vars(req)
        predictions.append(recommender.recommend_next(req, k=len(pool), beam_width=len(pool)))
        slate = [i for i, _ in predictions[-1]]
        ndcgs.append(ndcg_at_k(slate, {event.target_item}, len(pool)))
    assert sids[0] == sids[1]
    assert predictions[0] == predictions[1]
    assert ndcgs[0] != ndcgs[1]


@pytest.mark.parametrize("forbidden", [
    "spec__mount", "SPEC_secret", "details", "Tech1", "tech2", "also_view", "ALSO_VIEWED", "also_buy",
    "also_bought", "Bought_Together_extra",
])
def test_strict_text_refuses_even_blank_forbidden_columns(forbidden):
    catalog = pd.DataFrame({"title": ["OK"], "leaf_category": ["IGNORE"]})
    assert strict_amazon_item_texts(catalog) == ["OK"]
    with pytest.raises(ValueError, match="Forbidden Amazon model columns"):
        strict_amazon_item_texts(catalog.assign(**{forbidden: None}))


def test_mixed_parent_gate_requires_explicit_evidence(tmp_path):
    audit = audit_amazon_cross_version_join
    no_children = load_amazon_relational(*inputs(tmp_path / "parent_only", mixed=True))
    assert audit(no_children)["mixed_parent_gate_passed"] is None
    assert audit(no_children)["n_observed_mixed_parents"] == 1
    mixed = load_amazon_relational(*inputs(tmp_path / "mixed_ids", variant_ids=True, mixed=True))
    assert audit(mixed)["mixed_parent_gate_passed"] is None
    by_leaf = {row["leaf_category"]: row for row in audit(mixed)["leaves"]}
    assert by_leaf["case"]["structured_spec_coverage"] == 1
    assert by_leaf["case"]["mixed_parent_gate_passed"] is None
    assert by_leaf["body"]["mixed_parent_gate_passed"] is None
    assert audit(mixed)["n_complement_test_events"] == 5
    assert audit(mixed)["complement_gate_passed"] is False
    ix = mixed.items_model.set_index("parent_asin").item_idx
    grade = CompatibilityGrader(mixed.compatibility_oracle).grade(ix[ANCHOR], ix["LEGACY_CASE"])
    assert grade.grade == "unknown" and grade.mixed_parent_excluded
    clean = load_amazon_relational(*inputs(tmp_path / "clean_ids", variant_ids=True))
    assert audit(clean)["mixed_parent_gate_passed"] is None
    assert not clean.compatibility_oracle.items.spec__battery_model.map(bool).any()


def test_child_label_agreement_is_not_a_mixed_parent(tmp_path):
    m18, r18, m23, r23 = inputs(tmp_path / "signed")
    rows = [json.loads(line) for line in m23.read_text().splitlines()]
    case = next(row for row in rows if row["parent_asin"] == CASE)
    case["variants"] = [
        {"asin": variant, "details": {"Lens Mount": ["Nikon Z", "Canon RF"]}}
        for variant in ("CHILDONE", "CHILDTWO")
    ]
    m23.write_text("".join(json.dumps(row) + "\n" for row in rows))
    data = load_amazon_relational(m18, r18, m23, r23)
    case_row = data.compatibility_oracle.items.set_index("leaf_category").loc["case"]
    assert case_row.n_children_with_structured_evidence == 2 and not case_row.mixed_parent
    case_audit = next(row for row in audit_amazon_cross_version_join(data)["leaves"] if row["leaf_category"] == "case")
    assert case_audit["mixed_parent_gate_passed"] is True
    case["variants"][1]["details"]["Lens Mount"] = "Canon RF"
    m23.write_text("".join(json.dumps(row) + "\n" for row in rows))
    data = load_amazon_relational(m18, r18, m23, r23)
    assert data.compatibility_oracle.items.set_index("leaf_category").loc["case", "mixed_parent"]
    case_audit = next(row for row in audit_amazon_cross_version_join(data)["leaves"] if row["leaf_category"] == "case")
    assert case_audit["mixed_parent_rate_worst_case_upper_bound"] == 1
    assert case_audit["mixed_parent_gate_passed"] is None


def test_complement_volume_cannot_substitute_for_child_variant_evidence(tmp_path):
    ds = load_amazon_relational(*inputs(tmp_path / "no_child_labels", variant_ids=True))
    event = next(e for e in ds.test if ds.compatibility_oracle.relation(e.history[-1], e.target_item) == "complement")
    ds = replace(ds, test=tuple(replace(event, user_id=str(i)) for i in range(2000)))
    audit = audit_amazon_cross_version_join(ds)
    assert audit["n_complement_test_events"] == 2000 and audit["n_parents_with_explicit_child_ids"] == 1
    assert audit["n_parents_with_child_ids_and_interface_evidence"] == 0
    assert audit["mixed_parent_gate_passed"] is None
    assert audit["scientific_gate_passed"] is not True


def test_section_74_classifier_is_shared_and_same_leaf_also_buy_fails_both_audits(tmp_path):
    files = inputs(tmp_path / "wrong_relation")
    meta18, reviews, meta23, _ = files
    with gzip.open(meta18, "rt") as stream:
        rows = [ast.literal_eval(line) for line in stream]
    rows[0].pop("also_view")
    rows[0]["also_buy"] = [BODY, CASE, CABLE]
    with gzip.open(meta18, "wt") as stream:
        stream.writelines(json.dumps(row) + "\n" for row in rows)
    rows = [json.loads(line) for line in meta23.read_text().splitlines()]
    for row in rows:
        if row["parent_asin"] in {ANCHOR, BODY}:
            row["variants"] = [{"asin": f"{row['parent_asin']}_VAR{v}", "details": {"Lens Mount": "Nikon Z"}}
                               for v in range(2)]
    meta23.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with gzip.open(reviews, "wt") as stream:
        for user in range(2000):
            for t, item in enumerate((CASE, ANCHOR, BODY), 1):
                stream.write(json.dumps(dict(reviewerID=str(user), asin=item, unixReviewTime=t)) + "\n")
    policy = {"accessory_leaves_by_anchor_leaf": {"body": ["case", "cable"]}}
    data = load_amazon_relational(*files, **policy)
    report = audit_amazon_cross_version_join(data)
    assert report == audit_amazon_cross_version_files(*files, **policy)
    assert report["n_test_events"] == 2000 and report["n_qualified_leaves"] == 1
    assert report["n_complement_test_events"] == 0
    assert report["complement_gate_passed"] is report["scientific_gate_passed"] is False
    ids = data.items_model.set_index("asin").item_idx
    oracle = data.compatibility_oracle
    leaves = data.items_model.set_index("item_idx").leaf_category.to_dict()
    accessory = data.model.complement_leaves_by_leaf
    a, b, c, d = map(ids.get, (ANCHOR, BODY, CASE, CABLE))
    assert oracle.relation(a, b) == "complement" and oracle.specs_for(a) and oracle.specs_for(b)
    assert [classify_next_item_relation(a, i, oracle, leaves, accessory) for i in (b, c, d)] == [
        "other", "complement", "other"]
    assert classify_next_item_relation(a, c, oracle, leaves, {}) == "other"
    dual = CompatibilityOracle(oracle.metadata, frozenset({(a, b), (a, c)}), oracle.complement_edges,
                               specs_by_item=dict(oracle.specs_by_item), spec_columns=oracle.spec_columns)
    assert dual.relation(a, b) == dual.relation(a, c) == "ambiguous"
    assert classify_next_item_relation(a, b, dual, leaves, accessory) == "substitute"
    assert classify_next_item_relation(a, c, dual, leaves, accessory) == "complement"


def test_sparse_oracle_storage_and_dense_lookup_round_trip(tmp_path):
    data = load_amazon_relational(*inputs(tmp_path / "sparse"))
    oracle = data.compatibility_oracle
    ids = data.items_model.set_index("asin").item_idx
    assert set(oracle.specs_by_item) == {ids[a] for a in (ANCHOR, BODY, CASE, MOUNT)}
    assert oracle.specs_for(ids[CABLE]) is oracle.specs_for(ids[BATTERY])
    audit_amazon_cross_version_join(data)
    grader = CompatibilityGrader(oracle)
    assert grader.grade(ids[ANCHOR], ids[CABLE]).grade == "unknown"
    assert "items" not in vars(oracle) and not any(c.startswith("spec__") for c in oracle.metadata)
    rows = list(oracle.item_records())
    assert "spec__mount" not in rows[ids[CABLE]] and rows[ids[ANCHOR]]["spec__mount"]
    restored = CompatibilityOracle.from_item_records(iter(rows), oracle.substitute_edges, oracle.complement_edges)
    pd.testing.assert_frame_equal(oracle.items, restored.items)
    assert oracle.items.loc[ids[CABLE], "spec__mount"] == frozenset()


@pytest.mark.parametrize("source", ["2018", "2023"])
def test_camera_department_filters_before_specs_joins_and_temporal_split(tmp_path, source):
    files = inputs(tmp_path / "department", camera=True)
    meta18, reviews, meta23, ratings = files
    kwargs = {"department": "Camera & Photo", "interaction_source": source}
    baseline = load_amazon_relational(*files, **kwargs)
    with gzip.open(meta18, "at") as stream:
        stream.write(json.dumps({"asin": "OUTSIDE", "category": ["Camera & Photo Gear"],
                                 "also_buy": [ANCHOR]}) + "\n")
    with meta23.open("a") as stream:
        stream.write(json.dumps({"parent_asin": "OUTSIDE", "leaf_category": "Camera & Photo Gear",
                                 "details": "{bad unscoped spec"}) + "\n")
    with gzip.open(reviews, "at") as stream:
        stream.write(json.dumps(dict(reviewerID="u0", asin="OUTSIDE", unixReviewTime=99)) + "\n")
    with gzip.open(ratings, "at") as stream:
        stream.write("u0,OUTSIDE,OUTSIDE,999999\n")
    data = load_amazon_relational(*files, **kwargs)
    assert data.department == "Camera & Photo"
    pd.testing.assert_frame_equal(data.items_model, baseline.items_model)
    assert data.model.train_sequences == baseline.model.train_sequences
    assert data.validation == baseline.validation and data.test == baseline.test
    assert data.compatibility_oracle.complement_edges == baseline.compatibility_oracle.complement_edges
    audit = audit_amazon_cross_version_join(data)
    assert audit == audit_amazon_cross_version_files(*files, **kwargs)
    assert (audit["department"], audit["n_items"], audit["n_test_events"], audit["n_joined"]) == (
        "Camera & Photo", 6, 10, 6)
    leaves = data.items_model.set_index("item_idx").leaf_category.to_dict()
    pools = freeze_stage_c_pools(leaves, data.model.complement_leaves_by_leaf, {}, pool_size=20)
    assert set(pools.native) == set(data.items_model.item_idx) == set(range(6))


@pytest.mark.parametrize("source", ["2018", "2023"])
def test_camera_department_selects_leaf_only_from_matching_paths(tmp_path, source):
    files = inputs(tmp_path / "multiple_paths", camera=True)
    camera = ["Camera &amp; Photo", "Adapters"]
    computers = ["Electronics", "Computers", "Adapters"]
    for path, id_key, category_key, opener in ((files[0], "asin", "category", gzip.open),
                                               (files[2], "parent_asin", "categories", open)):
        with opener(path, "at") as stream:
            for asin, direct in (("DUAL", None), ("STABLE", "Adapters"), ("STALE_PATH", " > ".join(computers)),
                                 ("STALE_LEAF", "Computers"), ("ANCESTOR", "Camera & Photo")):
                record = {id_key: asin, category_key: [camera, computers]}
                if direct is not None:
                    record["leaf_category"] = direct
                stream.write(json.dumps(record) + "\n")

    scoped = load_amazon_relational(*files, interaction_source=source, department="Camera & Photo")
    expected = {asin: "Camera & Photo > Adapters" for asin in ("DUAL", "STALE_PATH", "STALE_LEAF", "ANCESTOR")}
    expected["STABLE"] = "Adapters"
    assert scoped.items_model.set_index("asin").leaf_category.loc[list(expected)].to_dict() == expected
    assert set(scoped.compatibility_oracle.metadata.leaf_category) == set(scoped.items_model.leaf_category)
    audit = audit_amazon_cross_version_join(scoped)
    assert audit == audit_amazon_cross_version_files(*files, interaction_source=source, department="Camera & Photo")
    assert {row["leaf_category"]: row["n_items"] for row in audit["leaves"]}["Camera & Photo > Adapters"] == 4
    unscoped = load_amazon_relational(*files, interaction_source=source).items_model.set_index("asin").leaf_category
    assert unscoped["DUAL"] == unscoped["STALE_PATH"] == "Electronics > Computers > Adapters"
    assert unscoped["STABLE"] == "Adapters" and unscoped["STALE_LEAF"] == "Computers"


def test_one_evidenced_parent_cannot_qualify_a_ten_parent_leaf(tmp_path):
    files = inputs(tmp_path / "partially_evidenced")
    old, _, new, _ = files
    with gzip.open(old, "at") as out:
        for j in range(8):
            out.write(json.dumps({"asin": f"BODYEXTRA{j}", "category": ["body"], "title": "Nikon Z"}) + "\n")
    parents = [json.loads(line) for line in new.read_text().splitlines()]
    parents.extend({"parent_asin": f"BODYEXTRA{j}", "categories": ["body"], "details": {"Lens Mount": "Nikon Z"}}
                   for j in range(8))

    def audit_with_evidence(evidenced, *, label_listed=False):
        for row in parents:
            p = row["parent_asin"]
            if p in evidenced:
                children = [f"{p}_VAR{v}" for v in range(2)]
                if label_listed:
                    children.extend(row.get("child_asins", ()))
                row["variants"] = [{"asin": child, "details": {"Lens Mount": "Nikon Z"}} for child in children]
        new.write_text("".join(json.dumps(row) + "\n" for row in parents))
        ds = load_amazon_relational(*files)
        example = next(e for e in ds.test if ds.compatibility_oracle.relation(e.history[-1], e.target_item) == "complement")
        result = audit_amazon_cross_version_join(replace(ds, test=tuple(
            replace(example, user_id=f"u{i}") for i in range(2000))))
        return result, next(leaf for leaf in result["leaves"] if leaf["leaf_category"] == "body")

    audit, leaf = audit_with_evidence({ANCHOR})
    assert (leaf["n_parents"], leaf["n_parents_with_child_ids_and_interface_evidence"], leaf["n_unevidenced_parents"]) == (10, 1, 9)
    assert leaf["mixed_parent_rate_among_evidenced"] == 0 and leaf["mixed_parent_rate_worst_case_upper_bound"] == .9
    assert leaf["mixed_parent_gate_passed"] is None and audit["scientific_gate_passed"] is None
    assert audit["n_complement_test_events_in_qualified_leaves"] == 0
    extra_children = [f"ARCHIVE_CHILD{j}" for j in range(30)]
    with gzip.open(old, "at") as out:
        for child in extra_children:
            out.write(json.dumps({"asin": child, "category": ["body"], "title": "Nikon Z variant"}) + "\n")
    next(row for row in parents if row["parent_asin"] == ANCHOR)["child_asins"] = extra_children
    audit, leaf = audit_with_evidence({ANCHOR})
    assert leaf["n_items"] == 40 and leaf["n_parents"] == 10
    assert leaf["mixed_parent_rate_worst_case_upper_bound"] == 1 and leaf["mixed_parent_gate_passed"] is None
    assert audit["scientific_gate_passed"] is None
    audit, leaf = audit_with_evidence({ANCHOR, BODY, *(f"BODYEXTRA{j}" for j in range(5))}, label_listed=True)
    assert leaf["mixed_parent_rate_worst_case_upper_bound"] == .3
    assert leaf["mixed_parent_gate_passed"] is True and audit["scientific_gate_passed"] is True


def test_two_labeled_children_cannot_certify_a_third_unlabeled_child(tmp_path):
    files = inputs(tmp_path / "partial_child_coverage")
    meta = files[2]
    rows = [json.loads(line) for line in meta.read_text().splitlines()]
    row = next(r for r in rows if r["parent_asin"] == CASE)
    row["child_asins"] = ["CASE_CHILD0", "CASE_CHILD1", "CASE_CHILD2"]
    row["variants"] = [{"asin": child, "details": {"Lens Mount": "Nikon Z"}} for child in row["child_asins"][:2]]

    def load_leaf():
        meta.write_text("".join(json.dumps(r) + "\n" for r in rows))
        data = load_amazon_relational(*files)
        audit = audit_amazon_cross_version_join(data)
        return (data.compatibility_oracle.items.set_index("leaf_category").loc["case"],
                next(leaf for leaf in audit["leaves"] if leaf["leaf_category"] == "case"))

    parent, case = load_leaf()
    assert parent["n_explicit_child_ids"] == 3 and parent["n_children_with_structured_evidence"] == 2
    assert not parent["confirmed_mixed_parent"] and not parent["explicit_child_variant_evidence"]
    assert case["n_unevidenced_parents"] == 1 and case["mixed_parent_rate_worst_case_upper_bound"] == 1
    assert case["mixed_parent_gate_passed"] is None
    row["variants"].append({"asin": row["child_asins"][2], "details": {"Lens Mount": "Nikon Z"}})
    parent, case = load_leaf()
    assert parent["explicit_child_variant_evidence"]
    assert case["mixed_parent_rate_worst_case_upper_bound"] == 0 and case["mixed_parent_gate_passed"] is True


def test_interaction_sources_are_exclusive_even_if_raw_user_ids_collide(tmp_path):
    m18, r18, m23, r23 = inputs(tmp_path / "same_user_ids", variant_ids=True)
    legacy = load_amazon_relational(m18, r18, m23, tmp_path / "absent.csv.gz")
    modern = load_amazon_relational(m18, tmp_path / "absent.json.gz", m23, r23, interaction_source="2023")
    ids = legacy.items_model.set_index("parent_asin").item_idx.to_dict()
    new_ids = modern.items_model.set_index("parent_asin").item_idx.to_dict()
    assert legacy.model.train_sequences["u0"] == tuple(ids[i] for i in
        (ANCHOR, "LEGACY_CASE", BODY, CABLE, ANCHOR, BATTERY, MOUNT, CABLE))
    assert modern.model.train_sequences["u0"] == tuple(new_ids[i] for i in (ANCHOR, MOUNT, CASE, CABLE))
    assert legacy.test[0].target_item == ids["LEGACY_CASE"] and modern.test[0].target_item == new_ids[MOUNT]
    assert legacy.compatibility_oracle.relation(ids[ANCHOR], ids["LEGACY_CASE"]) == "complement"
    assert modern.compatibility_oracle.relation(new_ids[ANCHOR], new_ids[CASE]) == "complement"


def test_catalog_universe_and_text_are_same_period_except_explicit_text_sensitivity(tmp_path):
    m18, r18, m23, r23 = inputs(tmp_path / "catalog_period", variant_ids=True)
    rows = [json.loads(line) for line in m23.read_text().splitlines()]
    next(row for row in rows if row["parent_asin"] == ANCHOR).update(
        title="2023-only title", description="2023-only prose", features=["future accessory"],
        price=99, categories=["2023-only leaf"])
    rows.append({"parent_asin": "A_FIRST_FUTURE", "title": "never in 2018", "categories": ["body"],
                 "details": {"Lens Mount": "Nikon Z"}})
    m23.write_text("".join(json.dumps(row) + "\n" for row in rows))
    base = load_amazon_relational(m18, r18, m23, r23)
    sensitivity = load_amazon_relational(m18, r18, m23, r23, allow_cross_period_text=True)
    reverse = load_amazon_relational(m18, r18, m23, r23, interaction_source="2023")
    a, b, c = (d.items_model.set_index("parent_asin") for d in (base, sensitivity, reverse))
    assert list(a.index) == list(b.index) and "A_FIRST_FUTURE" not in a.index and "LEGACY_CASE" in a.index
    assert "A_FIRST_FUTURE" in c.index and "LEGACY_CASE" not in c.index
    pd.testing.assert_frame_equal(a.drop(columns=["title", "description", "bullet_points"]),
                                  b.drop(columns=["title", "description", "bullet_points"]))
    assert all("2023-only" not in t and "future accessory" not in t for t in strict_amazon_item_texts(base.items_model))
    assert b.loc[ANCHOR, "title"] == "2023-only title" and b.loc[ANCHOR, "leaf_category"] == "body"
    assert base.model.train_sequences == sensitivity.model.train_sequences
    oracle = base.compatibility_oracle.items.set_index("item_idx")
    assert oracle.loc[a.loc[ANCHOR, "item_idx"], "spec__mount"] == {"nikonz"}
    assert audit_amazon_cross_version_join(sensitivity)["allow_cross_period_text"] is True


def test_timestamp_ties_at_either_holdout_boundary_never_enter_any_split(tmp_path):
    m18, r18, m23, r23 = inputs(tmp_path / "ties")
    tied_rows = [
        {"reviewerID": u, "asin": i, "unixReviewTime": stamp}
        for u, dates in (("val_test_tie", (1, 2, 3, 3)), ("train_val_tie", (1, 2, 2, 3)),
                         ("train_internal_tie", (1, 1, 2, 3, 4)))
        for i, stamp in zip((MOUNT, ANCHOR, BATTERY, BODY, CASE), dates)
    ]
    with gzip.open(r18, "rt") as src:
        all_rows = [json.loads(line) for line in src] + tied_rows
    with gzip.open(r18, "wt") as dst:
        dst.writelines(json.dumps(row) + "\n" for row in all_rows)
    first = load_amazon_relational(m18, r18, m23, r23)
    alt = tmp_path / "reordered.json.gz"
    with gzip.open(alt, "wt") as dst:
        dst.writelines(json.dumps(row) + "\n" for row in reversed(all_rows))
    second = load_amazon_relational(m18, alt, m23, r23)
    assert first.model.train_sequences == second.model.train_sequences
    assert first.validation == second.validation and first.test == second.test
    excluded = {"val_test_tie", "train_val_tie"}
    assert excluded.isdisjoint(first.model.train_sequences)
    assert excluded.isdisjoint(e.user_id for e in (*first.validation, *first.test))
    assert "train_internal_tie" in first.model.train_sequences
    assert first.n_users_excluded_timestamp_tie == second.n_users_excluded_timestamp_tie == 2
    assert audit_amazon_cross_version_join(first) == audit_amazon_cross_version_files(m18, alt, m23, r23)


def test_timestamp_tied_val_anchor_is_skipped_and_training_uses_only_earlier_groups(tmp_path):
    m18, r18, m23, r23 = inputs(tmp_path / "val_anchor_tie")
    with gzip.open(r18, "wt") as out:
        for item, stamp in zip((ANCHOR, CASE, MOUNT, BODY, CABLE), (1, 2, 2, 3, 4), strict=True):
            out.write(json.dumps({"reviewerID": "u", "asin": item, "unixReviewTime": stamp}) + "\n")
    ds = load_amazon_relational(m18, r18, m23, r23)
    ids = ds.items_model.set_index("parent_asin").item_idx
    assert ds.validation == ()
    assert len(ds.test) == 1 and ds.test[0].history[-1] == ids[BODY] and ds.test[0].target_item == ids[CABLE]
    assert ds.model.train_group_sizes == {"u": (1, 2)}
    assert ds.model.train_compat_table.co_purchase_counts == {(ids[ANCHOR], ids[CASE]): 1, (ids[ANCHOR], ids[MOUNT]): 1}
    seqs = _prepare_sequences(ds.model.train_sequences, set(ids), ds.model.train_group_sizes)
    users, prefixes, targets = next(_next_item_batches(seqs, 8, 8, np.random.default_rng(13)))
    assert users == ("u", "u") and prefixes == ((ids[ANCHOR],), (ids[ANCHOR],))
    assert set(targets) == {ids[CASE], ids[MOUNT]}


def test_native_features_and_normalized_voltage_and_battery_gold(tmp_path):
    m18, r18, m23, r23 = inputs(tmp_path / "native_features")
    rows = [json.loads(line) for line in m23.read_text().splitlines()]
    modern = {r["parent_asin"]: r for r in rows}
    modern[ANCHOR].update(features=["Accepts 5.0 V", "LP-E6 battery"], feature="use indoors")
    modern[ANCHOR].pop("bullet_points")
    modern[ANCHOR]["details"] = {"Voltage": "5.0 V"}
    modern[CASE]["details"] = {"Voltage": "5 volts"}
    modern[CASE].pop("spec__mount")
    modern[BATTERY]["details"] = {"Battery Cell Composition": "Lithium Ion"}
    modern[CABLE]["details"] = {"Battery Type": "LP-E6"}
    m23.write_text("".join(json.dumps(row) + "\n" for row in rows))
    ds = load_amazon_relational(m18, r18, m23, r23, interaction_source="2023")
    ix = ds.items_model.set_index("parent_asin")
    assert ix.loc[ANCHOR, "bullet_points"] == "Accepts 5.0 V LP-E6 battery use indoors"
    assert "features" not in ix and "feature" not in ix
    attrs = ds.model.train_compat_table.item_attributes[ix.loc[ANCHOR, "item_idx"]]
    assert attrs["voltage"] == frozenset({"5v"}) and attrs["battery_model"] == frozenset({"lpe6"})
    assert compare_interfaces(extract_text_interfaces("5000 mV"), extract_text_interfaces("5.0 volts")) is True
    grade = CompatibilityGrader(ds.compatibility_oracle)
    assert grade.grade(ix.loc[ANCHOR, "item_idx"], ix.loc[CASE, "item_idx"]).grade == "compatible"
    assert grade.grade(ix.loc[BATTERY, "item_idx"], ix.loc[CABLE, "item_idx"]).grade == "unknown"


def test_battery_count_and_chemistry_prose_never_becomes_a_battery_model(tmp_path):
    m18, r18, m23, r23 = inputs(tmp_path / "battery_prose")
    rows = [json.loads(line) for line in m23.read_text().splitlines()]
    modern = {row["parent_asin"]: row for row in rows}
    modern[ANCHOR]["details"] = {"Batteries": "1 Lithium Ion batteries required."}
    modern[BODY]["details"] = {"Battery Type": "LP-E6"}
    m23.write_text("".join(json.dumps(row) + "\n" for row in rows))
    ds = load_amazon_relational(m18, r18, m23, r23)
    ids = ds.items_model.set_index("parent_asin").item_idx
    fields_by_item = ds.compatibility_oracle.items.set_index("item_idx")
    assert fields_by_item.loc[ids[ANCHOR], "spec__battery_chemistry"] == {"lithiumion"}
    assert fields_by_item.loc[ids[ANCHOR], "spec__battery_model"] == set()
    assert fields_by_item.loc[ids[BODY], "spec__battery_model"] == {"lpe6"}
    assert CompatibilityGrader(ds.compatibility_oracle).grade(ids[ANCHOR], ids[BODY]).grade == "unknown"


def test_voltage_conflicts_are_detected_by_role_even_with_matching_input(tmp_path):
    m18, r18, m23, r23 = inputs(tmp_path / "voltage_roles")
    rows = [json.loads(line) for line in m23.read_text().splitlines()]
    modern = {row["parent_asin"]: row for row in rows}
    modern[ANCHOR]["details"] = {"Input Voltage": "100–240 V", "Output Voltage": "12.0 volts"}
    modern[BODY]["details"] = {"Voltage": "Input 100-240 VAC; Output 24VDC"}
    modern[CABLE]["details"] = {"Rated Voltage": "12V"}
    m23.write_text("".join(json.dumps(row) + "\n" for row in rows))
    ds = load_amazon_relational(m18, r18, m23, r23)
    ids = ds.items_model.set_index("parent_asin").item_idx
    fields_by_item = ds.compatibility_oracle.items.set_index("item_idx")
    assert fields_by_item.loc[ids[ANCHOR], "spec__input_voltage"] == {"100-240v"}
    assert fields_by_item.loc[ids[ANCHOR], "spec__output_voltage"] == {"12v"}
    grade = CompatibilityGrader(ds.compatibility_oracle)
    assert grade.grade(ids[ANCHOR], ids[BODY]).grade == "incompatible"
    assert grade.grade(ids[ANCHOR], ids[CABLE]).grade == "unknown"
    a = extract_text_interfaces("Input 100-240 V; output: 12 V")
    b = extract_text_interfaces("Input: 100-240 V; output 24 V")
    assert a == {"input_voltage": {"100-240v"}, "output_voltage": {"12v"}}
    assert compare_interfaces(a, b) is False
    assert compare_interfaces(a, extract_text_interfaces("Rated voltage: 12 V")) is None


@pytest.mark.parametrize(("left", "right", "compatible"), [
    ("12 VAC", "12 VDC", False),
    ("100-240 VAC", "120 VAC", True),
    ("100-120 VAC", "220-240 VAC", False),
    ("100-150 VAC", "120-200 VAC", True),
])
def test_voltage_comparison_preserves_current_and_interval(left, right, compatible):
    a, b = [extract_text_interfaces(f"Input Voltage: {item}") for item in (left, right)]
    assert a["input_voltage"] and b["input_voltage"]
    assert compare_interfaces(a, b) is compatible


def test_chemistry_alone_is_unknown_and_never_triggers_r6a():
    a, b = map(extract_text_interfaces, ("Lithium Ion", "Alkaline"))
    table = TrainCompatibilityTable({0: a, 1: b}, {})
    leaves = {0: "body", 1: "battery"}
    assert compare_interfaces(a, b) is None
    gold = CompatibilityOracle(pd.DataFrame([
        {"item_idx": i, "spec__battery_chemistry": attrs["battery_chemistry"], "mixed_parent": False}
        for i, attrs in enumerate((a, b))
    ]), frozenset(), frozenset())
    assert CompatibilityGrader(gold).grade(0, 1).grade == "unknown"
    assert r6a_excluded_items(0, [1], leaves, {"body": {"battery"}}, table) == set()
    assert compare_interfaces({**a, "battery_model": {"lpe6"}}, {**b, "battery_model": {"lpe6"}}) is None
    assert compare_interfaces({**a, "battery_model": {"lpe6"}}, {**b, "battery_model": {"npfz100"}}) is False


def test_accessory_registration_bypasses_train_support_but_proxy_requires_repetition(tmp_path):
    ds = load_amazon_relational(*inputs(tmp_path / "accessory_policy"))
    ix = ds.items_model.set_index("parent_asin").item_idx
    a, b, c = ix[ANCHOR], ix[CASE], ix[MOUNT]
    sequences = {"u1": [a, b], "u2": [a, b], "u3": [a, c]}
    compat, proxy = fit_train_compatibility(ds.items_model, sequences)
    assert proxy == {"body": {"case"}}
    assert fit_train_compatibility(ds.items_model, sequences, min_train_cooc_count=3)[1] == {}
    with pytest.raises(ValueError, match="min_train_cooc_count"):
        fit_train_compatibility(ds.items_model, sequences, min_train_cooc_count=1)
    registered = fit_train_compatibility(ds.items_model, sequences,
                                          accessory_leaves_by_anchor_leaf={"body": ["lens"]})[1]
    assert registered == {"body": {"lens"}}
    leaves = ds.items_model.set_index("item_idx").leaf_category.to_dict()
    assert freeze_stage_c_pools(leaves, proxy, {}, 5).accessory(a, leaves) == (b,)
    assert freeze_stage_c_pools(leaves, registered, {}, 5).accessory(a, leaves) == (c,)
    scores = CompatibilityGrader(ds.compatibility_oracle)
    proxy_metrics = score_stored_compatibility_slate([b], a, c, scores, leaves, proxy,
                                                     coverage_source="train_cross_leaf_cooc")
    metrics = score_stored_compatibility_slate([c], a, c, scores, leaves, registered,
                                              coverage_source="preregistered")
    assert proxy_metrics["cross_leaf_cooc_coverage_proxy"] == 1
    assert "recommended_accessory_leaf_coverage_at_k" not in proxy_metrics
    assert metrics["recommended_accessory_leaf_coverage_at_k"] == 1
    assert "cross_leaf_cooc_coverage_proxy" not in metrics


def test_leaf_strictness_is_train_only_and_not_pair_hard_interface_matching():
    leaves = dict(enumerate(("body", "tight", "tight", "tight", "loose", "tied", "tied", "tight", "unknown")))
    items = pd.DataFrame({"item_idx": list(leaves), "leaf_category": list(leaves.values()),
                          "title": ["USB-C", "USB-A", "USB-A", "USB-C", "USB-C", "USB-A", "USB-C", "USB-C", "plain"]})
    accessory = {"body": ("tight", "loose", "tied", "unknown")}
    train = {"u": (0, 1, 2, 3, 4, 5, 6, 8)}
    table, _ = fit_train_compatibility(items, train, accessory_leaves_by_anchor_leaf=accessory)
    fit = fit_leaf_strictness_threshold(table, leaves, accessory)
    assert table.source == "train_text_interface" and 7 not in table.item_attributes
    assert fit.threshold == .5 and fit.strictness_by_leaf == {"tight": 2 / 3, "loose": 0., "tied": .5}
    assert fit.known_pairs_by_leaf == {"tight": 3, "loose": 1, "tied": 2}
    items.loc[7, ["title", "leaf_category"]] = ["USB-A", "loose"]
    changed_table, _ = fit_train_compatibility(items, train, accessory_leaves_by_anchor_leaf=accessory)
    assert fit == fit_leaf_strictness_threshold(changed_table, dict(zip(items.item_idx, items.leaf_category)), accessory)
    gold = CompatibilityOracle(pd.DataFrame({"item_idx": [0, 1, 4], "mixed_parent": [False] * 3,
                                             "spec__connector": [["usbc"], ["usba"], ["usbc"]]}),
                               frozenset(), frozenset({(0, 1), (0, 4)}))
    grader = CompatibilityGrader(gold)
    assert strict_complement_leaf("complement", "tight", fit) is True
    assert not grader.pair_hard_interface_match(0, 1, "complement", leaves)
    assert strict_complement_leaf("complement", "loose", fit) is False
    assert grader.pair_hard_interface_match(0, 4, "complement", leaves)
    assert strict_complement_leaf("complement", "tied", fit) is True
    assert strict_complement_leaf("complement", "unknown", fit) is None
    assert strict_complement_leaf("substitute", "tight", fit) is False


def _acceptance_rows():
    return [
        {"model": model, "user_id": user, "relation": relation, "pool": pool,
         "strict_complement_leaf": relation == "complement", "pair_hard_interface_match": False,
         "target_in_pool": True, "arm": arm, "ndcg_at_k": 1.,
         "fill_at_k": 1., "incompat_at_k": 0. if arm.startswith("R6a") else .2}
        for model in ("sasrec_next", "tiger_next")
        for pool in ("accessory_bridge", "native_next_item")
        for arm in ("Top-K", "CG-only", "R6a-only", "R6a+CG")
        for user, relation in (("S", "substitute"), ("C", "complement"))
    ]


def _accept_rows(data, **arm_policy):
    h1a = report_h1a_native((r for r in data if r["pool"] == "native_next_item" and r["arm"] == "Top-K"),
                           n_resamples=20)
    policy = {"audit_verified": True, "accessory_source": "preregistered", **arm_policy}
    return assess_stage_c_scientific_acceptance(h1a, data, **policy)


def test_scientific_acceptance_keeps_negative_and_unestimable_executions():
    rows = _acceptance_rows()
    accept = _accept_rows
    assert accept(rows) == dict(h1a_estimable=True, r6a_reduces_incompat=True, r6a_preserves_fill=True,
                                r6a_preserves_substitutes=True, passed=True, exploratory_only=False,
                                exploratory_reasons=[])
    no_strict = accept([dict(r, strict_complement_leaf=False) for r in rows])
    assert no_strict["h1a_estimable"] is False and no_strict["passed"] is None
    no_sub = accept([r for r in rows if r["relation"] != "substitute"])
    assert no_sub["r6a_preserves_substitutes"] is None and no_sub["passed"] is None
    reduced_by_empty_slots = accept([dict(r, fill_at_k=.8) if r["pool"] == "accessory_bridge"
                                     and r["arm"] == "R6a-only" else r for r in rows])
    assert reduced_by_empty_slots["r6a_reduces_incompat"] is True
    assert reduced_by_empty_slots["r6a_preserves_fill"] is False and reduced_by_empty_slots["passed"] is False
    neutral = accept([dict(r, incompat_at_k=.2) for r in rows])
    assert neutral["r6a_reduces_incompat"] is False and neutral["passed"] is False
    fractions = {"S": (.1, .3), "C": (.2, .2), "extra": (.3, .1)}
    accessory = [r for r in rows if r["pool"] == "accessory_bridge"]
    accessory += [dict(r, user_id="extra") for r in accessory if r["user_id"] == "C"]
    reordered = [dict(r, incompat_at_k=fractions[r["user_id"]][int(r["arm"].startswith("R6a"))])
                 for r in accessory]
    assert accept([r for r in rows if r["pool"] == "native_next_item"] + reordered)["r6a_reduces_incompat"] is False
    regression = accept([dict(r, ndcg_at_k=.7) if r["user_id"] == "S" and r["arm"] == "R6a+CG" else r for r in rows])
    assert regression["r6a_preserves_substitutes"] is False and regression["passed"] is False


@pytest.mark.parametrize("zero_stratum", ["substitute", "complement", "strict_complement_leaf"])
def test_h1a_requires_reachable_targets_in_every_stratum(zero_stratum):
    rows = _acceptance_rows()
    if zero_stratum == "strict_complement_leaf":
        # Non-strict complement support cannot stand in for the strict group.
        rows += [dict(r, user_id="other_complement", strict_complement_leaf=False) for r in rows if r["user_id"] == "C"]
    rows = [dict(r, target_in_pool=False, ndcg_at_k=0.) if (
        r["strict_complement_leaf"] if zero_stratum == "strict_complement_leaf" else r["relation"] == zero_stratum
    ) else r for r in rows]
    result = _accept_rows(rows)
    assert result["exploratory_only"] is False
    assert result["h1a_estimable"] is False and result["passed"] is None


@pytest.mark.parametrize(("policy", "reason"), [
    ({"audit_verified": False}, "audit_not_verified"),
    ({"allow_cross_period_text": True}, "cross_period_text"),
    ({"accessory_source": "train_cross_leaf_cooc"}, "accessory_leaves_not_preregistered"),
    ({"synthetic": True}, "synthetic_run"),
])
def test_otherwise_passing_metrics_cannot_certify_an_exploratory_arm(policy, reason):
    result = _accept_rows(_acceptance_rows(), **policy)
    assert result["h1a_estimable"] and result["r6a_reduces_incompat"] and result["r6a_preserves_fill"]
    assert result["r6a_preserves_substitutes"]
    assert result["passed"] is None and result["exploratory_only"] and result["exploratory_reasons"] == [reason]


def test_identity_quantizer_and_nested_mse():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(32, 7))
    anchor = torch.tensor(x[0], dtype=torch.float32)
    candidates = torch.tensor(x[1:], dtype=torch.float32)
    tower = nn.Sequential(nn.Linear(7, 5), nn.Dropout(.7))
    scorer = FrozenDualTowerScorer(tower, tower)
    scores = scorer.compare(anchor, candidates, anchor.clone(), candidates.clone())
    assert scores["max_abs_delta"] == 0.0 and torch.equal(scores["C"], scores["Q_frz"])
    a, b = (sorted(range(len(candidates)), key=lambda i: (-float(scores[k][i]), i)) for k in ("C", "Q_frz"))
    assert a == b and ndcg_at_k(a, {a[1]}, 10) == ndcg_at_k(b, {a[1]}, 10) > 0
    curve = residual_quantization_mse_curve(x, codebook_size=4, seed=19)
    assert len(curve) == 4 and np.all(np.diff(curve) <= 0)
    for levels in range(1, 5):
        tok = RQKMeansTokenizer(levels, 4, seed=19).fit(x)
        codes, rec = tok.transform(x)
        assert codes.shape == (len(x), levels)
        assert curve[levels - 1] == pytest.approx(np.square(x - rec).mean(), abs=1e-14)
    assert disambiguate_codes([[1, 2], [3, 0], [1, 2]], [7, 12, 1]) == {
        1: (1, 2, 0), 7: (1, 2, 1), 12: (3, 0, 0)}


def test_bridge_uses_identical_scores_and_keeps_unknown_and_substitutes():
    pool = list(range(1, 16))
    leaves = {0: "body", **dict.fromkeys(pool, "case"), 2: "body", 14: "lens", 15: "power"}
    complement_leaves = {"body": {"case", "lens", "power", "body"}}  # same-leaf must still never mask
    train_table = {(0, 1): False, (0, 2): False, (0, 3): None}
    oracle = CompatibilityOracle(pd.DataFrame(
        [{"item_idx": i, "spec__mount": [] if i == 3 else ["z"] if i != 1 else ["rf"],
          "mixed_parent": False} for i in range(16)]), frozenset(), frozenset())
    focal = pd.DataFrame({"split": ["val"], "val_role": ["calibration"], "user_id": ["c"],
                          "n_observed": [0], "n_target": [1]})
    cal, _ = fit_bridge_calibration(focal, [np.zeros(4)], [np.array([0, 1, 0, 0])])
    with pytest.raises(ValueError, match="calibration"):
        fit_bridge_calibration(focal.assign(val_role="tuning"), [np.zeros(4)], [np.array([0, 1, 0, 0])])
    scores = {i: -i / 10 for i in pool}
    result = evaluate_r6a_cg_grid(0, pool, scores, cal, leaves, complement_leaves, train_table)
    assert set(result) == {"Top-K", "R6a-only", "CG-only", "R6a+CG"}
    assert r6a_excluded_items(0, pool, leaves, complement_leaves, train_table) == {1}
    assert {2, 3} <= set(result["R6a-only"].slate)
    assert all(s == result["Top-K"].candidate_scores[i] for i, s in result["R6a-only"].candidate_scores.items())
    assert all(s == result["CG-only"].hit_probs[i] for i, s in result["R6a+CG"].hit_probs.items())
    grader = CompatibilityGrader(oracle)
    stats = {name: score_stored_compatibility_slate(arm.slate, 0, 15, grader, leaves, complement_leaves)
             for name, arm in result.items()}
    assert stats["Top-K"]["incompat_at_k"] == .1 > stats["R6a-only"]["incompat_at_k"] == 0
    assert stats["Top-K"]["fill_at_k"] == stats["R6a-only"]["fill_at_k"] == 1
    assert stats["R6a-only"]["unknown_at_k"] == .1
    assert stats["R6a+CG"]["incompat_at_k"] == 0 and stats["R6a+CG"]["fill_at_k"] == 1
    key = "recommended_accessory_leaf_coverage_at_k"
    assert stats["R6a+CG"][key] == 3 > stats["R6a-only"][key] == 1
    low = evaluate_r6a_cg_grid(0, [1, 2, 3], [-1, -2, -3], cal, leaves, complement_leaves, train_table)
    assert low["R6a+CG"].slate == (2, 3)
    assert score_stored_compatibility_slate(low["R6a-only"].slate, 0, 3, grader, leaves,
                                            complement_leaves)["fill_at_k"] == .2
    empty = evaluate_r6a_cg_grid(0, [1], [-1], cal, leaves, complement_leaves, train_table)
    assert empty["R6a-only"].slate == empty["R6a+CG"].slate == ()


def test_bridge_times_construction_of_the_mask_separately_in_both_r6a_arms(monkeypatch):
    clock = [0.0]
    calls = []
    mask = compatibility.r6a_excluded_items

    def timed_mask(*args):
        calls.append(clock[0])
        clock[0] += .037
        return mask(*args)

    monkeypatch.setattr(compatibility, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(compatibility, "r6a_excluded_items", timed_mask)
    focal = pd.DataFrame({"user_id": ["a"], "split": "val", "val_role": "calibration",
                          "n_observed": [0], "n_target": [1]})
    cal, _ = fit_bridge_calibration(focal, [[0., 1.]], [[0, 1]])
    arms = evaluate_r6a_cg_grid(0, [1, 2], [1., 0.], cal, {0: "body", 1: "case", 2: "case"},
                                {"body": ["case"]}, {(0, 1): False}, k=1)
    assert calls == pytest.approx([0., .037])
    assert {name: result.latency_ms for name, result in arms.items()} == pytest.approx(
        {"Top-K": 0., "CG-only": 0., "R6a-only": 37., "R6a+CG": 37.})
    assert arms["Top-K"].slate == (1,) and arms["R6a-only"].slate == arms["R6a+CG"].slate == (2,)


def test_did_pairs_users_and_retains_undefined_contrast():
    rows = [
        {"user_id": u, "relation": r, "model": m, "atomic_ref": ref}
        for u, r, m, ref in [("a", "complement", .2, .6), ("a", "substitute", .5, .5),
                             ("b", "complement", .3, .5), ("c", "substitute", .6, .5)]
    ]
    out = relation_difference_in_differences({"main": rows, "missing": rows[:1]}, n_resamples=100, seed=1)
    assert out["main"]["did"] == pytest.approx(-.35)
    assert out["main"]["n_users"] == 3
    assert out["main"]["p_holm"] >= out["main"]["p_value"]
    assert out["missing"]["did"] is out["missing"]["p_holm"] is None


def test_native_h1a_and_accessory_bridge_are_distinct_and_report_their_denominators():
    leaves = {0: "body", 1: "body", 2: "case", 3: "case", 4: "lens"}
    pools = freeze_stage_c_pools(leaves, {"body": {"case", "body"}, "case": {"body"}}, {1: 3, 0: 2, 2: 1}, 2)
    assert pools.native == (1, 0)
    assert pools.accessory(0, leaves) == pools.accessory(1, leaves) == (2, 3)
    assert pools.accessory(4, leaves) == ()
    oracle = CompatibilityOracle(pd.DataFrame([
        {"item_idx": i, "spec__mount": m, "mixed_parent": i == 3}
        for i, m in enumerate((["z"], ["z"], ["z"], ["z"], []))
    ]), frozenset(), frozenset())
    grader = CompatibilityGrader(oracle)
    assert grader.pair_hard_interface_match(0, 2, "complement", leaves)
    assert grader.is_strict_complement(0, 2, "complement", leaves)  # legacy pair API
    assert not grader.is_strict_complement(0, 1, "complement", leaves)
    assert not grader.is_strict_complement(0, 3, "complement", leaves)
    assert not grader.is_strict_complement(0, 4, "complement", leaves)
    assert not grader.is_strict_complement(0, 2, "ambiguous", leaves)
    native = [
        {"model": model, "user_id": user, "pool": "native_next_item", "arm": "Top-K", "relation": relation,
         "strict_complement_leaf": strict, "pair_hard_interface_match": user == "d",
         "target_in_pool": reachable, "ndcg_at_k": score}
        for model, scores in [("sasrec_next", [1, 0, .5]), ("tiger_next", [.5, 0, 1])]
        for (user, relation, strict, reachable), score in zip(
            [("s", "substitute", False, True), ("c", "complement", True, False),
             ("d", "complement", False, True)], scores, strict=True)
    ]
    h1a = report_h1a_native(native, n_resamples=30)
    strata = {r["group"]: r for r in h1a["groups"] if r["model"] == "tiger_next"}
    assert strata["complement"]["n_events"] == 2 and strata["complement"]["target_in_pool_rate"] == .5
    assert strata["strict_complement_leaf"]["n_events"] == 1 and strata["strict_complement_leaf"]["target_in_pool_rate"] == 0
    assert strata["pair_hard_interface_match"]["n_events"] == 1 and strata["pair_hard_interface_match"]["target_in_pool_rate"] == 1
    assert h1a["did_ndcg"]["tiger_next/complement_vs_substitute"]["did"] == pytest.approx(.75)
    assert h1a["did_ndcg"]["tiger_next/strict_complement_leaf_vs_substitute"]["did"] == pytest.approx(.5)
    extra = [dict(row, arm=arm, ndcg_at_k=delta) for row in native if row["relation"] == "substitute"
             for arm, delta in [("R6a-only", .5), ("CG-only", .1), ("R6a+CG", .8)]]
    side = {(r["model"], r["arm"]): r for r in report_substitute_side(native + extra, n_resamples=30)}
    assert side["tiger_next", "R6a-only"]["n_ties"] == 1
    assert side["tiger_next", "CG-only"]["n_losses"] == 1
    assert side["tiger_next", "R6a+CG"]["n_gains"] == 1


def test_sasrec_single_and_batch_score_with_identical_absolute_positions(monkeypatch):
    sas = SASRecNextItemAdapter(8, SASRecConfig(max_len=8, d_model=8, n_heads=2, n_layers=2,
                                               dropout=0.0, epochs=1, batch_size=3))
    lengths, encoded_positions, hooks = [], [], []
    original = sas._encode_histories

    def capture(histories):
        lengths.append([len(h) for h in histories])
        if not hooks:
            hooks.append(sas.model.pos_emb.register_forward_pre_hook(
                lambda _module, args: encoded_positions.append(args[0].tolist())))
        return original(histories)

    monkeypatch.setattr(sas, "_encode_histories", capture)
    assert np.isfinite(sas.fit_next_item_sequences({"u": [0, 2, 4, 7, 1], "v": [2, 1, 3, 5, 6]})).all()
    requests = [make_prediction_request("a", [0], [3, 7, 1]), make_prediction_request("b", [0, 1, 3, 7, 2], [0, 4])]
    together = sas.score_next_item_requests(requests)
    for row, request in zip(together, requests, strict=True):
        single = sas.score_next_item_request(request)
        assert list(row) == list(single)
        np.testing.assert_allclose(list(row.values()), list(single.values()), atol=1e-6, rtol=0)
    hooks[0].remove()
    assert len(lengths) > 3 and encoded_positions == [list(range(8))] * len(lengths)


def test_letter_diversity_anchors_on_selected_codes_and_samples_one_positive(monkeypatch):
    config = LETTERConfig(input_dim=2, latent_dim=2, teacher_dim=2, codebook_size=6, n_clusters=2)
    model = LETTERTokenizer(config).double()
    fixed = torch.tensor([[1., 0.], [.9, .1], [.4, .8], [0., 1.], [-1., 0.], [-.9, .3]], dtype=torch.float64)
    with torch.no_grad():
        for book in model.codebooks:
            book.weight.copy_(fixed)
    labels = torch.tensor([0, 0, 0, 1, 1, 1])
    choices = []

    def draw(weights, size, *, generator):
        assert size == 1
        choices.append(weights.bool().clone())
        return weights.argmax(dim=1, keepdim=True)

    monkeypatch.setattr(torch, "multinomial", draw)
    codes = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 0], [5, 5, 5, 5]])
    got = model.diversity_loss(codes, (labels,) * 4)
    assert len(choices) == 4
    assert [r.nonzero().flatten().tolist() for r in choices[0]] == [[1, 2], [1, 2], [3, 4]]
    v = torch.nn.functional.normalize(fixed, dim=-1)
    manual = []
    for anchor, positive, negatives in [(0, 1, [3, 4, 5]), (0, 1, [3, 4, 5]), (5, 3, [0, 1, 2])]:
        logits = v[anchor] @ v[[positive, *negatives]].T / config.div_temperature
        manual.append(logits.logsumexp(dim=0) - logits[0])
    assert torch.allclose(got, torch.stack(manual).mean())
    assert not torch.isclose(got, model.diversity_loss(codes[-1:], (labels,) * 4))


def test_letter_regularization_selection_excludes_non_tuning_roles(tmp_path):
    data = load_amazon_relational(*inputs(tmp_path / "tuning"))
    tuning = tuple(e for e in data.validation if e.val_role == "tuning")
    seen = []

    def fit(cf, div):
        seen.append((cf, div))
        return cf, div

    def measure(model, events):
        assert events == tuning
        return .5 if model == (1., 0.) else .1

    for bad in (*[e for e in data.validation if e.val_role != "tuning"], data.test[0]):
        with pytest.raises(ValueError, match="val/tuning"):
            select_letter_regularization([*tuning, bad], [(1, 0)], fit, measure)
    assert seen == []
    best, report = select_letter_regularization(tuning, [(0, 1), (1, 0)], fit, measure)
    assert best == (1., 0.) and report[1]["ndcg_at_k"] == .5


def test_tiger_letter_training_and_beam_parity():
    x = np.random.default_rng(36).normal(size=(8, 5)).astype(np.float32)
    seqs = {"u0": list(range(8)), "u1": [5, 6, 4, 0, 2], "u2": [1, 6, 5, 3]}
    common = dict(backbone_config=_tiny(), fit_config=_fit(), tokenizer_fit=_fit())
    quant = dict(input_dim=5, latent_dim=4, codebook_size=4, hidden_dims=(8,))
    tiger = OriginalTIGERRecommender(tokenizer_config=RQVAEConfig(**quant), **common)
    assert np.isfinite(tiger.fit_next_item_sequences(seqs, x)).all()
    assert tiger.tokenizer.reconstruct(x).shape == x.shape
    sas = SASRecNextItemAdapter(8, SASRecConfig(d_model=4, n_heads=2, n_layers=1, max_len=20, epochs=1, batch_size=8))
    assert np.isfinite(sas.fit_next_item_sequences(seqs)).all()
    teacher = sas.frozen_item_embeddings()
    assert not teacher.requires_grad
    snapshot = sas.model.item_emb.weight.detach().clone()
    config = LETTERConfig(**quant, teacher_dim=4, n_clusters=2)
    tokenizer = LETTERTokenizer(config)
    with pytest.raises(ValueError, match="frozen"):
        tokenizer(torch.from_numpy(x), teacher.clone().requires_grad_(True))
    assignments = tokenizer.cluster_codebooks()
    assert all(torch.bincount(labels).tolist() == [2, 2] for labels in assignments)
    out = tokenizer(torch.from_numpy(x), teacher, assignments=assignments)
    encoder = tuple(tokenizer.encoder.parameters())
    books = tuple(tokenizer.codebooks.parameters())
    cf = torch.autograd.grad(out["cf_loss"], (*encoder, *books), retain_graph=True)
    div = torch.autograd.grad(out["diversity_loss"], books)
    assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in (*cf, *div))
    letter = LETTERTIGERRecommender(tokenizer_config=config, **common)
    assert np.isfinite(letter.fit_next_item_sequences(seqs, x, teacher_embeddings=teacher)).all()
    assert torch.equal(sas.model.item_emb.weight.detach(), snapshot)
    assert torch.equal(teacher, snapshot[:-1])
    request = make_prediction_request("u0", [2, 1, 4], [7, 0, 6, 1, 2, 3, 4, 5])
    excluded = r6a_excluded_items(4, request.candidate_pool, {4: "body", 1: "case", 7: "case"},
                                  {"body": {"case"}}, {(4, 1): False, (4, 7): False})
    assert excluded == {1, 7}
    for recommender, length in ((tiger, 4), (letter, 5)):
        paths = recommender.item_sids.values()
        assert len(set(paths)) == 8 and set(map(len, paths)) == {length}
        for mask in (set(), excluded):
            exact = recommender.backbone.exact_score_candidates(request, 5, excluded_items=mask)
            beam = recommender.recommend_next(request, 5, beam_width=8-len(mask), excluded_items=mask)
            assert [i for i, _ in exact] == [i for i, _ in beam]
            np.testing.assert_allclose([s for _, s in exact], [s for _, s in beam], atol=1e-5, rtol=0)
            assert not (set(dict(beam)) & mask)
    assert set(sas.score_next_item_request(request, excluded_items=excluded)) == set(range(8)) - excluded


def test_eos_full_vocab_and_ties_on_variable_length_sid_paths():
    backbone = T5SIDBackbone({3: (1,), 2: (1, 2), 0: (0,), 1: (2, 1, 3)}, _tiny())
    with torch.no_grad():
        for p in backbone.parameters():
            p.zero_()
    request = make_prediction_request("test", [0], [3, 1, 0, 2])
    exact = backbone.exact_score_candidates(request)
    assert [i for i, _ in exact] == [0, 3, 2, 1]
    np.testing.assert_allclose([s for _, s in exact], -np.log(backbone.vocab.size) * np.array([2, 2, 3, 4]),
                               atol=1e-5, rtol=0)
    assert backbone.constrained_beam_search(request, k=9, beam_width=4) == exact
    assert backbone.constrained_beam_search(request, k=9, beam_width=1) == exact[:1]
    assert backbone.exact_score_candidates(request, excluded_items=set(request.candidate_pool)) == []


def _receipt(out):
    receipt = json.loads((out / "receipt.json").read_text())
    assert receipt["status"] == "ok" and receipt["synthetic"]
    assert not list(out.glob(".stage_c_*")) and not list(out.rglob("*.html"))
    return receipt, {key: out / rel for key, rel in receipt["artifacts"].items()}


def _raw_args(files):
    flags = ("--meta-2018", "--reviews-2018", "--meta-2023", "--ratings-2023")
    return [x for flag, file in zip(flags, files, strict=True) for x in (flag, str(file))]


def _cli(argv, *, expected=0, entrypoint="27_stage_c_amazon_relational.py"):
    script = Path(__file__).resolve().parents[1] / "scripts" / entrypoint
    result = subprocess.run([sys.executable, "-B", str(script), *argv], capture_output=True, text=True, check=False)
    assert result.returncode == expected, result.stdout + result.stderr
    return result


def test_eval_bridge_rejects_singleton_batch_before_preflight(tmp_path):
    out = tmp_path / "never_create"
    result = _cli(["--mode", "eval_bridge", "--synthetic", "--out-dir", str(out),
                   "--prepared", str(tmp_path / "missing"), "--batch-size", "1"], expected=2)
    assert "eval_bridge requires --batch-size >= 2" in result.stderr and not out.exists()


def test_registry_and_both_cli_modes(tmp_path):
    assert len(METHOD_REGISTRY) == 20 and len(formal_methods()) == 18
    assert "TIGER-Set" in METHOD_REGISTRY and not (STAGE_C_METHOD_REGISTRY.keys() & METHOD_REGISTRY.keys())
    assert set(STAGE_C_METHOD_REGISTRY) == {"sasrec_next", "tiger_next", "letter_tiger_next"}
    files = inputs(tmp_path / "input", variant_ids=True, camera=True)
    reviews = files[1]
    with gzip.open(reviews, "rt") as src:
        rows = [json.loads(line) for line in src]
    for row in rows:
        if row["reviewerID"] == "u0" and row["unixReviewTime"] == 3:
            row["unixReviewTime"] = 2
        if row["reviewerID"] == "u1" and row["unixReviewTime"] == 10:
            row["asin"] = CABLE  # raw complement edge, but no target structured spec
    with gzip.open(reviews, "wt") as dst:
        dst.writelines(json.dumps(row) + "\n" for row in rows)
    raw = _raw_args(files)
    audit = tmp_path / "audit"
    argv = ["--mode", "audit_join", "--out-dir", str(audit), "--synthetic", "--export-prepared",
            "--department", "Camera & Photo", *raw]
    assert "STAGE_C_AUDIT_JOIN_OK" in _cli(argv).stdout
    rec, audit_files = _receipt(audit)
    assert rec["n_complement_test_events"] == 5 and audit_files["leaf_audit"].is_file()
    assert rec["department"] == "Camera & Photo" and rec["compat_rule_source"] == "train_text_interface"
    oracle_rows = [json.loads(line) for line in (audit_files["prepared"] / "oracle_items.jsonl").read_text().splitlines()]
    assert sum(any(c.startswith("spec__") for c in row) for row in oracle_rows) == 4
    train_record = next(json.loads(line) for line in (audit_files["prepared"] / "train.jsonl").read_text().splitlines()
                        if json.loads(line)["user_id"] == "u0")
    assert train_record["group_sizes"] == [1, 2, 1, 1, 1, 1, 1]
    old = (audit / "receipt.json").read_bytes()
    assert "use --overwrite" in _cli(argv, expected=2).stderr
    assert old == (audit / "receipt.json").read_bytes()
    assert "STAGE_C_AUDIT_JOIN_OK" in _cli([a for a in [*argv, "--overwrite"] if a != "--export-prepared"]).stdout
    assert all(p.exists() for p in audit_files.values())  # earlier receipt still refers to valid files
    _, streamed = _receipt(audit)
    assert json.loads(audit_files["audit"].read_text()) == json.loads(streamed["audit"].read_text())
    bridge = tmp_path / "bridge"
    eval_argv = ["--mode", "eval_bridge", "--synthetic", "--out-dir", str(bridge),
                 "--prepared", str(audit_files["prepared"]), "--k", "3", "--allow-synthetic-unverified"]
    assert "requested department" in _cli([*eval_argv, "--department", "Tools"], expected=2).stderr
    assert "STAGE_C_EVAL_BRIDGE_OK" in _cli(eval_argv).stdout
    rec, artifacts = _receipt(bridge)
    assert rec["stored_slate_contract"] == "passed" and rec["n_stored_slates"] == 240
    assert rec["scientific_gate_verified"] is False
    assert rec["exploratory_only"] and rec["scientific_acceptance"]["passed"] is None
    assert set(rec["scientific_acceptance"]["exploratory_reasons"]) == {
        "audit_not_verified", "accessory_leaves_not_preregistered", "synthetic_run"}
    assert rec["coverage_metric"] == "cross_leaf_cooc_coverage_proxy"
    assert rec["accessory_leaf_source"] == "train_cross_leaf_cooc" and rec["min_train_cooc_count"] == 2
    assert rec["n_users_excluded_timestamp_tie"] == 0 and rec["allow_cross_period_text"] is False
    assert rec["department"] == "Camera & Photo" and rec["compat_rule_source"] == "train_text_interface"
    results = json.loads(artifacts["summary"].read_text())
    assert results["exploratory_only"] == rec["exploratory_only"]
    assert results["scientific_acceptance"] == rec["scientific_acceptance"]
    assert "cross_leaf_cooc_coverage_proxy" in results["summary"][0]
    assert "recommended_accessory_leaf_coverage_at_k" not in results["summary"][0]
    assert len(results["summary"]) == 12 and len(results["substitute_side_native_control"]) == 9
    assert results["department"] == rec["department"] and results["compat_rule_source"] == rec["compat_rule_source"]
    with artifacts["metrics"].open() as stream:
        metrics = list(csv.DictReader(stream))
    for row in results["summary"]:
        times = [float(m["latency_ms"]) for m in metrics if m["pool"] == "accessory_bridge"
                 and (m["model"], m["arm"]) == (row["model"], row["arm"])]
        assert len(times) == 10 and min(times) >= 0
        assert [row["latency_p50_ms"], row["latency_p95_ms"]] == pytest.approx(np.percentile(times, [50, 95]))
    h1a = json.loads(artifacts["h1a"].read_text())
    assert len(h1a["did_ndcg"]) == 4
    for group, count in (("substitute", 4), ("complement", 5), ("other", 1), ("strict_complement_leaf", 5),
                         ("pair_hard_interface_match", 5)):
        assert [r["n_events"] for r in h1a["groups"] if r["group"] == group] == [count] * 3
    assert h1a["relation_definition"] == "section_7_4" and h1a["leaf_strictness"]["source"] == "train_text_interface"
    assert artifacts["summary_csv"].is_file()
    assert "use --overwrite" in _cli(eval_argv, expected=2).stderr
    old_bridge = (bridge / "receipt.json").read_bytes()
    no_bypass = [arg for arg in eval_argv if arg != "--allow-synthetic-unverified"]
    assert "did not pass the scientific gate" in _cli([*no_bypass, "--overwrite"], expected=2).stderr
    assert (bridge / "receipt.json").read_bytes() == old_bridge


def _passed_audit(tmp_path, department=None):
    files = inputs(tmp_path / "admissible", camera=department is not None)
    _, reviews, meta, _ = files
    rows = [json.loads(line) for line in meta.read_text().splitlines()]
    for row in rows:
        parent = row["parent_asin"]
        if parent in {ANCHOR, BODY}:
            row["variants"] = [{"asin": f"{parent}_VAR{v}", "details": {"Lens Mount": "Nikon Z"}} for v in range(2)]
    meta.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with gzip.open(reviews, "rt") as src:
        template = [r for line in src if (r := json.loads(line))["reviewerID"] == "u0"]
    with gzip.open(reviews, "wt") as dst:
        for i in range(2000):
            for row in template:
                dst.write(json.dumps(dict(row, reviewerID=f"test_{i}")) + "\n")
        for j, row in enumerate(template):
            dst.write(json.dumps(dict(row, reviewerID="timestamp_tie",
                                      unixReviewTime=min(j, len(template) - 2))) + "\n")
    audit_out = tmp_path / "audit"
    registered = tmp_path / "registered.json"
    registered.write_text(json.dumps({"body": ["case"], "cable": ["body"]}))
    argv = ["--mode", "audit_join", "--synthetic", "--export-prepared", "--out-dir", str(audit_out),
            "--accessory-leaves-by-anchor-leaf", str(registered), *_raw_args(files)]
    if department is not None:
        argv += ["--department", department]
    _cli(argv)
    passed, artifacts = _receipt(audit_out)
    assert passed["scientific_gate_passed"] is True and passed["department"] == department
    return argv, passed, artifacts["prepared"], audit_out


def test_eval_preflight_rejects_missing_mismatched_and_modified_cohorts(tmp_path):
    argv, passed, prepared, audit_out = _passed_audit(tmp_path)
    assert passed["qualified_anchor_leaves"] == ["body"]
    assert passed["n_users_excluded_timestamp_tie"] == 1
    assert passed["coverage_metric"] == "recommended_accessory_leaf_coverage_at_k"
    assert json.loads((prepared / "cohort.json").read_text())["accessory_leaves_by_anchor_leaf"] == {
        "body": ["case"], "cable": ["body"]}

    out = tmp_path / "eval"
    eval_argv = ["--mode", "eval_bridge", "--synthetic", "--out-dir", str(out), "--prepared", str(prepared),
                 "--pool-size", "1"]
    # A matching receipt passes preflight and reaches the deliberately failing
    # candidate-count check. No need to initialize any real/synthetic model.
    assert "requires at least two candidates" in _cli(eval_argv, expected=2).stderr
    assert "Missing or invalid audit_join receipt" in _cli(
        [*eval_argv, "--audit-receipt", str(tmp_path / "absent.json")], expected=2).stderr
    assert "does not match the prepared cohort" in _cli([*eval_argv, "--interaction-source", "2023"], expected=2).stderr
    assert "does not match the prepared cohort" in _cli([*eval_argv, "--allow-cross-period-text"], expected=2).stderr
    _cli([*argv, "--overwrite"])
    assert "does not match the prepared cohort" in _cli(
        [*eval_argv, "--audit-receipt", str(audit_out / "receipt.json")], expected=2).stderr
    (prepared / "train.jsonl").touch()
    assert "payloads changed since the audit" in _cli(eval_argv, expected=2).stderr
    assert "only for synthetic CPU" in _cli(
        [*eval_argv, "--device", "cuda", "--allow-synthetic-unverified"], expected=2).stderr
    assert not list(out.iterdir())  # only the matched preflight reached directory setup


@pytest.mark.parametrize(("department", "wrong_claim"), [(None, "Camera & Photo"), ("Camera & Photo", None)])
def test_stage_c_and_d_preflight_reject_wrong_receipt_department_without_cli_scope(tmp_path, department, wrong_claim):
    _, passed, prepared, _ = _passed_audit(tmp_path, department)
    cohort = prepared / "cohort.json"
    assert json.loads(cohort.read_text())["department"] == department
    receipt = prepared.parent / "receipt.json"
    assert json.loads(receipt.read_text())["prepared_manifest"] == passed["prepared_manifest"]
    receipt.write_text(json.dumps(dict(passed, department=wrong_claim)))  # prepared files and manifest are unchanged
    for mode, script in (("eval_bridge", "27_stage_c_amazon_relational.py"), ("ladder", "29_stage_d_genrec_and_ladder.py")):
        out = tmp_path / mode
        result = _cli(["--mode", mode, "--synthetic", "--prepared", str(prepared), "--out-dir", str(out)],
                      expected=2, entrypoint=script)
        assert "Audit receipt department does not match the prepared cohort" in result.stderr
        assert not out.exists()


@pytest.mark.parametrize(("case", "bad_text"), [
    ("foreign_mode", None), ("foreign_dataset", None), ("foreign_protocol", None),
    ("duplicate_json", '{"mode":"audit_join","mode":"eval_bridge"}'),
    ("nonfinite_json", '{"x":Infinity}'), ("missing", None), ("symlink", None),
])
def test_overwrite_cannot_touch_foreign_or_nonregular_receipt(tmp_path, case, bad_text):
    # Ownership must be checked under lock, even with parseable foreign JSON.
    out = tmp_path / "other_artifacts"
    out.mkdir()
    foreign = out / "sentinel"
    foreign.write_text("leave untouched")
    path = out / "receipt.json"
    identity = dict(dataset="amazon_relational", protocol="stage_c_amazon_relational/v4",
                    mode="audit_join", interaction_source="2018", synthetic=True, status="ok")
    if case.startswith("foreign_"):
        identity[case.removeprefix("foreign_")] = "foreign_stage"
    if case == "symlink":
        owned = tmp_path / "other.json"
        owned.write_text(json.dumps(identity))
        path.symlink_to(owned)
    elif case != "missing":
        path.write_text(bad_text if bad_text is not None else json.dumps(identity))
    before = {p.name: (p.lstat().st_ino, p.read_bytes()) for p in out.iterdir()}
    argv = ["--mode", "audit_join", "--synthetic", "--out-dir", str(out), "--overwrite",
            *_raw_args([tmp_path / "unreadable"] * 4)]
    assert "Refusing overwrite" in _cli(argv, expected=2).stderr
    assert before == {p.name: (p.lstat().st_ino, p.read_bytes()) for p in out.iterdir()}
