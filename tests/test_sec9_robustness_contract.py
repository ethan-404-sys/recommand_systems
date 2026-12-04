"""Offline Table 11 contracts: real parquet, pools, calibration, metrics and receipts."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("sec9", ROOT / "scripts/13_run_sec9_robustness.py")
sec9 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sec9)

from slate_basket.calibration.isotonic import raw_hit_probabilities
from slate_basket.data.statistics import build_training_statistics, save_training_statistics
from slate_basket.evaluation.metrics import recall_at_k
from slate_basket.models.l1_independent.bct import BCTRecommender
from slate_basket.models.l3_rerank.coverage_greedy import coverage_greedy_select
from slate_basket.models.l4_generative.ar_gen import ARGenRecommender
from slate_basket.models.l5_llm import llm_sid_gen, semantic_ids

N_ITEMS = 520
OBS = [0, 518, 519]
ITEM_NAMES = [f"Private Product Title {i:04d}" for i in range(N_ITEMS)]


class FakeBCT:
    seed, n_items = 13, N_ITEMS

    def __init__(self):
        self.retrieval = []
        self.scoring = []

    @staticmethod
    def logits(pool):
        return 0.1 - np.asarray(pool) / 10000

    def score_batch_candidates(self, h, o, p):
        self.scoring.extend((dict(history), list(obs), list(pool)) for history, obs, pool in zip(h, o, p, strict=True))
        return np.asarray([self.logits(pool) for pool in p])

    def topk_catalog_batch(self, h, o, top_n):
        self.retrieval.append(top_n)
        ids = [[i for i in range(N_ITEMS - 1, -1, -1) if i not in obs][:top_n] for obs in o]
        width = len(ids[0])
        return np.asarray(ids), np.broadcast_to(np.arange(width, 0, -1), (len(ids), width))


class FakeAR:
    seed, n_items = 13, N_ITEMS

    def generate_slates_batch(self, histories, observed, pools, *, k, beam_width):
        assert k == 10 and beam_width == 1
        assert all(set(o).isdisjoint(p) for o, p in zip(observed, pools, strict=True))
        return [list(p[3:3 + k]) for p in pools], [0.0] * len(pools)


@pytest.fixture
def fixture_repo(tmp_path, monkeypatch):
    monkeypatch.setattr(sec9, "ROOT", tmp_path)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    bct = FakeBCT()
    monkeypatch.setattr(BCTRecommender, "load", lambda path, device: bct)
    monkeypatch.setattr(ARGenRecommender, "load", lambda path, device: FakeAR())
    items = pd.DataFrame({"item_idx": range(N_ITEMS), "category_id": range(N_ITEMS),
                          "product_name": ITEM_NAMES, "coarse_category_id": np.arange(N_ITEMS) // 20})
    users = pd.DataFrame({"user_id": ["u0", "u1", "u2"], "val_role": ["calibration", "tuning", "selection"]})
    masks, orders, pools = [], [], []
    for i, user in enumerate(users["user_id"]):
        for split, basket in (("train", [1, 4, 5, 6]), ("val", [*OBS, 1, 2, 7]), ("test", [*OBS, 1, 12, 30, 517])):
            key = {"split": split, "user_id": user, "order_id": f"{user}-{split}"}
            orders.append(dict(key, items=basket, n_items=len(basket)))
            if split == "train":
                continue
            target = [1, 12, 30] if split == "test" else [1, 2, 7]
            masks.append(dict(key, mask_id=sec9.MAIN, observed_items=OBS, target_items=target, n_observed=3, n_target=3))
            pools.append(dict(key, mask_id=sec9.MAIN, pool_id="main_N200", candidate_pool=list(range(1, 201))))
            if split != "test":
                continue
            for j, mask in enumerate((*sec9.EXTRA_IDS, sec9.SEQ)):
                hidden = [1, 12, 30] if i == 0 else ([0, 30, 517] if i == 2 or j == 1 else [1, 12, 30])
                obs = OBS if 0 not in hidden else [1, 518, 519]
                masks.append(dict(key, mask_id=mask, observed_items=obs, target_items=hidden, n_observed=3, n_target=3))
            # The shared pool has only one of the nine extra-mask keys.
            if i == 0:
                pools.append(dict(key, mask_id=sec9.EXTRA_IDS[0], pool_id="main_N200", candidate_pool=list(range(1, 201))))
    orders, masks, pools = (pd.DataFrame(frame) for frame in (orders, masks, pools))
    for dataset in ("instacart", "complete_journey", "online_retail_ii"):
        proc = tmp_path / "data/processed" / dataset
        proc.mkdir(parents=True)
        for name, frame in (("orders", orders), ("masks", masks), ("items", items), ("users", users)):
            frame.to_parquet(proc / f"{name}.parquet", index=False)
        save_training_statistics(build_training_statistics(orders, N_ITEMS), proc)
        path = sec9.input_pool_path(dataset)
        path.parent.mkdir(parents=True)
        pools.to_parquet(path, index=False)
        base = sec9.base_slate_path(sec9.parse_args([]), dataset)
        base.parent.mkdir(parents=True)
        focal = masks.loc[masks["mask_id"].eq(sec9.MAIN) & masks["split"].eq("test"), sec9.KEYS]
        rows = [
            focal.assign(method=method, level=sec9.LEVELS[method], checkpoint="synthetic",
                         dataset=dataset, seed=13, pool_id="main_N200", k=20, latency_ms=0.0, forward_passes=1,
                         slate=[list(range(start, start + 20)) for _ in range(len(focal))])
            for method, start in ((sec9.BCT, 1), (sec9.CG, 10), (sec9.AR, 2), (sec9.L5, 6))
        ]
        pd.concat(rows[:3], ignore_index=True).to_parquet(base, index=False)
        rows[-1].to_parquet(base.with_name("l5.parquet"), index=False)

    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "slate_config.json").write_text(json.dumps(
        {"config": {"seed": 13, "use_item_text": True, "model_path": "synthetic-backbone"}}
    ))
    (adapter / "l5_training.json").write_text(json.dumps(
        {"config": {"seed": 13}, "val_role": "tuning", "model_path": "synthetic-backbone"}
    ))
    names = {i: f"Private Category {i:04d}" for i in range(N_ITEMS)}
    monkeypatch.setattr(sec9.l5_stage(), "load_category_names", lambda *unused: names)
    monkeypatch.setattr(semantic_ids, "load_semantic_ids", lambda path: ({i: (0, 0, 0, i) for i in range(N_ITEMS)}, {}))
    captured = {"anon": [], "real": []}

    def load_stub(cls, path, items, sids, *, category_names, model_path, device):
        return cls(items, sids, category_names=category_names)

    def infer_stub(self, histories, observed, pools, bct_scores, k):
        anon = self.titles[0] == "Item_0"
        if anon:
            assert self.categories[0] == "Category_0"
        prompts = [self.format_prompt(h, o, k) for h, o in zip(histories, observed, strict=True)]
        captured["anon" if anon else "real"].extend(prompts)
        slates = [list(p[:k] if anon else p[5:5 + k]) for p in pools]
        return slates, [{"fallback_slots": 0, "constrained_generated_count": k}] * len(pools)

    monkeypatch.setattr(llm_sid_gen.LLMSIDGenRecommender, "load", classmethod(load_stub))
    monkeypatch.setattr(llm_sid_gen.LLMSIDGenRecommender, "generate_slates_batch", infer_stub)
    args = sec9.parse_args(["--run-tag", "offline", "--cj-sft-checkpoint", str(adapter)])
    return args, bct, items, masks, captured


def test_setting_registry_matches_preregistered_concrete_settings():
    path = ROOT / "configs/experiments/section8_9_value_robustness.yaml"
    spec = yaml.safe_load(path.read_text())["robustness"]
    assert list(sec9.SETTINGS) == spec["settings"][:-2]
    assert list(sec9.METHODS) == spec["selected_methods"]


def test_calibration_only_uses_maskable_role_users(fixture_repo):
    proc = sec9.ROOT / "data/processed/instacart"
    users = pd.read_parquet(proc / "users.parquet")
    users.loc[len(users)] = ["unmaskable-validation-basket", "calibration"]
    assert sec9.calibration_cohort(proc, users)["user_id"].tolist() == ["u0"]


def test_extra_masks_cluster_before_bootstrap_and_reuse_partial_pool(fixture_repo):
    args, _, _, masks, _ = fixture_repo
    sec9.run_setting(args, sec9.EXTRA, "cpu")
    r = sec9.read_receipt(args, sec9.EXTRA)
    assert r["masks"] == list(sec9.EXTRA_IDS)
    assert r["n_masked_orders"] == 9 and r["n_users"] == 3 and r["reused_test_pools"] == 1
    assert r["calibration"]["n_orders"] == 1
    frozen = pd.read_parquet(r["pool_path"])
    assert len(frozen) == 9 and "target_items" not in frozen
    prior = frozen.loc[frozen["mask_id"].eq(sec9.EXTRA_IDS[0]) & frozen["user_id"].eq("u0")]
    assert list(prior.iloc[0]["candidate_pool"]) == list(range(1, 201))
    rows = pd.read_parquet(r["sources"]["evaluated_slates"]).merge(masks, on=sec9.KEYS, validate="many_to_one")
    rows["recall"] = [recall_at_k(s, set(t), sec9.K) for s, t in zip(rows["slate"], rows["target_items"], strict=True)]
    wide = rows.pivot(index=["user_id", "mask_id"], columns="method", values="recall")
    paired = wide[sec9.CG] - wide[sec9.BCT]
    indices = np.random.default_rng(sec9.BOOT_SEED).integers(0, 3, (2000, 3), dtype=np.int32)
    user = paired.groupby(level="user_id").mean().to_numpy()
    actual = r["contrasts"][f"{sec9.CG} - {sec9.BCT}"]["Recall@10"]
    lo, hi = np.quantile(user[indices].mean(axis=1), [0.025, 0.975])
    assert actual == pytest.approx(dict(estimate=user.mean(), ci_low=lo, ci_high=hi))
    # Independent-row resampling does not reproduce the user-clustered uncertainty.
    flat = paired.to_numpy()
    i = np.random.default_rng(sec9.BOOT_SEED).integers(0, 9, (2000, 9), dtype=np.int32)
    assert not np.allclose(np.quantile(flat[i].mean(axis=1), [0.025, 0.975]), [lo, hi])


@pytest.mark.parametrize("setting,size,needs_bct", [(sec9.NO_BCT, 200, False), (sec9.N500, 500, True)])
def test_frozen_pool_variants_and_calibration_history(fixture_repo, setting, size, needs_bct):
    args, bct, _, masks, _ = fixture_repo
    sec9.run_setting(args, setting, "cpu")
    r = sec9.read_receipt(args, setting)
    path = Path(r["pool_path"])
    assert path.name == ("pools_main_N500.parquet" if needs_bct else "pools_no_bct_N200.parquet")
    assert bct.retrieval == ([size + 50] if needs_bct else [])
    assert ("bct_score" in r["retriever_components"]) is needs_bct
    assert r["pool_path"] == r["calibration_pool_path"]
    assert r["calibration"]["n_samples"] == size
    pools = pd.read_parquet(path).merge(masks, on=sec9.KEYS, validate="one_to_one")
    assert len(pools) == 4 and pools.loc[pools["split"].eq("val"), "user_id"].tolist() == ["u0"]
    for row in pools.itertuples(index=False):
        assert len(set(row.candidate_pool)) == size
        assert set(row.candidate_pool).isdisjoint(row.observed_items)
    # First scored order was val: the item 7 (val-only) and 517 (test-only) are absent.
    assert 7 not in bct.scoring[0][0] and 517 not in bct.scoring[0][0]
    assert all(7 in h and 517 not in h for h, _, _ in bct.scoring[1:])


def test_department_taxonomy_changes_selection_and_scoring(fixture_repo):
    args, bct, items, _, _ = fixture_repo
    sec9.run_setting(args, sec9.DEPARTMENT, "cpu")
    r = sec9.read_receipt(args, sec9.DEPARTMENT)
    assert (r["taxonomy"], r["category_column"]) == ("department", "coarse_category_id")
    assert r["metrics"][sec9.BCT]["Recall@10"]["estimate"] == pytest.approx(1 / 3)
    assert r["metrics"][sec9.BCT]["CatCov@10"]["estimate"] == pytest.approx(1 / 2)
    coarse = dict(zip(items["item_idx"], items["coarse_category_id"], strict=True))
    fine = dict(zip(items["item_idx"], items["category_id"], strict=True))
    proc = sec9.ROOT / "data/processed/instacart"
    users = pd.read_parquet(proc / "users.parquet")
    focal, _, _ = sec9.test_cohort(proc, users, sec9.DEPARTMENT, 0)
    cal = sec9.calibration_cohort(proc, users)
    cal_rows = sec9.read_pools(sec9.input_pool_path("instacart"), cal, "main_N200")
    calibrator, _ = sec9.fit_calibration(cal_rows, sec9.histories_for(proc, focal, cal), bct)
    pool = np.arange(1, 201)
    prob = calibrator.transform(raw_hit_probabilities(bct.logits(pool), calibrator.get_expected_m(3)))
    coarse_slate = coverage_greedy_select(pool, prob, [coarse[i] for i in pool], k=10)
    fine_slate = coverage_greedy_select(pool, prob, [fine[i] for i in pool], k=10)
    assert coarse_slate != fine_slate
    rows = pd.read_parquet(r["sources"]["evaluated_slates"])
    assert all(list(s) == coarse_slate for s in rows.loc[rows["method"].eq(sec9.CG), "slate"])


def test_uncalibrated_uses_sigmoid_and_keeps_paired_calibrated_control(fixture_repo, monkeypatch):
    args, bct, items, _, _ = fixture_repo
    # Make the probability choice observable: under sigmoid a new category
    # beats a second high-logit item, whereas Appendix B keeps the latter.
    items["category_id"] = np.maximum(0, (np.arange(N_ITEMS) - 1) // 10)
    items.to_parquet(sec9.ROOT / "data/processed/instacart/items.parquet", index=False)
    monkeypatch.setattr(bct, "logits", lambda pool: np.where(np.asarray(pool) <= 10, 0.1, -0.1))
    sec9.run_setting(args, sec9.RAW, "cpu")
    r = sec9.read_receipt(args, sec9.RAW)
    assert r["coverage_probability"] == "raw_bct_sigmoid" and r["calibration"] is None
    assert r["contrasts"][f"{sec9.CG} - {sec9.CG_CAL}"]
    rows = pd.read_parquet(r["sources"]["evaluated_slates"])
    pool = np.arange(1, 201)
    cats = items.set_index("item_idx")["category_id"]
    expected = coverage_greedy_select(pool, expit(bct.logits(pool)), cats[pool].to_numpy(), k=10)
    assert all(list(s) == expected for s in rows.loc[rows["method"].eq(sec9.CG), "slate"])
    assert all(list(s) == list(range(10, 20)) for s in rows.loc[rows["method"].eq(sec9.CG_CAL), "slate"])
    # Distinct decision from Appendix B raw conversion, even without isotonic.
    assert expected != coverage_greedy_select(
        pool, raw_hit_probabilities(bct.logits(pool), expected_m=3), cats[pool].to_numpy(), k=10,
    )


def test_complete_journey_prompt_only_ablation(fixture_repo):
    args, _, _, _, captured = fixture_repo
    sec9.run_setting(args, sec9.ANON, "cpu")
    r = sec9.read_receipt(args, sec9.ANON)
    assert r["anonymization"]["verified_identical_stored_prefixes"] == list(sec9.METHODS[:3])
    assert r["anonymization"]["frozen_sid_mapping_and_adapter"]
    assert r["contrasts"][f"{sec9.L5} - {sec9.L5_REAL}"]
    assert len(captured["anon"]) == len(captured["real"]) == 3
    assert all("Item_0" in s and "Private Product" not in s and "Private Category" not in s
               and "<s0_0><s1_0><s2_0><s3_0>" in s for s in captured["anon"])
    assert all("Private Product Title 0000" in s for s in captured["real"])
    assert all("Item_30" not in s and "Item_517" not in s for s in captured["anon"])  # unseen focal items
    args.run_tag = "leaky"
    training = args.cj_sft_checkpoint / "l5_training.json"
    modified = json.loads(training.read_text())
    training.write_text(json.dumps(dict(modified, val_role="selection")))
    with pytest.raises(ValueError, match="tuning-only"):
        sec9.run_setting(args, sec9.ANON, "cpu")
    assert not sec9.receipt_path(args, sec9.ANON).exists()


def test_all_receipts_assembly_and_read_only_validation(fixture_repo, monkeypatch, capsys):
    args, _, _, _, _ = fixture_repo
    args.ic_l5_slates = sec9.base_slate_path(args, "instacart").with_name("l5.parquet")
    args.ic_sft_checkpoint = args.cj_sft_checkpoint
    args.or_l5_slates = sec9.base_slate_path(args, "online_retail_ii").with_name("l5.parquet")
    with pytest.raises(FileNotFoundError):
        sec9.main(["--verify-only", "--settings", sec9.IC_MAIN, "--run-tag", args.run_tag])
    for setting in sec9.SETTINGS:
        sec9.run_setting(args, setting, "cpu")
    assert not sec9.slate_path(args, "instacart", sec9.IC_MAIN).exists()
    opts = ["--run-tag", args.run_tag]
    sec9.main(["--verify-only", *opts])
    assert "Appendix C.1 PASS; receipt valid" in capsys.readouterr().out
    with pytest.raises(ValueError, match="different job"):
        sec9.main(["--verify-only", "--expected-job-id", "42", "--settings", sec9.IC_MAIN, *opts])
    monkeypatch.setenv("SLURM_JOB_ID", "42")
    sec9.main(["--assemble-table11", *opts])
    directory = sec9.ROOT / "outputs/tables"
    table = directory / "table11_robustness.csv"
    summary = directory / "table11_robustness_summary.json"
    r = json.loads(summary.read_text())
    assert r["n_settings"] == 10 and set(r["settings"]) == set(sec9.SETTINGS)
    assert sec9.IC_MAIN not in r["missing_llm_settings"] and sec9.OR_RECALL not in r["missing_llm_settings"]
    assert all(sec9.L5 in r["settings"][s]["metrics"] for s in sec9.NEW_POOLS)
    df = pd.read_csv(table)
    assert set(df["kind"]) == {"method", "contrast"}
    assert set(df.loc[df["setting"].eq(sec9.OR_RECALL), "taxonomy"]) == {"pseudo_category"}
    before = (table.read_bytes(), summary.read_bytes())
    sec9.main(["--assemble-table11", "--verify-only", *opts])
    assert (table.read_bytes(), summary.read_bytes()) == before
    with pytest.raises(FileExistsError):
        sec9.main(["--assemble-table11", *opts])
    monkeypatch.delenv("SLURM_JOB_ID")
    receipt = sec9.receipt_path(args, sec9.NO_BCT)
    text = json.loads(receipt.read_text())
    text["appendix_c1"][sec9.BCT]["pool_violations"] = 1
    receipt.write_text(json.dumps(text))
    with pytest.raises(ValueError, match="invalid Appendix C.1"):
        sec9.main(["--verify-only", "--settings", sec9.NO_BCT, *opts])


def test_pilot_cap_and_pool_diagnostic_fail_closed(fixture_repo):
    args, _, _, _, _ = fixture_repo
    args.max_test_orders = 2
    sec9.run_setting(args, sec9.IC_MAIN, "cpu")
    r = sec9.read_receipt(args, sec9.IC_MAIN)
    assert (r["n_users"], r["n_eligible_test_orders"]) == (2, 3)
    args.run_tag = "invalid"
    path = sec9.base_slate_path(args, "instacart")
    rows = pd.read_parquet(path)
    rows["slate"] = [[0] + list(s[1:]) for s in rows["slate"]]
    rows.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="Appendix C.1 failed"):
        sec9.run_setting(args, sec9.IC_MAIN, "cpu")
    assert not sec9.receipt_path(args, sec9.IC_MAIN).exists()
