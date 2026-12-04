"""Stage B1 contract tests; no checkpoints, GPU, or scheduler needed."""

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from slate_basket.data.masking import build_masks_table, build_nested_observed_masks, mask_single_order
from slate_basket.data.statistics import build_training_statistics, build_user_item_history
from slate_basket.evaluation.metrics import ndcg_at_k
from slate_basket.models.l4_generative.tiger_set import TIGERSetConfig, TIGERSetRecommender
from slate_basket.models.l5_llm.llm_cat_item import _basket_examples
from slate_basket.models.l5_llm import llm_sid_gen as sid_module
from slate_basket.models.l5_llm.llm_sid_gen import LLMSIDGenConfig, LLMSIDGenRecommender


@pytest.fixture(scope="module")
def sweep():
    path = Path(__file__).resolve().parents[1] / "scripts/24_stage_b_pool_and_obs_sweep.py"
    spec = importlib.util.spec_from_file_location("test_stage_b1_script", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_decoupled_training_cli(sweep):
    default = sweep.parse_args([])
    assert (default.tiger_train_samples, default.tiger_epochs) == (0, 12)
    assert (default.sid_train_samples, default.sid_epochs, default.sid_align_epochs) == (80000, 3, 2)
    assert default.variable_mask_range == "1..3"
    args = sweep.parse_args(["--obs-mode", "retrain_variable", "--tiger-train-samples", "31",
                             "--sid-epochs", "4", "--variable-mask-range", "1..B-1"])
    assert (args.study, args.tiger_train_samples, args.tiger_epochs) == ("observed", 31, 12)
    assert (args.sid_train_samples, args.sid_epochs, args.sid_align_epochs) == (80000, 4, 2)
    args = sweep.parse_args(["--tiger-epochs", "2", "--sid-train-samples", "17", "--sid-align-epochs", "1"])
    assert (args.tiger_train_samples, args.tiger_epochs) == (0, 2)
    assert (args.sid_train_samples, args.sid_epochs, args.sid_align_epochs) == (17, 3, 1)
    for flag, value in (("--tiger-train-samples", "-1"), ("--sid-train-samples", "-1"), ("--tiger-epochs", "0"),
                        ("--sid-epochs", "0"), ("--sid-align-epochs", "0"), ("--variable-mask-range", "1..4"),
                        ("--train-samples", "5"), ("--epochs", "6")):
        with pytest.raises(SystemExit):
            sweep.parse_args([flag, value])


def test_tiger_tuning_data_keeps_mask_order_and_matches_integer_and_string_ids(sweep):
    train = pd.DataFrame({"split": ["train"] * 3, "user_id": np.array([2, 10, 3], dtype="int64"),
                          "items": [[1], [2, 3], [4]]})
    masks = pd.DataFrame({"user_id": np.array([10, 3, 2], dtype="int64"), "observed_items": [[5], [6], [7]],
                          "target_items": [[8], [9], [11]]})
    tuning = pd.DataFrame({"user_id": np.array([2, 10], dtype="int64")})
    raw = sweep.tiger_tuning_data(train, masks, tuning)
    string = sweep.tiger_tuning_data(*(frame.assign(user_id=frame.user_id.astype(str))
                                       for frame in (train, masks, tuning)))
    assert raw == string == ([{2: 1, 3: 1}, {1: 1}], [[5], [7]], [[8], [11]])


def test_hm_processed_categories_and_bct_free_pool_sweep(sweep, tmp_path, monkeypatch):
    args = sweep.parse_args(["--dataset", "hm_fashion", "--pool-tag", "nobct_N200"])
    monkeypatch.setattr(sweep, "ROOT", tmp_path)
    source = tmp_path / "data/processed/hm_fashion/category_names.parquet"
    source.parent.mkdir(parents=True)
    pd.DataFrame({"category_id": [3], "category_name": ["Tops"]}).to_parquet(source, index=False)
    assert sweep.category_names(args, pd.DataFrame({"category_id": [3]})) == {3: "Tops"}
    assert sweep.run_name(args) != sweep.run_name(sweep.parse_args(["--dataset", "hm_fashion"]))
    sample = pd.DataFrame({"split": ["train"], "items": [[0, 1]], "n_items": [2]})
    stats = build_training_statistics(sample, n_items=501)
    rows = pd.DataFrame({"split": ["test"], "user_id": [7], "observed_items": [[0]]})
    retriever = sweep.Retriever(None, stats, {"test": {7: {1: 1}}}, 1)
    scored = {}
    for panel in sweep.pool_panels(args, rows, rows, retriever):
        assert not {sweep.BCT, sweep.CG}.intersection(panel.methods)
        pool = panel.test["candidate_pool"].iloc[0]
        assert len(pool) == len(set(pool)) == panel.n and 0 not in pool
        scored[panel.name] = pd.DataFrame([dict(user_id=7, order_id=1, method=m, **dict.fromkeys(sweep.METRICS, 0.5))
                                           for m in panel.methods])
    contrasts = sweep.contrasts(scored, n_resamples=10)
    assert set(contrasts.design) == {"fresh_size", "prefix_size", "fresh_vs_prefix"}


def test_nested_masks_and_fixed_observed():
    basket = [9, 5, 6, 3, 2]
    orders = pd.DataFrame([
        ("test", "u", "a", basket), ("test", "u", "b", basket[::-1]),
        ("test", "v", "c", basket[:3]),
    ], columns=["split", "user_id", "order_id", "items"])
    masks = build_nested_observed_masks(orders)
    assert len(masks) == 6
    pd.testing.assert_frame_equal(masks, build_nested_observed_masks(orders.iloc[::-1])
                                  .sort_values(["order_id", "n_observed"]).reset_index(drop=True))
    for _, group in masks.groupby("order_id"):
        assert group["n_observed"].tolist() == [1, 2, 3]
        one, two, three = group["observed_items"]
        assert one == two[:1] == three[:1]
        assert two == three[:2]
        assert set(one) < set(two) < set(three)
        for count, obs, target, common in group[
            ["n_observed", "observed_items", "target_items", "common_target_items"]
        ].itertuples(index=False, name=None):
            assert len(obs) == count
            assert set(obs).isdisjoint(target)
            assert set(target) == set(basket) - set(obs)
            assert set(common) == set(basket) - set(three)
    picks = [mask_single_order(basket, "fixed_observed", 42, observed_count=c) for c in (1, 2, 3)]
    assert [len(x[0]) for x in picks] == [1, 2, 3]
    assert set(picks[0][0]) < set(picks[1][0]) < set(picks[2][0])
    with pytest.raises(ValueError, match="count < basket"):
        mask_single_order(basket, "fixed_observed", 42, observed_count=len(basket))


def test_tiger_mask_opt_in_and_legacy_rng(monkeypatch):
    cfg = TIGERSetConfig(d_model=8, n_heads=2, n_layers=1, sid_dim=4, epochs=1,
                         batch_size=64, history_loss_weight=0)
    assert TIGERSetConfig().variable_mask_train is False
    basket = list(range(6))
    train = [({0: 1}, basket)] * 64
    sid_map = {i: (0, 0, 0, i) for i in basket}
    output = []
    for variable in (False, True):
        rec = TIGERSetRecommender(len(basket), sid_map, replace(cfg, variable_mask_train=variable), "cpu")
        observed = []

        def capture(histories, obs, prefix, positive, sampled):
            observed.extend(obs)
            return next(rec.model.parameters()).square().mean()

        monkeypatch.setattr(rec, "_prefix_loss", capture)
        rec.fit(train)
        output.append(observed)
    rng = np.random.default_rng(13)
    order = rng.permutation(len(train))
    expected = []
    for _ in order:
        shuffled = rng.permutation(basket).tolist()
        rng.integers(3)  # baseline teacher-forced position draw
        expected.append(shuffled[3:])
    assert output[0] == expected
    assert {len(x) for x in output[1]} == set(range(1, len(basket)))


@pytest.mark.parametrize("mask_range, upper", [("1..3", 3), ("1..B-1", 6)])
def test_stage_b_tiger_matches_epoch_examples_and_initialization(sweep, monkeypatch, mask_range, upper):
    cfg = TIGERSetConfig(d_model=8, n_heads=2, n_layers=1, sid_dim=4, epochs=2,
                         batch_size=16, max_train_samples_per_epoch=48, history_loss_weight=0)
    basket = list(range(7))
    train = [({0: i + 1}, basket) for i in range(64)]
    tuning = ([{0: 1}], [[0]], [[1, 2]])
    arms = []
    for variable in (False, True):
        rec = TIGERSetRecommender(len(basket), {i: (0, 0, 0, i) for i in basket},
                                 replace(cfg, variable_mask_train=variable), "cpu")
        observed, rows, initial, eval_inputs = [], [], [], []

        def capture(histories, obs, prefix, positive, sampled):
            p = next(rec.model.parameters())
            if not initial:
                initial.append(p.detach().clone())
            rows.extend(h[0, 1] for h in histories)
            for o, pre, pos in zip(obs, prefix, positive, strict=True):
                assert len(o) >= 1 and pos not in o and set(pre).isdisjoint(o)
            observed.extend(obs)
            return p.square().mean()

        def tuning_loss(histories, obs, targets):
            eval_inputs.append((histories[0].tolist(), obs, targets))
            return 1.0

        monkeypatch.setattr(rec, "_prefix_loss", capture)
        monkeypatch.setattr(rec, "_tuning_loss", tuning_loss)
        if variable:
            sweep.fit_tiger_variable(rec, train, tuning, mask_range)
        else:
            rec.fit(train, tuning, sweep.SEED, val_role="tuning")
        assert len(rows) == 96 and len(set(rows[:48])) == len(set(rows[48:])) == 48
        arms.append((rows, initial[0], eval_inputs, {len(x) for x in observed}))
    assert arms[0][0] == arms[1][0] and arms[0][2] == arms[1][2]
    torch.testing.assert_close(arms[0][1], arms[1][1])
    assert arms[0][3] == {4} and arms[1][3] == set(range(1, upper + 1))


def test_sid_training_masks_preserve_default_and_tuning(monkeypatch):
    cfg = LLMSIDGenConfig()
    assert cfg.variable_mask_train is False
    basket = list(range(7))
    orders = pd.DataFrame([("u", i, basket, "train", f"t{i}") for i in range(64)]
                          + [("u", 64, basket, "val", "val"), ("v", 64, basket, "val", "not-tune")],
                          columns=["user_id", "order_seq", "items", "split", "order_id"])
    users = pd.DataFrame({"user_id": ["u", "v"], "val_role": ["tuning", "selection"]})
    masks = build_masks_table(orders, has_add_to_cart_order=False)
    expected, val = _basket_examples(orders, masks, users, cfg, cfg.sft_examples)
    rec = object.__new__(LLMSIDGenRecommender)
    rec.config = cfg
    monkeypatch.setattr(rec, "format_prompt", lambda h, o, k: (h, o))
    monkeypatch.setattr(rec, "format_target", lambda t: t)
    train_off, val_off = rec.build_sft_examples(orders, masks, users)
    assert train_off == [((h, o), t) for h, o, t in expected]
    assert val_off == [((h, o), t) for h, o, t in val]
    rec.config = replace(cfg, variable_mask_train=True)
    train_on, val_on = rec.build_sft_examples(orders, masks, users)
    assert val_on == val_off and len(train_on) == len(train_off)
    assert {len(o) for (_, o), _ in train_on} == set(range(1, len(basket)))
    for ((history, obs), target), ((base_history, _), _) in zip(train_on, train_off, strict=True):
        assert history == base_history
        assert set(obs).isdisjoint(target)
        assert set(obs) | set(target) == set(basket)
    rec.config = replace(rec.config, variable_mask_range="1..3")
    capped, val_capped = rec.build_sft_examples(orders, masks, users)
    assert val_capped == val_off
    assert {len(obs) for (_, obs), _ in capped} == {1, 2, 3}
    for size in (2, 3):
        examples = [({}, [0], list(range(1, size)))] * 24
        assert {len(o) for _, o, _ in sid_module._variable_sft_masks(examples, 13, "1..3")} == set(range(1, size))


@pytest.mark.parametrize("best_tuning", [False, True])
def test_sid_opt_in_restores_best_tuning_weights(monkeypatch, best_tuning):
    events, epochs = [], []
    rec = object.__new__(LLMSIDGenRecommender)
    rec.config = LLMSIDGenConfig(use_alignment_stage=False, device="cpu", bf16=False, epochs=4)
    rec.model = torch.nn.Linear(2, 1)
    rec.model.bias.requires_grad_(False)
    rec.model.config = SimpleNamespace(tie_word_embeddings=True, use_cache=True)
    frozen_bias = rec.model.bias.detach().clone()
    rec.tokenizer = SimpleNamespace(pad_token_id=0)
    train, tuning = ["train only"], ["tuning only"]
    monkeypatch.setattr(rec, "build_sft_examples", lambda *a: (train, tuning))
    monkeypatch.setattr(rec, "_prepare_vocabulary", lambda: events.append("prepare") or [7])
    monkeypatch.setattr(sid_module, "_adapter", lambda model, *a, **kw: model)
    monkeypatch.setattr(sid_module, "_make_dataset", lambda tokenizer, rows, *a: rows)

    class Trainer:
        def __init__(self, *, model, train_dataset, eval_dataset, callbacks, args, data_collator):
            assert train_dataset is train and eval_dataset is tuning
            assert args.eval_strategy == "epoch" and args.save_strategy == "no" and args.num_train_epochs == 4
            assert args.seed == 13 and args.lr_scheduler_type == "cosine"
            self.model, (self.callback,) = model, callbacks

        def train(self):
            assert not self.model.config.use_cache
            for epoch, loss in enumerate([3.0, 1.0, 1.0, 0.1], 1):
                epochs.append(epoch)
                with torch.no_grad():
                    self.model.weight.fill_(epoch)
                control = self.callback.on_evaluate(None, SimpleNamespace(epoch=epoch),
                                                    SimpleNamespace(should_training_stop=False),
                                                    {"eval_loss": loss}, self.model)
                if control.should_training_stop:
                    break

    fake = SimpleNamespace(Trainer=Trainer, TrainerCallback=object, TrainingArguments=SimpleNamespace,
                           set_seed=lambda seed: events.append(seed))
    monkeypatch.setitem(sys.modules, "transformers", fake)

    def legacy(model, tokenizer, cfg, train_ds, tune_ds):
        assert train_ds is train and tune_ds is tuning
        with torch.no_grad():
            model.weight.fill_(4)
        return [{"epoch": 4}]

    monkeypatch.setattr(sid_module, "_train_stage", legacy)
    log = rec.fit(None, None, None, **({"select_best_tuning": True} if best_tuning else {}))
    torch.testing.assert_close(rec.model.bias, frozen_bias)
    if best_tuning:
        assert epochs == [1, 2, 3] and events == [13, "prepare"]
        assert log["basket"] == dict(best_tuning_loss=1.0, best_epoch=2.0, epochs_run=3,
                                      n_tuning_examples=1, n_train_examples=1)
        torch.testing.assert_close(rec.model.weight, torch.full_like(rec.model.weight, 2.0))
        assert rec.model.config.use_cache and not rec.model.training
    else:
        assert events == ["prepare"] and not epochs
        assert log == {"basket": [{"epoch": 4}]}
        torch.testing.assert_close(rec.model.weight, torch.full_like(rec.model.weight, 4.0))


@pytest.mark.parametrize("failure", [None, "partial_save", "missing_component", "existing"])
def test_matched_fit_roles_and_atomic_checkpoint_bundles(sweep, monkeypatch, tmp_path, failure):
    args = sweep.parse_args(["--obs-mode", "retrain_variable", "--tiger-train-samples", "2", "--tiger-epochs", "5",
                             "--sid-train-samples", "4", "--sid-epochs", "3", "--sid-align-epochs", "2"])
    users = pd.DataFrame({"user_id": ["a", "b", "c", "d"],
                          "val_role": ["tuning", "calibration", "selection", "tuning"]})
    orders = pd.DataFrame([
        (split, user, f"{user}{seq}", seq, basket) for user in users["user_id"]
        for split, seq, basket in (("train", 1, [0]), ("train", 2, [1, 2, 3, 4]),
                                   ("val", 3, [2, 4, 6, 8]), ("test", 4, [6, 7, 8, 9]))
    ][::-1], columns=["split", "user_id", "order_id", "order_seq", "items"])
    masks = build_masks_table(orders, has_add_to_cart_order=False).query("mask_id == @sweep.MAIN and split == 'val'")
    masks = masks.merge(users, on="user_id", validate="one_to_one")
    final = [tmp_path / f"stage_b_{a}mask" / sweep.run_name(args) for a in ("fixed", "var")]
    frozen = tmp_path / "tiger_set_seed13.pt"
    frozen.write_text("frozen")
    calls = {}

    def assert_staged(path):
        assert path.is_relative_to(tmp_path)
        assert path.relative_to(tmp_path).parts[0].startswith(".stage_b1_")
        assert not any(p.exists() for p in final)

    class Tiger:
        def __init__(self, n_items, sids, cfg, device):
            self.cfg = cfg
            self.epochs_run_, self.best_epoch_ = 4, 1
            assert device == "cuda"

        def fit(self, train, tune, seed, *, val_role):
            assert seed == 13 and val_role == "tuning"
            calls["tiger", self.cfg.variable_mask_train] = (train, tune, self.cfg)

        def save(self, path):
            assert_staged(path)
            path.write_text("tiger weights")

    class SID:
        def __init__(self, items, sids, cfg, category_names):
            self.cfg = cfg

        def fit(self, train, tune, roles, *, select_best_tuning):
            assert select_best_tuning
            assert train["split"].eq("train").all()
            assert tune["split"].eq("val").all() and tune["val_role"].eq("tuning").all()
            assert set(tune["user_id"]) == set(roles["user_id"]) == {"a", "d"}
            examples, validation = _basket_examples(train, tune, roles, self.cfg, self.cfg.sft_examples)
            calls["sid", self.cfg.variable_mask_train] = (examples, validation, self.cfg)
            return dict(n_alignment_examples=6, basket=dict(best_tuning_loss=0.9, best_epoch=2, epochs_run=3,
                                                            n_train_examples=len(examples),
                                                            n_tuning_examples=len(validation)))

        def save(self, path):
            assert_staged(path)
            path.mkdir()
            for name in sweep.SID_ADAPTER_FILES:
                (path / name).write_text("adapter")
            if self.cfg.variable_mask_train and failure == "partial_save":
                raise OSError("injected SID save failure")
            if not self.cfg.variable_mask_train or failure != "missing_component":
                (path / "item_sid_mapping.json").write_text("mapping")

    def tiger_variable(rec, train, tune, mask_range):
        assert mask_range == "1..3"
        rec.fit(train, tune, 13, val_role="tuning")

    monkeypatch.setattr(sweep, "TIGERSetRecommender", Tiger)
    monkeypatch.setattr(sweep, "LLMSIDGenRecommender", SID)
    monkeypatch.setattr(sweep, "fit_tiger_variable", tiger_variable)
    tiger_cfg, sid_cfg = TIGERSetConfig(), LLMSIDGenConfig()

    def run():
        return sweep.train_matched_arms(args, SimpleNamespace(cfg=tiger_cfg, item_to_sid={}), sid_cfg,
                                        list(range(10)), {}, {}, orders, masks, users, tmp_path)

    if failure == "existing":
        final[1].mkdir(parents=True)
        sentinel = final[1] / "earlier-run"
        sentinel.write_text("keep")
        with pytest.raises(FileExistsError, match="Refusing to overwrite"):
            run()
        assert sentinel.read_text() == "keep" and not final[0].exists() and not calls
    elif failure is not None:
        error = OSError if failure == "partial_save" else FileNotFoundError
        with pytest.raises(error):
            run()
        assert not any(p.exists() for p in final)
    else:
        paths, log = run()
        assert set(paths) == {sweep.F_TIGER, sweep.F_SID, sweep.V_TIGER, sweep.V_SID}
        assert {p.parent for p in paths.values()} == set(final)
        assert all(p.exists() for p in paths.values())
        assert calls["tiger", False][:2] == calls["tiger", True][:2]
        assert calls["sid", False][:2] == calls["sid", True][:2]
        train, tune, _ = calls["tiger", False]
        frozen_phase2 = sweep.prior_script("03_train_models.py")
        expected_train, _ = frozen_phase2["_build_incremental_train_examples"](orders.query("split == 'train'"))
        expected_tune, _ = frozen_phase2["_build_val_tuning_data"](orders, users, masks)
        assert train == expected_train
        assert tune[:2] == expected_tune[:2] and list(map(set, tune[2])) == expected_tune[2]
        for arm in ("fixed_mask", "variable_mask"):
            payload = log["arms"][arm]
            assert payload["mask_policy"] == ("half_basket" if arm == "fixed_mask" else "1..3")
            assert (payload["tiger"]["n_train_examples"], payload["tiger"]["n_train_per_epoch"],
                    payload["tiger"]["epochs_limit"]) == (4, 2, 5)
            assert (payload["sid"]["n_train_examples"], payload["sid"]["n_tuning_examples"],
                    payload["sid"]["epochs_limit"], payload["sid"]["alignment_epochs"]) == (4, 2, 3, 2)
        with pytest.raises(FileExistsError, match="Refusing to overwrite"):
            run()
    assert not list(tmp_path.glob(".stage_b1_*")) and not list(tmp_path.rglob("*.running"))
    assert frozen.read_text() == "frozen"
    assert tiger_cfg == TIGERSetConfig() and sid_cfg == LLMSIDGenConfig()


def test_contrast_families_pairs_and_directions(sweep):
    panels = {}

    def panel(name, level, methods):
        rows = []
        for m in methods:
            offset = 3 if m in (sweep.V_TIGER, sweep.V_SID) else 1 if m in (sweep.F_TIGER, sweep.F_SID) else 0
            for u in range(3):
                rows.append(dict(user_id=u, order_id=u, method=m,
                                 **{metric: float(level + offset + u) for metric in sweep.METRICS}))
        panels[name] = pd.DataFrame(rows[::-1])

    for i, n in enumerate(sweep.SIZES):
        panel(f"fresh_{n}", i + 1, sweep.POOL_METHODS)
        if n != 500:
            panel(f"prefix_{n}", i, sweep.POOL_METHODS)
    for design in ("natural", "common"):
        for c in sweep.COUNTS:
            panel(f"{design}_O{c}", c, sweep.RETRAIN_METHODS)
    out = sweep.contrasts(panels, n_resamples=20)
    groups = out.groupby(["design", "method", "metric"])
    assert out["family"].nunique() == groups.ngroups
    assert (out["family_size"] == out.groupby("family")["family"].transform("size")).all()
    assert set(out["family_size"]) == {2, 3}
    assert (out["n_users"] == 3).all() and (out["n_orders"] == 3).all()

    def family(design, method):
        return groups.get_group((design, method, "Recall@10"))

    for design, names in (('fresh_size', ['fresh_100', 'fresh_200', 'fresh_500']),
                          ('prefix_size', ['prefix_100', 'prefix_200', 'fresh_500']),
                          ('natural_observed', ['natural_O1', 'natural_O2', 'natural_O3']),
                          ('common_observed', ['common_O1', 'common_O2', 'common_O3'])):
        rows = family(design, sweep.TIGER)
        assert set(zip(rows.condition_a, rows.condition_b)) == {(names[0], names[1]), (names[1], names[2]),
                                                               (names[0], names[2])}
        assert (rows["estimate"] > 0).all()
    rows = family("fresh_vs_prefix", sweep.SID)
    assert set(zip(rows.condition_a, rows.condition_b)) == {("prefix_100", "fresh_100"), ("prefix_200", "fresh_200")}
    assert rows["estimate"].tolist() == [1, 1]
    for design in ("common", "natural"):
        for frozen, fixed, variable in zip(*sweep.ARM_METHODS.values(), strict=True):
            for suffix, base, delta in (("retrain", frozen, 3), ("retrain_vs_fixed", fixed, 2)):
                rows = family(f"{design}_{suffix}", frozen)
                assert (rows.condition_a == rows.condition_b).all()
                assert set(rows.condition_a) == {f"{design}_O{c}" for c in sweep.COUNTS}
                assert set(rows.method_a) == {base} and set(rows.method_b) == {variable}
                assert rows["estimate"].tolist() == [delta] * 3
    panels["common_O2"] = panels["common_O2"].loc[
        ~((panels["common_O2"]["method"] == sweep.F_SID) & (panels["common_O2"]["user_id"] == 0))
    ]
    with pytest.raises(ValueError, match="Unpaired test cohorts"):
        sweep.contrasts(panels, n_resamples=20)


class ToyModel:
    def __init__(self, n_items):
        self.n_items = n_items
        self.retrieval_calls = []

    def topk_catalog_batch(self, hist, observed, top_n, batch_size):
        self.retrieval_calls.append((top_n, tuple(map(tuple, observed))))
        pools = np.array([[i for i in range(self.n_items) if i not in o][:top_n] for o in observed])
        return pools, -(pools.astype(float) ** 0.25)

    def score_batch_candidates(self, hist, observed, pools, batch_size):
        return -np.asarray(pools, dtype=float) / 20 + np.asarray([sum(o) for o in observed])[:, None] / 100

    score_static_batch = score_batch_candidates

    def generate_slates_batch(self, hist, obs, pools, *args, k, **kwargs):
        if args:
            assert args[0].shape == (len(pools), len(pools[0]))
        return [p[:k] for p in pools], [{"fallback_slots": 0} for _ in pools]


def toy_data(sweep, args, monkeypatch, tmp_path):
    n_items = 560
    orders = pd.DataFrame([
        (split, f"u{u}", f"{split}{u}", seq, b)
        for u in range(7)
        for split, seq, b in [
            ("train", 1, [1, 2, 8]), ("val", 2, [1, 2, 3, 5, 9, 13]),
            ("test", 3, [1, 2, 11] if u == 3 else [1, 2, 6, 7, 10, 12]),
        ]
    ], columns=["split", "user_id", "order_id", "order_seq", "items"])
    orders["n_items"] = orders["items"].str.len()
    masks = build_masks_table(orders, has_add_to_cart_order=False).query("mask_id == 'half_basket_main'")
    cal_names = {"u4", "u5", "u6"}
    cal_orders = orders.loc[orders["split"].eq("val") & orders["user_id"].isin(cal_names)]
    cal_half = masks.loc[masks["split"].eq("val") & masks["user_id"].isin(cal_names)]
    manifest = tmp_path / "manifest.parquet"
    keys = masks.loc[masks["user_id"].isin({"u0", "u1", "u2", "u3", "u4"}), sweep.KEYS]
    keys.iloc[::-1].to_parquet(manifest)
    test_half, test_orders = sweep.lock_test_cohort(orders.query("split == 'test'"),
                                                   masks.query("split == 'test'"), manifest,
                                                   args.max_orders, expected_size=5)
    stats = build_training_statistics(orders, n_items)
    histories = {"val": build_user_item_history(orders, False), "test": build_user_item_history(orders, True)}
    bct = ToyModel(n_items)

    def mock_exact(rec, chunk_size):
        assert 1 <= chunk_size <= 32
        return lambda h, o, p: bct.score_batch_candidates([h], [o], [p], batch_size=1)[0]

    monkeypatch.setattr(sweep, "exact_scorer", mock_exact)
    tifu = sweep.TIFUKNNRecommender(stats, n_items)
    tifu.fit(orders.query("split == 'train'"))
    models = sweep.Models(args, histories, bct, stats, {i: i % 7 for i in range(n_items)},
                          ar=bct, tifu={"val": tifu, "test": tifu}, tiger=bct, sid=bct,
                          fixed_tiger=bct, fixed_sid=bct, variable_tiger=bct, variable_sid=bct,
                          checkpoint_ids={m: "synthetic" for m in sweep.LEVELS})
    return sweep.Experiment(test_half, test_orders, cal_half.assign(val_role="calibration"),
                            cal_orders.assign(val_role="calibration"), models,
                            sweep.Retriever(bct, stats, histories, args.batch_size), {"fixture": "synthetic"})


def test_common_probe_and_fresh_prefix_controls(sweep, monkeypatch, tmp_path):
    args = sweep.parse_args(["--max-orders", "4"])
    e = toy_data(sweep, args, monkeypatch, tmp_path)
    panels = {p.name: p for p in sweep.pool_panels(args, e.test_half, e.cal_half, e.retriever)}
    assert [call[0] for call in e.models.bct.retrieval_calls] == [150, 150, 250, 250, 550, 550]
    for n in (100, 200):
        for view in ("test", "cal"):
            large = getattr(panels["fresh_500"], view)["candidate_pool"]
            small = getattr(panels[f"prefix_{n}"], view)["candidate_pool"]
            assert [p[:n] for p in large] == small.tolist()
    obs = {p.name: p for p in sweep.observed_panels(args, e.test_orders, e.cal_orders, e.retriever)}
    for i in (1, 2, 3):
        frame = obs[f"common_O{i}"].test
        final = obs["common_O3"].test
        assert frame["candidate_pool"].tolist() == final["candidate_pool"].tolist()
        assert frame["target_items"].tolist() == final["target_items"].tolist()
        for p, protected, target in frame[["candidate_pool", "excluded_items", "target_items"]].itertuples(
            index=False, name=None,
        ):
            assert len(p) == len(set(p)) == 200
            assert len(protected) == 3 and set(protected).isdisjoint(p)
            assert set(protected).isdisjoint(target)
        assert obs[f"common_O{i}"].cal is obs["common_O1"].cal


@pytest.mark.parametrize("mode, n_panels", [("frozen", 11), ("retrain_variable", 6)])
def test_synthetic_cli_saved_slates_and_receipt(sweep, mode, n_panels, monkeypatch, tmp_path):
    argv = ["--dataset", "synthetic", "--obs-mode", mode, "--max-orders", "4", "--batch-size", "2",
            "--run-tag", "unit"]
    args = sweep.parse_args(argv)
    e = toy_data(sweep, args, monkeypatch, tmp_path)
    monkeypatch.setattr(sweep, "ROOT", tmp_path)
    # Real script helpers are read-only; outputs go to the temporary synthetic workspace.
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    import runpy
    from functools import cache
    monkeypatch.setattr(sweep, "prior_script", cache(lambda name: runpy.run_path(str(scripts_dir / name))))
    monkeypatch.setattr(sweep, "load_experiment", lambda _: e)
    monkeypatch.setenv("SLURM_JOB_ID", "synthetic")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    sweep.main(argv)
    slug = sweep.run_name(args)
    tables = tmp_path / "outputs/tables/stage_b/synthetic" / slug
    slates = tmp_path / "outputs/slates/synthetic/stage_b" / slug
    contents = (tables / "receipt.json").read_text()
    receipt = json.loads(contents)
    assert "hash" not in contents.lower() and "sha-256" not in contents.lower()
    assert receipt["status"] == "ok" and receipt["n_bootstrap"] == 2000
    assert len(receipt["conditions"]) == n_panels
    assert receipt["n_locked_orders"] == 4 and receipt["conditions"]["common_O1"]["n_orders"] == 3
    assert receipt["conditions"]["common_O1"]["n_excluded_by_min_basket_size"] == 1
    assert {x.name for x in tables.iterdir()} == {"receipt.json", "metrics.csv", "ceilings.csv",
                                                "paired_contrasts.csv"}
    for name, condition in receipt["conditions"].items():
        assert all(check["passed"] for check in condition["diagnostics"].values())
        if condition["calibration"]:
            assert {x["fit_role"] for x in condition["calibration"].values()} == {"calibration"}
            cal = pd.read_parquet(slates / condition["calibration_pool_file"])
            assert cal["split"].eq("val").all() and cal["val_role"].eq("calibration").all()
            assert set(cal["user_id"]) == {"u4", "u5", "u6"}
    paired = pd.read_csv(tables / "paired_contrasts.csv")
    assert paired["p_holm"].notna().all() and (paired["p_holm"] >= paired["p_value"]).all()
    if mode == "retrain_variable":
        assert set(receipt["method_arms"]) == set(sweep.RETRAIN_METHODS)
        assert {"common_retrain", "common_retrain_vs_fixed"} <= set(paired["design"])
    else:
        assert "prefix_size" in set(paired["design"])
    stored = pd.read_parquet(slates / "common_O1_slates.parquet")
    focal = pd.read_parquet(slates / "common_O1_pools.parquet")
    summary = pd.read_csv(tables / "metrics.csv")
    joined = stored.query("method == @sweep.TIGER").merge(focal, on=sweep.KEYS, validate="one_to_one")
    manual = np.mean([ndcg_at_k(r.slate, set(r.target_items), 10) for r in joined.itertuples()])
    assert summary.query("condition == 'common_O1' and method == @sweep.TIGER")["NDCG@10"].item() == pytest.approx(manual)
    panel = sweep.Panel("common_O1", "common", 200, focal, None, tuple(stored["method"].unique()), 1)
    stored.at[0, "slate"] = np.array([0] * 10)
    with pytest.raises(ValueError, match="Appendix C.1 failed"):
        sweep.validate_stored(stored, focal, panel, args.dataset)
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        sweep.main(argv)


def test_calibration_refuses_validation_selection(sweep, monkeypatch, tmp_path):
    args = sweep.parse_args(["--max-orders", "4"])
    e = toy_data(sweep, args, monkeypatch, tmp_path)
    wrong = e.retriever.build(e.cal_half, 100).assign(val_role="selection")
    with pytest.raises(ValueError, match="val/calibration"):
        sweep.fit_mapping(wrong, sweep.BCT, e.models)


def test_exact_scorer_keeps_order_and_limits_chunks(sweep, monkeypatch):
    from types import SimpleNamespace

    step7 = sweep.prior_script("12_run_l5_ablations.py")
    prompts, calls = [], []
    rec = SimpleNamespace(
        tokenizer=SimpleNamespace(eos_token_id=0, pad_token_id=1),
        model=object(),
        sids={i: f"<s0_{i}><s1_0><s2_0><s3_0>" for i in range(550)},
    )
    lookup = {s: [i + 10, 600, 601, 602] for i, s in rec.sids.items()}
    monkeypatch.setattr(sweep, "_encode", lambda tokenizer, s: [2] if s == " " else lookup[s])

    def prompt(rec, h, o):
        prompts.append((h, o))
        return [3, 4]

    def batched(model, prompt_ids, sid_ids, *, chunk_size):
        calls.append((model, prompt_ids, sid_ids, chunk_size))
        return [-float(x[0]) for x in sid_ids]

    monkeypatch.setattr(sweep, "prior_script", lambda _: dict(
        step7, basket_prompt=prompt, cached_sid_logprobs=batched,
    ))
    score = sweep.exact_scorer(rec, 24)
    pool = list(range(499, -1, -1))
    assert score({549: 1}, [548], pool) == [-float(i + 10) for i in pool]
    assert prompts == [({549: 1}, [548])]
    assert calls == [(rec.model, [3, 4], [tuple(lookup[rec.sids[i]]) for i in pool], 24)]
