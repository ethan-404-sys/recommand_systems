import json
import os
import runpy
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from slate_basket.evaluation.diagnostics import run_pre_analysis_checks
from slate_basket.models.l5_llm import rq5_plugins as rq5

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/25_stage_b_rq5_plugins_and_speculative.py"


def codes(n=16):
    return {i: (i // 8, 2 + i // 4 % 2, 4 + i // 2 % 2, 6 + i % 2) for i in range(n)}


def lm_logp(prefix):
    logits = np.cos(np.arange(12) / 2 + sum(prefix) / 7) + np.arange(12) / 35
    return logits - np.logaddexp.reduce(logits)


def score_paths(paths):
    return [sum(lm_logp(path[:depth])[token] for depth, token in enumerate(path)) for path in paths]


def edge_logprobs(prefixes, children):
    return [lm_logp(p)[list(c)] for p, c in zip(prefixes, children, strict=True)]


def test_constrained_beam_exact_and_legal():
    mapping = codes()
    pool = list(reversed(mapping))
    trie = rq5.SIDTrie(pool, mapping)
    exact = rq5.exact4tok(trie, score_paths, chunk_size=5)
    beam = rq5.constrained_beam(trie, edge_logprobs, width=16)
    assert len(beam) == 16
    assert [x.item for x in beam] == [x.item for x in exact]
    np.testing.assert_allclose([x.logp for x in beam], [x.logp for x in exact], atol=1e-5, rtol=0)
    small = rq5.constrained_beam(trie, edge_logprobs, width=3)
    reference = {x.item: x.logp for x in exact}
    assert len(small) == 3 and len({x.item for x in small}) == 3
    assert all(x.item in pool and x.logp == pytest.approx(reference[x.item]) for x in small)


def test_ties_keep_frozen_pool_order_when_beam_has_no_pruning():
    pool = list(reversed(codes()))
    trie = rq5.SIDTrie(pool, codes())
    result = rq5.constrained_beam(trie, lambda prefixes, cs: [[-2] * len(row) for row in cs], 16)
    assert [x.item for x in result] == pool


@dataclass(frozen=True)
class State:
    tokens: tuple
    logits: np.ndarray


class KnownTarget:
    """Independently make a causal model whose masked leaf law is known."""

    def __init__(self, mapping, probabilities, separator=11):
        self.mapping, self.p, self.sep = mapping, probabilities, separator
        self.calls = []
        self.root = self._state(())

    def _state(self, full):
        # Target p can depend on the generated prefix through which leaves are masked.
        at = 1 + max((i for i, t in enumerate(full) if t == self.sep), default=-1)
        prefix = full[at:]
        logits = np.full(12, -9.0)
        if len(prefix) < 4:
            masses = {}
            for item, path in self.mapping.items():
                if path[:len(prefix)] == prefix:
                    child = path[len(prefix)]
                    masses[child] = masses.get(child, 0) + self.p[item]
            for child, mass in masses.items():
                logits[child] = np.log(mass)
        return State(full, logits)

    def extend(self, state, tokens):
        self.calls.append(tokens)
        states = [self._state(state.tokens + tokens[:i + 1]) for i in range(len(tokens))]
        return states[-1], [s.logits for s in states]


def test_speculative_distribution_and_identical_draft():
    mapping = codes()
    trie = rq5.SIDTrie(list(mapping), mapping)
    p = np.arange(1, 17, dtype=float)
    p /= p.sum()
    q = p[::-1].copy()
    rng, target = np.random.default_rng(2125), KnownTarget(mapping, p)
    active = np.ones(16, dtype=bool)
    leaf_q = trie.draft_logits(dict(enumerate(np.log(q))))
    hist = np.zeros(16)
    rejected = 0
    for _ in range(8000):
        sample = rq5.speculative_decode_item(trie, target, target.root, leaf_q, active, rng)
        rejected += sample.accepted_tokens < 4
        hist[sample.item] += 1
        assert sample.state.tokens == mapping[sample.item]
    assert rejected > 0
    assert 0.5 * np.abs(hist / hist.sum() - p).sum() < 0.03

    target.calls.clear()
    leaf_p = trie.draft_logits(dict(enumerate(np.log(p))))
    accepted = [
        rq5.speculative_decode_item(trie, target, target.root, leaf_p, active, rng).accepted_tokens
        for _ in range(128)
    ]
    assert sum(accepted) / (4 * len(accepted)) == 1.0
    assert len(target.calls) == 128 and all(len(call) == 4 for call in target.calls)


def test_speculative_zero_residual_falls_back_to_target(monkeypatch):
    mapping = codes()
    trie = rq5.SIDTrie(mapping, mapping)
    target = KnownTarget(mapping, np.full(len(mapping), 1 / len(mapping)))
    rounded_target = []
    draws = []

    def verify(_first, _logits, proposals, _temperature):
        ps = [q.copy() for _, q, _ in proposals]
        # One negative ulp, no positive component; p still sums to 1 in float64.
        assert ps[0][0] == 0.5
        ps[0][0] = np.nextafter(0.5, 0.0)
        assert ps[0].sum() == 1.0
        rounded_target.append(ps[0])
        return ps

    class ForceRoundedRejection:
        def random(self):
            return np.nextafter(1.0, 0.0)

        def choice(self, n, *, p):
            assert len(p) == n and np.isfinite(p).all() and p.sum() == pytest.approx(1.0)
            draws.append(p.copy())
            return int(np.flatnonzero(p)[0])

    monkeypatch.setattr(rq5, "_verified_distributions", verify)
    result = rq5.speculative_decode_item(
        trie, target, target.root, np.zeros(len(mapping)), np.ones(len(mapping), dtype=bool),
        ForceRoundedRejection(),
    )
    assert result.accepted_tokens == 0
    np.testing.assert_array_equal(draws[4], rounded_target[0])  # Four speculative draws, then residual.
    assert result.state.tokens == mapping[result.item]


def test_greedy_matched_draft_and_no_repetition_across_items():
    mapping = codes()
    trie = rq5.SIDTrie(list(mapping), mapping)
    p = np.arange(1, 17, dtype=float)
    p /= p.sum()
    target = KnownTarget(mapping, p)
    rng = np.random.default_rng(9175)
    greedy, _ = rq5.target_decode_sid_slate(trie, target, 10, target.sep, rng)
    for _ in range(4):
        slate, audit = rq5.speculative_decode_sid_slate(
            trie, target, dict(enumerate(-5 * p)), 10, target.sep, rng, temperature=0,
        )
        assert slate == greedy and len(set(slate)) == 10
        assert audit["proposed_items"] == 10 and audit["proposed_tokens"] == 40


def test_cached_qwen_cpu_matches_full_forward_and_beam():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(31)
        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                                            num_hidden_layers=1, num_attention_heads=2,
                                            num_key_value_heads=1)).eval()
        prompt = (13, 14, 15)
        trie = rq5.SIDTrie(list(codes()), codes())
        target = rq5.CausalSIDTarget(model, prompt, beam_batch=8)
        scores = rq5.exact4tok(trie, target.score_paths, chunk_size=8)
        assert target.forward_passes == 3
        beam = rq5.constrained_beam(trie, target.edge_logprobs, 16)
        assert [x.item for x in beam] == [x.item for x in scores]
        expected = {}
        for path in trie.codes:
            logits = model(input_ids=torch.tensor([prompt + path[:3]])).logits[0, -4:].log_softmax(-1)
            expected[trie.item(path)] = logits[torch.arange(4), list(path)].sum().item()
        np.testing.assert_allclose([x.logp for x in beam], [expected[x.item] for x in beam], atol=1e-5, rtol=0)
        assert target.root.cache.get_seq_length() == len(prompt)
        sampled, audit = rq5.speculative_decode_sid_slate(
            trie, target, dict.fromkeys(trie.pool, 0.0), 10, 11, np.random.default_rng(4), temperature=0,
        )
        greedy, _ = rq5.target_decode_sid_slate(trie, target, 10, 11, np.random.default_rng(4))
        assert sampled == greedy and audit["proposed_tokens"] == 40
        assert target.root.cache.get_seq_length() == len(prompt)


def test_shortlist_exact_cg_limits_calls_matches_full_and_is_c1_valid():
    mapping, pool = codes(), list(reversed(codes()))
    draft = {i: -i for i in pool}
    cats = {i: i % 4 for i in pool}
    paths_seen = []

    def score(paths):
        paths_seen.append(tuple(paths))
        return score_paths(paths)

    def calibrate(logp):
        return np.exp(logp)

    slate, shortlisted = rq5.shortlist_exact_cg(pool, draft, 12, mapping, score, cats, calibrate)
    assert len(paths_seen) == 1 and set(paths_seen[0]) == {mapping[i] for i in range(12)}
    assert set(x.item for x in shortlisted) == set(range(12))
    assert set(slate) <= set(range(12))
    keys = dict(split="test", user_id="u", order_id="o", mask_id="m")
    focal = pd.DataFrame([dict(**keys, observed_items=[42], target_items=[1, 4], candidate_pool=pool)])
    stored = pd.DataFrame([dict(**keys, method="shortlist", slate=slate)])
    assert run_pre_analysis_checks(stored, focal, focal, expected_keys=focal)["shortlist"]["passed"]
    full, _ = rq5.shortlist_exact_cg(pool, draft, len(pool), mapping, score, cats, calibrate)
    expected = rq5.coverage_slate(rq5.exact4tok(rq5.SIDTrie(pool, mapping), score_paths), cats, calibrate)
    assert full == expected


def test_rot4_sensitivity_actual_prompt_copy_and_no_id_tie_break():
    pool = tuple(range(200))
    prompts = []

    def position_only(shown, k):
        prompts.append(shown)
        return list(range(1, k + 1))

    original = rq5.position_consensus(pool, position_only, rotations=1)
    assert original.slate == list(pool[:10])
    prompts.clear()
    rotated = rq5.position_consensus(pool, position_only, rotations=4)
    assert not rotated.tournament and rotated.fallback_slots == 0
    assert prompts == [pool[i:] + pool[:i] for i in (0, 50, 100, 150)]
    assert rotated.pool_head_coverage_fraction == 0.2
    assert [rotated.scores[i] for i in pool[:10]] == [rotated.scores[i + 50] for i in pool[:10]]
    assert rotated.raw_copied_slots == rotated.raw_slots == 40
    expected = sum(sum(a == b for a, b in zip(rotated.slate, shown)) for shown in prompts) / 40
    assert rotated.shown_copy_rate == expected
    assert rotated.shown_copy_rate != sum(a == b for a, b in zip(rotated.slate, pool)) / 10
    with pytest.raises(rq5.PromptBudgetExceeded, match="fixed-pass"):
        rq5.position_consensus(pool, position_only, rotations=4, fits=lambda shown, k: len(shown) <= 40)

    def relabel(i):
        return 1000 - 3 * i

    for voters in (position_only, lambda shown, k: [1]):
        base = rq5.position_consensus(pool, voters)
        renamed = rq5.position_consensus(tuple(map(relabel, pool)), voters)
        assert renamed.slate == list(map(relabel, base.slate))  # Ties and unvoted fallback ignore numeric IDs.


@pytest.mark.parametrize("chunk_size, max_fitted", [(40, 40), (33, 29)])
def test_tournament_covers_every_candidate_in_actual_head(chunk_size, max_fitted):
    pool = tuple(range(200))
    shown_heads = []

    def positions(shown, k):
        assert len(shown) <= min(chunk_size, max_fitted)
        shown_heads.append(shown[:k])
        return list(range(1, k + 1)) + [1]  # Duplicate must not be promoted twice.

    result = rq5.position_consensus(pool, positions, chunk_size=chunk_size, rotations=1,
                                    fits=lambda shown, k: len(shown) <= max_fitted)
    assert {i for head in shown_heads for i in head} == set(pool)
    assert result.pool_head_coverage_fraction == 1.0
    assert result.tournament and result.prompt_calls == len(shown_heads) > 20
    assert len(set(result.slate)) == 10 and set(result.slate) <= set(pool)


@pytest.fixture
def runner():
    return runpy.run_path(str(RUNNER))


def test_fit_route_does_not_index_past_small_tuning_cohort(tmp_path, runner):
    args = runner["parse_args"](["--synthetic", "--output-root", str(tmp_path), "--rerank-orders", "2"])
    svc = runner["FixtureServices"](args)
    tuning = runner["fixture_cohorts"](args)["tuning"].iloc[:2]
    keys = runner["KEYS"]
    controls = pd.concat([tuning[keys].assign(method=method, slate=[slate] * 2) for method, slate in [
        (runner["CHEAP"], list(range(25, 35))),
        (runner["EXACT_CG"], list(range(1, 11))),
    ]])
    fit = runner["fit_route"](tuning, svc.routing_features, controls, svc.cats, 1.0 - 1e-15)
    assert fit["fit_role"] == "tuning" and fit["n_orders"] == 2
    assert fit["n_routed"] == 1 and fit["tuning_gain"] > 0
    with pytest.raises(ValueError, match="val/tuning"):
        runner["fit_route"](tuning.assign(val_role="selection"), svc.routing_features, controls, svc.cats, 0.5)


def test_routing_fit_is_invariant_to_selection_targets(tmp_path, runner):
    args = runner["parse_args"](["--synthetic", "--output-root", str(tmp_path), "--tasks", "shortlist_routing",
                                 "--routing-budget", "0.5", "--rerank-orders", "2", "--no-anchor-cache"])
    svc = runner["FixtureServices"](args)
    tables = runner["fixture_cohorts"](args)

    def fit(cohorts):
        cache = runner["AnchorCache"](args, svc, None)
        _, evidence = runner["bench_sid"](args, "shortlist_routing", svc, cohorts, cache, tmp_path / "tuning.parquet")
        return evidence["routing"]

    relabeled_selection = tables["selection"].assign(target_items=[[59, 60]] * len(tables["selection"]))
    expected = fit(tables)
    assert expected["fit_role"] == "tuning"
    assert fit({**tables, "selection": relabeled_selection}) == expected


def test_request_preserves_typed_keys_for_hm_and_legacy(runner):
    for user, order in [(np.int64(123), np.int64(456)), ("123", "456")]:
        row = SimpleNamespace(split="test", user_id=user, order_id=order, observed_items=[0], candidate_pool=[1, 2])
        request = runner["request"](row)
        assert (request.user_id, request.order_id) == (user, order)
        assert type(request.user_id) is (int if isinstance(user, np.integer) else str)


def test_hm_beam_joins_nobct_pool_and_keeps_integer_history_keys(tmp_path, monkeypatch, runner):
    live = runner["LiveServices"]
    monkeypatch.setitem(live.__init__.__globals__, "ROOT", tmp_path)
    monkeypatch.setitem(live.__init__.__globals__, "load_training_statistics",
                        lambda _: SimpleNamespace(item_order_counts=np.ones(205)))
    flags = ["--dataset", "hm_fashion", "--pool-tag", "nobct_N200", "--warmup-orders", "1"]
    args = runner["parse_args"]([*flags, "--tasks", "beam"])
    proc = tmp_path / "data/processed/hm_fashion"
    proc.mkdir(parents=True)
    masks = pd.DataFrame([dict(split=split, mask_id=runner["MASK"], user_id=i, order_id=100 + i,
                               observed_items=[0], target_items=[1]) for i, split in
                          enumerate(["test", "test", "test", "val", "val"])])
    masks.to_parquet(proc / "masks.parquet", index=False)
    masks[["user_id"]].assign(val_role=["selection", "tuning", "calibration", "calibration", "tuning"]).to_parquet(
        proc / "users.parquet", index=False,
    )
    masks[["user_id"]].assign(split="train", order_seq=1, items=[[3]] * len(masks)).to_parquet(
        proc / "orders.parquet", index=False,
    )
    pd.DataFrame(dict(item_idx=range(205), category_id=0, coarse_category_id=0)).to_parquet(
        proc / "items.parquet", index=False,
    )
    pool = tmp_path / "data/pools/hm_fashion/pools_nobct_N200.parquet"
    pool.parent.mkdir(parents=True)
    masks[runner["KEYS"]].assign(pool_id=args.pool_tag, candidate_pool=[list(range(1, 201))] * len(masks)).to_parquet(
        pool, index=False,
    )
    tables, _, loaded = runner["frozen_cohorts"](args)
    assert loaded == pool and set(tables) == {"test", "warmup", "calibration"}
    svc = live(args, tables, proc, ("CPU fixture", None))
    assert svc.bct is None
    row = next(tables["test"].itertuples(index=False))
    assert svc.history(runner["request"](row)) == {3: 1}
    with pytest.raises(FileNotFoundError, match="shortlist_routing.*bct_seed13.pt"):
        live(runner["parse_args"]([*flags, "--tasks", "shortlist_routing"]), tables, proc, ("CPU fixture", None))


def test_anchor_cache_hardware_namespace_and_opt_out(tmp_path, monkeypatch):
    runner = runpy.run_path(str(RUNNER))
    args = runner["parse_args"](["--synthetic", "--output-root", str(tmp_path), "--rerank-orders", "2"])
    cache_type = runner["AnchorCache"]
    r = runner["Request"]("test", "user", "order", (0,), tuple(range(1, 61)))
    a, b = [SimpleNamespace(hardware=name, synchronize=lambda: None) for name in ("A800", "RTX 6000/Ada")]
    clock = iter([0, 2_000_000, 0, 3_000_000, 0, 4_000_000])
    monkeypatch.setitem(cache_type.get.__globals__, "perf_counter_ns", lambda: next(clock))
    first = cache_type(args, a, None)
    initial = first.get("greedy", "test", r, lambda: {"slate": list(r.pool[:10])})
    reused = cache_type(args, a, None).get("greedy", "test", r, lambda: pytest.fail("cache miss"))
    other = cache_type(args, b, None).get("greedy", "test", r, lambda: initial["payload"])
    assert initial == reused
    assert initial["latency_ms"] == 2 and other["latency_ms"] == 3
    assert other["metadata"]["scope"]["gpu_name"] == b.hardware
    args.no_anchor_cache = True
    bypass = cache_type(args, a, None).get("greedy", "test", r, lambda: initial["payload"])
    assert bypass["latency_ms"] == 4
    assert first.get("greedy", "test", r, lambda: pytest.fail("cache miss")) == initial


def test_gpu_guard_uses_requested_filter_and_position_memory_only(monkeypatch):
    runner = runpy.run_path(str(RUNNER))
    args = runner["parse_args"](["--tasks", "beam"])
    props = SimpleNamespace(name="RTX 6000 Ada", total_memory=48_000_000_000)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    assert runner["cuda_hardware"](args) == (props.name, 48.0)
    args.require_gpu_substring = "A800"
    with pytest.raises(RuntimeError, match="--require-gpu-substring"):
        runner["cuda_hardware"](args)
    args.require_gpu_substring, props.total_memory = "ada", 23_000_000_000
    assert runner["cuda_hardware"](args) == (props.name, 23.0)
    args.tasks = ("position_debias",)
    with pytest.raises(RuntimeError, match="requires a 24 GB GPU"):
        runner["cuda_hardware"](args)


def test_frozen_pilot_manifests_keep_pairing_and_separate_warmup(tmp_path):
    runner = runpy.run_path(str(RUNNER))
    origin = tmp_path / "outputs/slates/instacart"
    origin.mkdir(parents=True)
    full = pd.DataFrame(dict(split="test", user_id=[f"u{i:05d}" for i in range(6000)],
                             order_id=[f"o{i:05d}" for i in range(6000)], mask_id="half_basket_main"))
    metadata = dict(dataset="instacart", pool_id="main_N200", seed=13)
    full.iloc[:2000].assign(**metadata, method=runner["PILOT_METHOD"]).to_parquet(
        origin / "slates_step7_decoder_decomp_step7-ic-2k.parquet")
    full.iloc[:5000].assign(**metadata, method="AR-Joint-Coverage").to_parquet(
        origin / "slates_phase2_panel_b_main_N200_seed13.parquet")
    args = SimpleNamespace(dataset="instacart", cohort="out_of_pilot2k", synthetic=False,
                           orders=None, warmup_orders=8, seed=13)
    measured, warmup = runner["split_cohorts"](args, full, tmp_path)
    expected = full.iloc[2000:5000].sample(n=2000, random_state=13)["order_id"]
    assert set(measured["order_id"]) == set(expected) and len(warmup) == 8
    assert set(warmup["order_id"]).isdisjoint(set(expected) | set(full.iloc[:2000]["order_id"]))


def test_legacy_selection_routing_cannot_be_carried_into_new_receipt(tmp_path, runner):
    flags = ["--synthetic", "--output-root", str(tmp_path)]
    legacy = {"tasks": {"shortlist_routing": {"status": "ok", "routing": {"fit_role": "selection"}}}}
    receipt = tmp_path / "legacy.json"
    receipt.write_text(json.dumps(legacy))
    check = runner["check_task_overwrite"]
    for task, extra in [("beam", []), ("beam", ["--overwrite-task"]), ("shortlist_routing", [])]:
        args = runner["parse_args"]([*flags, "--tasks", task, *extra])
        with pytest.raises(ValueError, match="Legacy shortlist_routing.*--overwrite-task"):
            check(args, receipt, task)
    args = runner["parse_args"]([*flags, "--tasks", "shortlist_routing", "--overwrite-task"])
    assert check(args, receipt, "shortlist_routing") == legacy
    with pytest.raises(ValueError, match="without a tuning fit"):
        runner["publish_task"](args, "shortlist_routing", None, None, None, {"routing": {"fit_role": "selection"}}, {})
    assert json.loads(receipt.read_text()) == legacy


def test_synthetic_cli_partial_tasks_atomic_receipt_and_no_nonfinite(tmp_path):
    base = [sys.executable, "-B", str(RUNNER), "--synthetic", "--output-root", str(tmp_path),
            "--orders", "4", "--rerank-orders", "4", "--warmup-orders", "2"]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    receipt_path = tmp_path / "outputs/tables/stage_b/stage_b2_instacart_main_N200_s13_out_of_pilot2k_receipt.json"

    def run(tasks, *extra):
        job = subprocess.run([*base, "--tasks", tasks, *extra], cwd=ROOT, env=env, capture_output=True, text=True,
                             timeout=90)
        assert job.returncode == 0, job.stdout + job.stderr
        return json.loads(receipt_path.read_text())

    old = run("beam")
    old["study"]["selection_order_cap"] = old["study"].pop("tuning_order_cap")
    receipt_path.write_text(json.dumps(old))
    before = receipt_path.read_bytes()
    refused = subprocess.run([*base, "--tasks", "beam"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=90)
    assert refused.returncode != 0 and "--overwrite-task" in refused.stderr
    assert receipt_path.read_bytes() == before
    first = run("speculative", "--speculative-orders", "2")
    assert set(first["tasks"]) == {"beam", "speculative"}
    final = run("shortlist_routing,position_debias")
    assert set(final["tasks"]) == {"beam", "speculative", "shortlist_routing", "position_debias"}
    assert final["tasks"]["beam"] == first["tasks"]["beam"]
    table = pd.read_csv(tmp_path / final["head_to_head"])
    assert set(table["task"]) == set(final["tasks"])
    assert np.isfinite(table.select_dtypes(include="number").to_numpy()).all()
    assert table["batch"].eq(1).all()
    assert table["n_orders"].eq(np.where(table["task"].eq("speculative"), 2, 4)).all()
    for task, result in final["tasks"].items():
        assert result["status"] == "ok" and result["slurm_job_id"] is None
        assert "gpu_name" in result and "gpu_vram_gb" in result and "dtype" in result
        assert all(v["passed"] for v in result["appendix_c1"].values())
        for name, relpath in result["files"].items():
            path = tmp_path / relpath
            if path.suffix == ".parquet":
                rows = pd.read_parquet(path)
                assert rows["slate"].str.len().eq(10).all()
                assert rows["split"].eq("test" if name == "slates" else "val").all()
                if name == "tuning_slates":
                    assert path.stem.endswith("_tuning")
                    assert rows["val_role"].eq("tuning").all()
            else:
                rows = pd.read_csv(path)
                assert not rows.isna().any().any()
                assert np.isfinite(rows.select_dtypes(include="number").to_numpy()).all()
                if name == "paired_bootstrap":
                    assert len(rows) and rows["task"].eq(task).all() and rows["n_resamples"].eq(2000).all()
                    for _, family in rows.groupby(["task", "reference", "metric"]):
                        assert family["family_size"].eq(len(family)).all()
                        ranked = family.sort_values("p_value")
                        expected = np.minimum(1, np.maximum.accumulate(
                            ranked["p_value"].to_numpy() * np.arange(len(family), 0, -1)
                        ))
                        np.testing.assert_allclose(ranked["p_holm"], expected)
        if task == "shortlist_routing":
            assert result["routing"]["fit_role"] == "tuning"
            assert len(result["calibration"]) == 5
            assert all(v["passed"] for v in result["tuning_appendix_c1"].values())
        assert all(v["fit_role"] == "calibration" for v in result.get("calibration", {}).values())
    speculative = final["tasks"]["speculative"]
    assert speculative["speculative_t0_exact_parity_passed"] is True
    assert speculative["speculative_orders"] == 2
    assert set(speculative["speculative_t0_exact_parity"]) == {
        "Speculative (BCT, T=0)", "Speculative (TIFU-KNN, T=0)",
    }
    assert all(a == dict(exact_matches=2, total_orders=2)
               for a in speculative["speculative_t0_exact_parity"].values())
    assert "Speculative (TIFU-zscore, T=1.0)" in speculative["methods"]
    assert speculative["anchor_cache"]["activity"] == {
        "greedy/test": {"hits": 2, "measured": 0}, "exact4tok/test": {"hits": 2, "measured": 0},
    }
    anchor_stats = final["tasks"]["shortlist_routing"]["anchor_cache"]["activity"]
    assert anchor_stats["exact4tok/calibration"] == {"hits": 4, "measured": 0}
    assert anchor_stats["greedy/test"] == {"hits": 4, "measured": 0}
    assert anchor_stats["exact4tok/test"] == {"hits": 8, "measured": 0}
    greedy = "LLM-SID-Gen (greedy trie B=1)"

    def greedy_rows(task):
        return pd.read_parquet(tmp_path / final["tasks"][task]["files"]["slates"],
                               filters=[("method", "==", greedy)])

    pd.testing.assert_frame_equal(greedy_rows("speculative"), greedy_rows("beam").iloc[:2].reset_index(drop=True))
    spec_audit = pd.read_csv(tmp_path / speculative["files"]["audits"])
    assert set(spec_audit["metric"]) == {
        "token_acceptance_rate", "full_item_acceptance_rate", "greedy_exact_slate_match_rate",
    }
    assert spec_audit.loc[spec_audit["metric"].eq("greedy_exact_slate_match_rate"), "value"].eq(1).all()
    position = final["tasks"]["position_debias"]
    assert len(position["pool_head_coverage_fraction"]) == 8
    for variant in ("1.5B", "7B"):
        assert position["pool_head_coverage_fraction"][f"LLM-Rerank {variant} (tournament_fullcov)"] == 1
        assert position["pool_head_coverage_fraction"][f"LLM-Rerank {variant} (rot4_sensitivity)"] == pytest.approx(40 / 60)
    rerank_audit = pd.read_csv(tmp_path / position["files"]["audits"])
    assert {"shown_copy_rate", "orig_pool_copy_rate", "pool_head_coverage_fraction"} <= set(rerank_audit["metric"])
    rerank_ci = pd.read_csv(tmp_path / position["files"]["paired_bootstrap"])
    assert set(rerank_ci["reference"]) == {
        "Pool-prefix@10", "LLM-Rerank 1.5B (orig)", "LLM-Rerank 7B (orig)",
    }
    overwritten = run("beam", "--overwrite-task")
    assert overwritten["tasks"]["beam"]["files"] != final["tasks"]["beam"]["files"]
    assert overwritten["tasks"]["speculative"] == final["tasks"]["speculative"]


def test_t0_parity_mismatch_writes_failed_receipt_and_raises(tmp_path, monkeypatch):
    runner = runpy.run_path(str(RUNNER))
    svc = runner["FixtureServices"]
    decode = svc.decode

    def broken_decode(self, r, rng, temperature, draft=None, **kwargs):
        slate, forwards, audit = decode(self, r, rng, temperature, draft, **kwargs)
        if temperature == 0 and draft is not None:
            slate[:2] = slate[1], slate[0]
        return slate, forwards, audit

    monkeypatch.setattr(svc, "decode", broken_decode)
    with pytest.raises(RuntimeError, match="exact slate parity failed"):
        runner["main"](["--synthetic", "--output-root", str(tmp_path), "--tasks", "speculative",
                        "--orders", "2", "--rerank-orders", "2", "--warmup-orders", "1"])
    receipt, = (tmp_path / "outputs/tables/stage_b").glob("*_receipt.json")
    status = json.loads(receipt.read_text())["tasks"]["speculative"]
    assert status["status"] == "failed" and status["speculative_t0_exact_parity_passed"] is False
    assert all(a == dict(exact_matches=0, total_orders=2) for a in status["speculative_t0_exact_parity"].values())
