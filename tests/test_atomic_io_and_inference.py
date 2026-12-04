import numpy as np
import pandas as pd
import pytest

from slate_basket.evaluation.inference import holm_bonferroni, paired_user_bootstrap_ci
from slate_basket.io import (
    atomic_output_path, atomic_write_csv, atomic_write_json, atomic_write_parquet, atomic_write_text,
)


@pytest.mark.parametrize(("extension", "write"), [
    ("txt", lambda path: atomic_write_text(path, "hello", exclusive=True)),
    ("json", lambda path: atomic_write_json(path, {"value": 1}, exclusive=True)),
    ("csv", lambda path: atomic_write_csv(path, pd.DataFrame({"value": [1]}), exclusive=True)),
    ("parquet", lambda path: atomic_write_parquet(path, pd.DataFrame({"value": [1]}), exclusive=True)),
])
def test_atomic_exclusive_keeps_existing_bytes(tmp_path, extension, write):
    path = tmp_path / f"sample.{extension}"
    write(path)
    original = path.read_bytes()
    assert original
    with pytest.raises(FileExistsError):
        write(path)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_atomic_failed_write_and_concurrent_publish_leave_no_staging_file(tmp_path):
    path = tmp_path / "out.txt"
    with pytest.raises(FileExistsError), atomic_output_path(path, exclusive=True) as staged:
        staged.write_text("loser")
        atomic_write_text(path, "winner")
    with pytest.raises(RuntimeError), atomic_output_path(path) as staged:
        staged.write_text("partial replacement")
        raise RuntimeError("mock interruption")
    assert path.read_text() == "winner"
    assert list(tmp_path.iterdir()) == [path]


def test_holm_keeps_nan_in_preregistered_family_size():
    assert holm_bonferroni([0.02, float("nan"), 0.04]) == pytest.approx([0.06, float("nan"), 0.08], nan_ok=True)


@pytest.mark.parametrize("invalid", [float("inf"), -float("inf"), -0.01, 1.01])
def test_holm_rejects_invalid_p_values(invalid):
    with pytest.raises(ValueError, match=r"p-values in \[0, 1\]"):
        holm_bonferroni([0.02, float("nan"), invalid])


def test_chunked_bootstrap_matches_unchunked_exactly():
    rng = np.random.default_rng(6)
    a, b = rng.normal(size=(2, 137))
    diff = a - b
    resamples, seed, ci = 247, 577, 0.9
    draws = diff[np.random.default_rng(seed).integers(0, len(diff), size=(resamples, len(diff)))].mean(axis=1)
    alpha = (1.0 - ci) / 2
    lo, hi = np.quantile(draws, [alpha, 1 - alpha])
    assert paired_user_bootstrap_ci(a, b, n_resamples=resamples, seed=seed, ci_level=ci) == {
        "mean": float(diff.mean()), "se": float(draws.std(ddof=1)), "ci_low": float(lo), "ci_high": float(hi),
    }
