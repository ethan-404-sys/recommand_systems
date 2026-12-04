"""Exercise RQ1 submission and preflight without Slurm, CUDA, or real artifacts."""

import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
SLURM = Path("scripts/slurm")
JOB = SLURM / "02_rq1_gpu_pipeline.sbatch"
SUBMIT = SLURM / "submit_rq1_expctl.sh"
SLATES = Path("outputs/slates/complete_journey")
CHECKPOINTS = Path("outputs/checkpoints/complete_journey")
PHASE1 = SLATES / "slates_phase1_main_N200_seed29.parquet"
PHASE2 = SLATES / "slates_phase2_main_N200_seed29.parquet"
AR = CHECKPOINTS / "ar_gen_seed29.pt"


@pytest.fixture
def rq1(tmp_path):
    job = tmp_path / JOB
    job.parent.mkdir(parents=True)
    body, replaced = re.subn(r"^PROJ=.*$", lambda _: f'PROJ="{tmp_path}"', (ROOT / JOB).read_text(), flags=re.MULTILINE)
    assert replaced == 1  # Never execute the copied job with the production root.
    job.write_text(body)
    shutil.copyfile(ROOT / SUBMIT, tmp_path / SUBMIT)
    for relative, body in ((".venv/bin/python", 'printf "python %s\\n" "$*"'),
                           ("bin/nvidia-smi", 'echo "mock nvidia-smi"')):
        mock = tmp_path / relative
        mock.parent.mkdir(parents=True, exist_ok=True)
        mock.write_text(f"#!/bin/bash\n{body}\n")
        mock.chmod(0o755)
    for relative in (SLATES, CHECKPOINTS):
        (tmp_path / relative).mkdir(parents=True)

    def run(script=JOB, *args, **options):
        env = {**os.environ, "DATASET": "complete_journey", "SEED": "29", "POOL_TAG": "main_N200",
               "SKIP_QQ": "1", "SLATES_TAG": "", "ALLOW_OVERWRITE_FROZEN": "",
               "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", **options}
        return subprocess.run(["bash", str(tmp_path / script), *args], cwd=tmp_path, env=env,
                              check=False, capture_output=True, text=True, timeout=15)

    return run


@pytest.mark.parametrize("artifact", [
    PHASE1, SLATES / "slates_main_N200_seed29_phase1.parquet", CHECKPOINTS / "bct_seed29.pt",
    CHECKPOINTS / "sasrec_seed29.pt", CHECKPOINTS / "type_then_item.pkl",
])
def test_rq1_preflight_refuses_existing_targets_before_work(tmp_path, rq1, artifact):
    path = tmp_path / artifact
    path.write_bytes(b"frozen")
    result = rq1(ALLOW_OVERWRITE_FROZEN="yes")
    assert result.returncode == 1
    assert str(path) in result.stderr and "ALLOW_OVERWRITE_FROZEN=1" in result.stderr
    assert "Step 1" not in result.stdout and "python" not in result.stdout
    assert path.read_bytes() == b"frozen"


def test_rq1_does_not_switch_to_phase2_even_with_ar_checkpoint(tmp_path, rq1):
    for artifact in (AR, PHASE2):
        (tmp_path / artifact).write_bytes(b"frozen")
    default = rq1()
    assert default.returncode == 0 and "--slates-tag phase1" in default.stdout
    assert "--slates-tag phase2" not in default.stdout
    blocked = rq1(SLATES_TAG="phase2")
    assert blocked.returncode == 1 and str(PHASE2) in blocked.stderr
    allowed = rq1(SLATES_TAG="phase2", ALLOW_OVERWRITE_FROZEN="1")
    assert allowed.returncode == 0 and "--slates-tag phase2" in allowed.stdout
    assert (tmp_path / PHASE2).read_bytes() == b"frozen"  # The runner was mocked.


def test_rq1_submit_wrapper_keeps_explicit_tag_and_overwrite_opt_in(tmp_path, rq1):
    (tmp_path / AR).touch()
    args = (SUBMIT, "--dataset", "complete_journey", "--seed", "29", "--dry-run")
    default = rq1(*args)
    assert default.returncode == 0 and 'export SLATES_TAG="phase1"' in default.stdout
    assert 'export ALLOW_OVERWRITE_FROZEN="0"' in default.stdout
    explicit = rq1(*args, SLATES_TAG="phase2", ALLOW_OVERWRITE_FROZEN="1")
    assert explicit.returncode == 0 and 'export SLATES_TAG="phase2"' in explicit.stdout
    assert 'export ALLOW_OVERWRITE_FROZEN="1"' in explicit.stdout
