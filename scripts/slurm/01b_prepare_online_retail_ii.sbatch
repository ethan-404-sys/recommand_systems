#!/usr/bin/env bash
#SBATCH --job-name=recsys-prep-or2
#SBATCH --partition=gre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --exclude=gpu10,gpu14,gpu15
#SBATCH --output=/guisongxia02/pangchao/wangyihan/recommand_systems/outputs/logs/prep-or2-%j.out
#SBATCH --error=/guisongxia02/pangchao/wangyihan/recommand_systems/outputs/logs/prep-or2-%j.err
set -euo pipefail

: "${SLURM_JOB_ID:?Submit through Slurm; do not preprocess on the login node}"
# Slurm spools this script outside the checkout; submit it from the repo root.
PROJ="${SLURM_SUBMIT_DIR:?Submit from the repo root}"
cd "$PROJ"
export PYTHONPATH="$PROJ/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME=/guisongxia02/pangchao/wangyihan/.cache/huggingface
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

PYTHON=.venv/bin/python
printf '=== [%s] Node=%s Job=%s ===\n' "$(date -u +%FT%TZ)" "$(hostname -s)" "$SLURM_JOB_ID"
nvidia-smi
"$PYTHON" -c "
import importlib
for pkg in ['torch', 'transformers', 'peft', 'trl', 'accelerate', 'sklearn']:
    try:
        m = importlib.import_module(pkg)
        print(f'pkg {pkg}: {getattr(m, \"__version__\", \"ok\")}')
    except Exception as e:
        print(f'pkg {pkg}: MISSING ({e})')
"
"$PYTHON" -B scripts/verify_repo.py
"$PYTHON" -m pytest -q tests
"$PYTHON" -u scripts/01_prepare_data.py --datasets online_retail_ii
"$PYTHON" -m slate_basket.verify data --dataset online_retail_ii
