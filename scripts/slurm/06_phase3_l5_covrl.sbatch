#!/usr/bin/env bash
#SBATCH --job-name=recsys-phase3-l5-covrl
#SBATCH --partition=gre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --exclude=gpu10,gpu14,gpu15
#SBATCH --output=outputs/logs/phase3-l5-covrl-%x-%j.out
#SBATCH --error=outputs/logs/phase3-l5-covrl-%x-%j.err
set -euo pipefail

: "${SLURM_JOB_ID:?Submit through Slurm; do not run training on the login node}"
PROJ="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ ! -f "$PROJ/scripts/10_run_l5_covrl.py" ]]; then
    PROJ="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
fi
cd "$PROJ"
export PYTHONPATH="$PROJ/src${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
printf 'CovRL Slurm job %s\n' "$SLURM_JOB_ID"
nvidia-smi
exec .venv/bin/python -B -u scripts/10_run_l5_covrl.py "$@"
