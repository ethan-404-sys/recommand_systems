#!/usr/bin/env bash
#SBATCH --job-name=recsys-phase4-l5-ablations
#SBATCH --partition=gre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --exclude=gpu06,gpu10,gpu14,gpu15,gpu43
#SBATCH --output=outputs/logs/phase4-l5-ablations-%j.out
#SBATCH --error=outputs/logs/phase4-l5-ablations-%j.err
set -euo pipefail

: "${SLURM_JOB_ID:?Run through Slurm, never on the login node}"
PROJ="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ ! -f "$PROJ/scripts/12_run_l5_ablations.py" ]]; then
    PROJ="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
fi
cd "$PROJ"
export PYTHONPATH="$PROJ/src${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
printf 'Step 4 Table 10 Slurm job %s\n' "$SLURM_JOB_ID"
exec .venv/bin/python -B -u scripts/12_run_l5_ablations.py "$@"
