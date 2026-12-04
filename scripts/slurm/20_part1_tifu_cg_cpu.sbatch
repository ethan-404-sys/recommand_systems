#!/usr/bin/env bash
#SBATCH --job-name=recsys-tifu-cg-cpu
#SBATCH --partition=gre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --exclude=gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu25,gpu43,gpu48
#SBATCH --output=outputs/logs/tifu-cg-cpu-%j.out
#SBATCH --error=outputs/logs/tifu-cg-cpu-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Run through Slurm, never on the login node}"
PROJ="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ ! -f "$PROJ/scripts/20_run_tifu_cg_probe.py" ]]; then
    PROJ="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
fi
cd "$PROJ"
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PROJ/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
exec .venv/bin/python -B -u scripts/20_run_tifu_cg_probe.py "$@"
