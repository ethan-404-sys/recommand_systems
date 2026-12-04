#!/usr/bin/env bash
#SBATCH --job-name=recsys-step8-tables
#SBATCH --partition=gre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --exclude=gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu43,gpu48
#SBATCH --output=outputs/logs/step8-tables-%j.out
#SBATCH --error=outputs/logs/step8-tables-%j.err
set -euo pipefail
: "${SLURM_JOB_ID:?Run through Slurm, never on the login node}"
proj="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ ! -f "$proj/scripts/07_build_figures_tables.py" ]]; then
    proj="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
fi
cd "$proj"
export MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
exec .venv/bin/python -B -u scripts/07_build_figures_tables.py "$@"
