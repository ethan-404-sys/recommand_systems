#!/bin/bash
#SBATCH --job-name=recsys-stage-e-steam
#SBATCH --partition=gre
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --exclude=gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu25,gpu43,gpu48
#SBATCH --output=outputs/logs/recsys-stage-e-steam-%j.out
#SBATCH --error=outputs/logs/recsys-stage-e-steam-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Run through Slurm, never on the login node}"
cd -- "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source scripts/slurm/cluster_defaults.env
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec .venv/bin/python -B scripts/28_stage_e_steam_bundle.py "$@"
