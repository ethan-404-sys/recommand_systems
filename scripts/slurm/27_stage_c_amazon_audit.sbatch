#!/usr/bin/env bash
#SBATCH --job-name=stage-c-amazon-audit
#SBATCH --partition=gre
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --exclude=gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu25,gpu43,gpu48
#SBATCH --output=outputs/logs/stage-c-amazon-audit-%j.out
#SBATCH --error=outputs/logs/stage-c-amazon-audit-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Run through Slurm, never on the login node}"
cd -- "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source scripts/slurm/cluster_defaults.env
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
exec .venv/bin/python -B -u scripts/27_stage_c_amazon_relational.py --mode audit_join "$@"
