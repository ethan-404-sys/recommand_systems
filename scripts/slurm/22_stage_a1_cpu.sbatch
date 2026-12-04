#!/usr/bin/env bash
#SBATCH --job-name=recsys-stage-a1
#SBATCH --partition=gre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --exclude=gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu25,gpu43,gpu48
#SBATCH --output=outputs/logs/recsys-stage-a1-%j.out
#SBATCH --error=outputs/logs/recsys-stage-a1-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Run through Slurm, never on the login node}"
PROJ="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
cd "$PROJ"
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PROJ/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
exec .venv/bin/python -B -u scripts/22_stage_a_recompute_ndcg_funnel_taxonomy.py "$@"
