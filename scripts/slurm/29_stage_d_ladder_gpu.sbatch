#!/usr/bin/env bash
#SBATCH --job-name=stage-d-ladder
#SBATCH --partition=gre
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --exclude=gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu43,gpu48
#SBATCH --output=outputs/logs/stage-d-ladder-%j.out
#SBATCH --error=outputs/logs/stage-d-ladder-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Run through Slurm, never on the login node}"
cd -- "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source scripts/slurm/cluster_defaults.env
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
stage_args=("$@" --mode ladder --device cuda --threads "$OMP_NUM_THREADS")
.venv/bin/python -B -u scripts/29_stage_d_genrec_and_ladder.py "${stage_args[@]}"
exec .venv/bin/python -B scripts/29_stage_d_genrec_and_ladder.py --verify-receipt "${stage_args[@]}"
