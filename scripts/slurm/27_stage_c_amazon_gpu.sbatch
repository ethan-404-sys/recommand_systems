#!/usr/bin/env bash
#SBATCH --job-name=stage-c-amazon-gpu
#SBATCH --partition=gre
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --exclude=gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu43,gpu48
#SBATCH --output=outputs/logs/stage-c-amazon-gpu-%j.out
#SBATCH --error=outputs/logs/stage-c-amazon-gpu-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Run through Slurm, never on the login node}"
cd -- "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source scripts/slurm/cluster_defaults.env
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
exec .venv/bin/python -B -u scripts/27_stage_c_amazon_relational.py --mode eval_bridge --device cuda \
    --threads "$OMP_NUM_THREADS" "$@"
