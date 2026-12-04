#!/usr/bin/env bash
#SBATCH --job-name=recsys-step21-part1
#SBATCH --partition=gre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --exclude=gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu25,gpu43,gpu48
#SBATCH --output=outputs/logs/step21-part1-%j.out
#SBATCH --error=outputs/logs/step21-part1-%j.err
set -euo pipefail

: "${SLURM_JOB_ID:?Run Step 21 on a Slurm compute node}"
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
exec .venv/bin/python -B -u scripts/21_run_l3xl5_and_cj_cd_probe.py "$@"
