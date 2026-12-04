#!/usr/bin/env bash
#SBATCH --job-name=recsys-stage-b2
#SBATCH --partition=gre
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --exclude=gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu43,gpu48
#SBATCH --output=outputs/logs/recsys-stage-b2-%j.out
#SBATCH --error=outputs/logs/recsys-stage-b2-%j.err
set -euo pipefail

# Keep the literal #SBATCH exclusion in sync with SLURM_EXCLUDE_GPU.
: "${SLURM_JOB_ID:?Run through Slurm, never on the login node}"
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
# Default-walltime jobs should request one task. For expctl wrappers with
# no positional arguments, use a whitespace-delimited flag list (no shell eval).
if (( $# == 0 )) && [[ -n ${STAGE_B2_EXTRA_ARGS:-} ]]; then
    read -r -a extra_args <<< "$STAGE_B2_EXTRA_ARGS"
    set -- "${extra_args[@]}"
fi
exec .venv/bin/python -B -u scripts/25_stage_b_rq5_plugins_and_speculative.py "$@"
