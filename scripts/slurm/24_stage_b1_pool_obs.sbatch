#!/usr/bin/env bash
#SBATCH --job-name=recsys-stage-b1
#SBATCH --partition=gre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --exclude=gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu25,gpu43,gpu48
#SBATCH --output=outputs/logs/recsys-stage-b1-%j.out
#SBATCH --error=outputs/logs/recsys-stage-b1-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Run through Slurm, never on the login node}"
PROJ="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
cd "$PROJ"
export PYTHONPATH="$PROJ/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True

# For expctl submit --standalone, a per-task thin sbatch wrapper can carry the
# allocation directives and exec this script with explicit arguments (or export
# STAGE_B1_EXTRA_ARGS for simple whitespace-separated tokens). No shell quoting
# or expansion is interpreted in the environment fallback.
if (( $# == 0 )) && [[ -n "${STAGE_B1_EXTRA_ARGS:-}" ]]; then
    extra_args=()
    IFS=$' \t\n' read -r -d '' -a extra_args <<< "$STAGE_B1_EXTRA_ARGS" || true
    set -- "${extra_args[@]}"
fi
exec .venv/bin/python -B -u scripts/24_stage_b_pool_and_obs_sweep.py "$@"
