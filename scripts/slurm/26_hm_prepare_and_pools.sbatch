#!/usr/bin/env bash
#SBATCH --job-name=recsys-hm-prepare-pools
#SBATCH --partition=gre
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --exclude=gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu25,gpu43,gpu48
#SBATCH --output=outputs/logs/recsys-hm-prepare-pools-%j.out
#SBATCH --error=outputs/logs/recsys-hm-prepare-pools-%j.err

set -euo pipefail
# The host-heavy preprocessing uses the literal SLURM_EXCLUDE_CPU list.
: "${SLURM_JOB_ID:?Run through Slurm, never on the login node}"
cd -- "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"

if (( $# == 0 )); then
    set -- --masks half_basket_main
elif [[ $1 != --masks || $# -lt 2 ]]; then
    echo "Usage: sbatch $0 [--masks MASK [MASK ...]]" >&2
    exit 2
fi
for mask in "${@:2}"; do
    if [[ $mask == -* ]]; then
        echo "Expected a mask ID after --masks, got: $mask" >&2
        exit 2
    fi
done

.venv/bin/python -B -u scripts/01_prepare_data.py --dataset hm_fashion
exec .venv/bin/python -B -u scripts/02_build_candidate_pools.py --dataset hm_fashion --pool-size 200 "$@"
