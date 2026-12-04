#!/usr/bin/env bash
#SBATCH --job-name=recsys-step7-decoder
#SBATCH --partition=gre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --exclude=gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu43,gpu48
#SBATCH --output=outputs/logs/step7-decoder-%j.out
#SBATCH --error=outputs/logs/step7-decoder-%j.err
set -euo pipefail

: "${SLURM_JOB_ID:?Run through Slurm, never on the login node}"
proj="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ ! -f "$proj/scripts/12_run_l5_ablations.py" ]]; then
    proj="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
fi
cd "$proj"
export PYTHONPATH="$proj/src${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
printf 'Step 7 frozen L5 decoder, Slurm job %s\n' "$SLURM_JOB_ID"
.venv/bin/python -B -u scripts/12_run_l5_ablations.py --mode decoder_decomp "$@"
EXPCTL_SLURM_JOB_ID="$SLURM_JOB_ID" .venv/bin/python -B scripts/12_run_l5_ablations.py \
    --mode decoder_decomp --verify-only "$@"
