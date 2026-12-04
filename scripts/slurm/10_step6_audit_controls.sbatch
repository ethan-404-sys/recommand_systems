#!/usr/bin/env bash
#SBATCH --job-name=recsys-step6-audit
#SBATCH --partition=gre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --exclude=gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu43,gpu48
#SBATCH --output=outputs/logs/step6-audit-%j.out
#SBATCH --error=outputs/logs/step6-audit-%j.err
set -euo pipefail

: "${SLURM_JOB_ID:?Run through Slurm, never on the login node}"
PROJ="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ ! -f "$PROJ/scripts/14_audit_controls.py" ]]; then
    PROJ="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
fi
cd "$PROJ"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS" OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
printf 'Step 6 audit controls Slurm job %s\n' "$SLURM_JOB_ID"
exec "${STEP6_PYTHON:-.venv/bin/python}" -B -u scripts/14_audit_controls.py "$@"
