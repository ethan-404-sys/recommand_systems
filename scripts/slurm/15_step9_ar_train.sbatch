#!/usr/bin/env bash
#SBATCH --job-name=step9-ar-train
#SBATCH --partition=gre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --exclude=gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu43,gpu48
#SBATCH --output=outputs/logs/step9-ar-train-%j.out
#SBATCH --error=outputs/logs/step9-ar-train-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Run Step 9 training through Slurm}"
proj="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ ! -f "$proj/scripts/17_run_ar_mechanisms.py" ]]; then
    proj="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
fi
cd "$proj"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
.venv/bin/python -B -u scripts/17_run_ar_mechanisms.py --mode train_ablations "$@"
EXPCTL_SLURM_JOB_ID="$SLURM_JOB_ID" /usr/bin/python3 -B scripts/17_run_ar_mechanisms.py \
    --mode verify-only --receipt-for train_ablations "$@"
