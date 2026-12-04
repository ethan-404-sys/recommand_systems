#!/usr/bin/env bash
#SBATCH --job-name=step9-ar-eval
#SBATCH --partition=gre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --exclude=gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu43,gpu48
#SBATCH --output=outputs/logs/step9-ar-eval-%j.out
#SBATCH --error=outputs/logs/step9-ar-eval-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Run Step 9 evaluation through Slurm}"
proj="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ ! -f "$proj/scripts/17_run_ar_mechanisms.py" ]]; then
    proj="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
fi
cd "$proj"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

dataset="${1:?Pass dataset as the first argument}"
scope="${2:-eval}"
case "$scope" in
    eval)
        modes=(table9b_tost fig8_frontiers fig9_dependence)
        if [[ "$dataset" != complete_journey ]]; then
            modes=(table9a_eval "${modes[@]}")
        fi ;;
    table9a_eval|table9b_tost|fig8_frontiers|fig9_dependence) modes=("$scope") ;;
    *) printf 'Unknown Step 9 eval scope: %s\n' "$scope" >&2; exit 2 ;;
esac
for mode in "${modes[@]}"; do
    .venv/bin/python -B -u scripts/17_run_ar_mechanisms.py --dataset "$dataset" --mode "$mode"
done
EXPCTL_SLURM_JOB_ID="$SLURM_JOB_ID" /usr/bin/python3 -B scripts/17_run_ar_mechanisms.py \
    --dataset "$dataset" --mode verify-only --receipt-for "$scope"
