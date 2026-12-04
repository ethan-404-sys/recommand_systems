#!/usr/bin/env bash
#SBATCH --job-name=recsys-phase5-sec9
#SBATCH --partition=gre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --exclude=gpu06,gpu10,gpu14,gpu15,gpu43
#SBATCH --output=outputs/logs/phase5-sec9-%j.out
#SBATCH --error=outputs/logs/phase5-sec9-%j.err
set -euo pipefail

: "${SLURM_JOB_ID:?Run through Slurm, never on the login node}"
PROJ="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ ! -f "$PROJ/scripts/13_run_sec9_robustness.py" ]]; then
    PROJ="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
fi
cd "$PROJ"
export PYTHONPATH="$PROJ/src${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
printf 'Section 9 Table 11 Slurm job %s\n' "$SLURM_JOB_ID"
for arg in "$@"; do
    if [[ "$arg" == --assemble-table11 ]]; then
        /usr/bin/python3 -B -u scripts/13_run_sec9_robustness.py "$@"
        exec /usr/bin/python3 -B -u scripts/13_run_sec9_robustness.py --verify-only "$@"
    fi
done
.venv/bin/python -B -u scripts/13_run_sec9_robustness.py --workers "${SLURM_CPUS_PER_TASK:-1}" "$@"
exec /usr/bin/python3 -B -u scripts/13_run_sec9_robustness.py --verify-only --expected-job-id "$SLURM_JOB_ID" "$@"
