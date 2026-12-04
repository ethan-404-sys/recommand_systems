#!/usr/bin/env bash
#SBATCH --job-name=recsys-part1-packager
#SBATCH --partition=gre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --exclude=gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu25,gpu43,gpu48
#SBATCH --output=outputs/logs/recsys-part1-packager-%j.out
#SBATCH --error=outputs/logs/recsys-part1-packager-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Run through Slurm, never on the login node}"
proj="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ ! -f "$proj/scripts/19_package_manuscript_assets.py" ]]; then
    proj="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
fi
cd "$proj"
export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg OMP_NUM_THREADS=1
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
.venv/bin/python -B -u scripts/19_package_manuscript_assets.py "$@"
# Step 8 is a prior allocation, so verify its original receipt outside the
# current job-ID check. Its only permitted replacements are the Fig. 5/C.3 bundle.
env -u SLURM_JOB_ID -u EXPCTL_SLURM_JOB_ID \
    .venv/bin/python -B scripts/07_build_figures_tables.py --verify-only --dataset all
