#!/usr/bin/env bash
#SBATCH --job-name=recsys-step10b-fig10
#SBATCH --partition=gre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --exclude=gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu43,gpu48
#SBATCH --output=outputs/logs/step10b-fig10-%j.out
#SBATCH --error=outputs/logs/step10b-fig10-%j.err
set -euo pipefail

: "${SLURM_JOB_ID:?Run Fig. 10 on a Slurm compute node}"
proj="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ ! -f "$proj/scripts/18_run_sid_modality_and_fig10.py" ]]; then
    proj="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
fi
cd "$proj"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export PYTORCH_ALLOC_CONF=expandable_segments:True MPLBACKEND=Agg
exec .venv/bin/python -B -u scripts/18_run_sid_modality_and_fig10.py --mode fig10_benchmark "$@"
