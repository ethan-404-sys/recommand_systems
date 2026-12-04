#!/usr/bin/env bash
#SBATCH --job-name=recsys-step8-l5
#SBATCH --partition=gre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --exclude=gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu43,gpu48
#SBATCH --output=outputs/logs/step8-l5-%j.out
#SBATCH --error=outputs/logs/step8-l5-%j.err
set -euo pipefail
: "${SLURM_JOB_ID:?Run through Slurm, never on the login node}"
proj="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ ! -f "$proj/scripts/15_step8_l5_gaps_and_probe.py" ]]; then
    proj="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
fi
cd "$proj"
export TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
tasks="${SLURM_NTASKS:-1}"
cpus="${SLURM_CPUS_PER_TASK:-1}"
if [[ "$tasks" == 1 ]]; then
    exec .venv/bin/python -B -u scripts/15_step8_l5_gaps_and_probe.py "$@"
fi
srun --ntasks="$tasks" --cpus-per-task="$cpus" --gpus-per-task=1 --gpu-bind=single:1 \
    --kill-on-bad-exit=1 --label bash -c '
    exec .venv/bin/python -B -u scripts/15_step8_l5_gaps_and_probe.py --shard-idx "$SLURM_PROCID" "$@"
' step8-shard --num-shards "$tasks" "$@"

# Only merge after every GPU task exits successfully. No model weights are loaded here.
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS="$cpus" MKL_NUM_THREADS="$cpus"
exec .venv/bin/python -B -u scripts/15_step8_l5_gaps_and_probe.py --num-shards "$tasks" --merge-shards "$@"
