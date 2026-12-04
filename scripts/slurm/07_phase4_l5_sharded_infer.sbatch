#!/usr/bin/env bash
#SBATCH --job-name=recsys-phase4-l5-sharded
#SBATCH --partition=gre
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --exclude=gpu06,gpu10,gpu14,gpu15,gpu43
#SBATCH --output=outputs/logs/phase4-l5-sharded-%j.out
#SBATCH --error=outputs/logs/phase4-l5-sharded-%j.err
set -euo pipefail

: "${SLURM_JOB_ID:?Run through Slurm, never on the login node}"
PROJ="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ ! -f "$PROJ/scripts/11_run_l5_sharded_infer.py" ]]; then
    PROJ="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
fi
cd "$PROJ"
export PYTHONPATH="$PROJ/src${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
NUM_SHARDS="${SLURM_NTASKS:?Allocate one task per shard}"
CPUS="${SLURM_CPUS_PER_TASK:?Allocate CPUs per shard}"
printf 'Step 4 Slurm job %s: %s GPUs/shards; merge follows all successful tasks\n' "$SLURM_JOB_ID" "$NUM_SHARDS"
ARGS=(--num-shards "$NUM_SHARDS" --same-job-shards "$@")
srun --ntasks="$NUM_SHARDS" --cpus-per-task="$CPUS" --gpus-per-task=1 --gpu-bind=single:1 \
    --kill-on-bad-exit=1 --label bash -c '
    exec .venv/bin/python -B -u scripts/11_run_l5_sharded_infer.py --shard-idx "$SLURM_PROCID" "$@"
' phase4-shard "${ARGS[@]}"

# The blocking srun is local to this allocation. A failed shard stops the job.
export CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS="$CPUS" MKL_NUM_THREADS="$CPUS"
exec .venv/bin/python -B -u scripts/11_run_l5_sharded_infer.py --merge-shards "${ARGS[@]}"
