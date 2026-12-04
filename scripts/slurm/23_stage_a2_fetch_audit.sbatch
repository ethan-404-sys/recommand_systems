#!/usr/bin/env bash
#SBATCH --job-name=recsys-stage-a2
#SBATCH --partition=gre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --exclude=gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu25,gpu43,gpu48
#SBATCH --output=outputs/logs/stage-a2-fetch-audit-%j.out
#SBATCH --error=outputs/logs/stage-a2-fetch-audit-%j.err

set +x
set -euo pipefail
: "${SLURM_JOB_ID:?Run through Slurm, never on the login node}"
cd -- "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
test -f scripts/23_stage_a_fetch_and_audit_datasets.py

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY http_proxy https_proxy all_proxy no_proxy
export HF_HOME=/guisongxia02/pangchao/wangyihan/.cache/huggingface
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"

scratch="$PWD/data/raw/_audit_scratch"
if [[ -n "${SLURM_TMPDIR:-}" && -d "$SLURM_TMPDIR" && -w "$SLURM_TMPDIR" ]] &&
   available_bytes="$(df -PB1 -- "$SLURM_TMPDIR" 2>/dev/null | awk 'NR == 2 { print $4 }')" &&
   [[ "$available_bytes" =~ ^[0-9]+$ ]] &&
   (( available_bytes >= 60 * 1024 * 1024 * 1024 )); then
    scratch="$SLURM_TMPDIR"
fi
mkdir -p -- "$scratch"
export SQLITE_TMPDIR="$scratch"
exec .venv/bin/python -B -u scripts/23_stage_a_fetch_and_audit_datasets.py \
    --scratch-dir "$scratch" \
    --kaggle-token-path /guisongxia01/pangchao/wangyihan/.config/wangyihan/kaggle/access_token \
    --hf-token-path /guisongxia01/pangchao/wangyihan/.config/wangyihan/hf_access_token \
    "$@"
