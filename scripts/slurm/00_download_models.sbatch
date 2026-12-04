#!/usr/bin/env bash
#SBATCH --job-name=recsys-dl-models
#SBATCH --partition=gre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --exclude=gpu10,gpu14,gpu15
#SBATCH --output=/guisongxia02/pangchao/wangyihan/recommand_systems/outputs/logs/recsys-dl-models-%j.out
#SBATCH --error=/guisongxia02/pangchao/wangyihan/recommand_systems/outputs/logs/recsys-dl-models-%j.err
set -euo pipefail

: "${SLURM_JOB_ID:?Submit through Slurm; do not download large models on the login node}"
PROJ="/guisongxia02/pangchao/wangyihan/recommand_systems"
cd "$PROJ"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY http_proxy https_proxy all_proxy no_proxy
export HF_HOME="/guisongxia02/pangchao/wangyihan/.cache/huggingface"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_HUB_DOWNLOAD_TIMEOUT=180

printf '=== [%s] Node=%s Job=%s ===\n' "$(date -u +%FT%TZ)" "$(hostname -s)" "$SLURM_JOB_ID"
ONLY_ARGS=()
if [[ -n "${ONLY_MODEL:-}" ]]; then
    ONLY_ARGS=(--only "$ONLY_MODEL")
fi
.venv/bin/python -u scripts/download_hf_models.py \
    --models-root /guisongxia02/pangchao/wangyihan/models \
    --link-dir "$PROJ/data/models" \
    --endpoint https://hf-mirror.com \
    --max-workers 2 \
    "${ONLY_ARGS[@]}" "$@"
