#!/usr/bin/env bash
#SBATCH --job-name=recsys-phase3-l5
#SBATCH --partition=gre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --exclude=gpu10,gpu14,gpu15
#SBATCH --output=outputs/logs/phase3-l5-%x-%j.out
#SBATCH --error=outputs/logs/phase3-l5-%x-%j.err
set -euo pipefail

: "${SLURM_JOB_ID:?Submit through Slurm; do not run this pipeline on the login node}"
PROJ="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ ! -f "$PROJ/scripts/09_run_l5_stage.py" ]]; then PROJ="${SLURM_SUBMIT_DIR:?Submit from the repo root}"; fi
cd "$PROJ"

export PYTHONPATH="$PROJ/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME=/guisongxia02/pangchao/wangyihan/.cache/huggingface
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

DATASET="${DATASET:?Set DATASET to complete_journey, online_retail_ii, or instacart}"
case "$DATASET" in
    complete_journey|online_retail_ii) DEFAULT_CAP=0 ;;
    instacart) DEFAULT_CAP=2000 ;;
    *) echo "Unsupported DATASET: $DATASET" >&2; exit 2 ;;
esac
MODEL_DIR="${MODEL_DIR:-data/models/Qwen2.5-1.5B-Instruct}"
MANIFEST="$MODEL_DIR/DOWNLOAD_MANIFEST.json"
if [[ ! -s "$MANIFEST" ]]; then
    printf 'Missing model download manifest: %s\n' "$MANIFEST" >&2
    exit 1
fi

printf 'L5: job=%s dataset=%s seed=%s cap=%s model=%s run_tag=%s\n' \
    "$SLURM_JOB_ID" "$DATASET" "${SEED:-13}" "${MAX_TEST_ORDERS:-$DEFAULT_CAP}" "$MODEL_DIR" "${RUN_TAG:-}"
nvidia-smi
ARGS=(
    --dataset "$DATASET" --seed "${SEED:-13}" --pool-tag="${POOL_TAG:-main_N200}" \
    --model-dir="$MODEL_DIR" --run-tag="${RUN_TAG:-}" \
    --max-test-orders "${MAX_TEST_ORDERS:-$DEFAULT_CAP}" --infer-batch-size "${INFER_BATCH_SIZE:-8}" \
    --cat-train-examples "${CAT_TRAIN_EXAMPLES:-0}" --sid-align-examples "${SID_ALIGN_EXAMPLES:-0}" \
    --sid-align-epochs "${SID_ALIGN_EPOCHS:-2}" --sid-sft-examples "${SID_SFT_EXAMPLES:-0}" --epochs "${EPOCHS:-1}" \
    --train-batch-size "${TRAIN_BATCH_SIZE:-4}" --grad-accum-steps "${GRAD_ACCUM_STEPS:-4}" \
    --learning-rate "${LEARNING_RATE:-2e-4}"
)
if [[ "${INCLUDE_HISTORY_COUNTS:-0}" == 1 ]]; then ARGS+=(--include-history-counts); fi
if [[ "${FORCE_RETRAIN:-0}" == 1 ]]; then ARGS+=(--force-retrain); fi
if [[ -n "${L5_METHODS:-}" ]]; then
    IFS=, read -r -a SELECTED_METHODS <<< "$L5_METHODS"
    ARGS+=(--methods "${SELECTED_METHODS[@]}")
fi
exec .venv/bin/python -u scripts/09_run_l5_stage.py "${ARGS[@]}"
