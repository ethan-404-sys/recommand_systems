#!/usr/bin/env bash
# Usage: bash scripts/slurm/submit_phase3_l5_covrl_expctl.sh --dataset DATASET --sft-checkpoint DIR --run-tag TAG
#        [--l5-sft-slates FILE] [--model-dir DIR] [--seed 13] [--pool-tag main_N200] [--max-test-orders 0|2000]
#        [--rl-train-examples 2000] [--num-generations 4] [--kl-beta .04] [--lr 5e-6] [--epochs 1] [--infer-batch-size 16]
#        [--mem SIZE] [--time TIME] [--exclude gpu10,gpu14,gpu15] [--standalone] [--skip-local-tests] [--dry-run]
set -euo pipefail

PROJ="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$PROJ/scripts/slurm/cluster_defaults.env"
DATASET="" SFT_CHECKPOINT="" RUN_TAG="" SFT_SLATES="" CAP=""
SEED=13 POOL_TAG=main_N200 MODEL_DIR=data/models/Qwen2.5-1.5B-Instruct
TRAIN_EXAMPLES=2000 GENERATIONS=4 BETA=0.04 LR=5e-6 EPOCHS=1 INFER_BATCH=16
MEM="" WALLTIME="" EXCLUDE="$SLURM_EXCLUDE_GPU"
DRY_RUN=0 STANDALONE=0 SKIP_LOCAL_TESTS=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dataset) DATASET="${2:?Missing dataset}" ;;
        --sft-checkpoint) SFT_CHECKPOINT="${2:?Missing SFT checkpoint}" ;;
        --run-tag) RUN_TAG="${2:?Missing run tag}" ;;
        --l5-sft-slates) SFT_SLATES="${2:?Missing stored SFT slates}" ;;
        --model-dir) MODEL_DIR="${2:?Missing model directory}" ;;
        --seed) SEED="${2:?Missing seed}" ;;
        --pool-tag) POOL_TAG="${2:?Missing pool tag}" ;;
        --max-test-orders) CAP="${2:?Missing cohort cap}" ;;
        --rl-train-examples) TRAIN_EXAMPLES="${2:?Missing training budget}" ;;
        --num-generations) GENERATIONS="${2:?Missing number of generations}" ;;
        --kl-beta) BETA="${2:?Missing KL beta}" ;;
        --lr) LR="${2:?Missing learning rate}" ;;
        --epochs) EPOCHS="${2:?Missing epochs}" ;;
        --infer-batch-size) INFER_BATCH="${2:?Missing inference batch size}" ;;
        --mem) MEM="${2:?Missing memory request}" ;;
        --time) WALLTIME="${2:?Missing wall time}" ;;
        --exclude) EXCLUDE="${2?Missing exclude list}" ;;
        --standalone) STANDALONE=1; shift; continue ;;
        --dry-run) DRY_RUN=1; shift; continue ;;
        --skip-local-tests) SKIP_LOCAL_TESTS=1; shift; continue ;;
        -h|--help) sed -n '2,5p' "$0"; exit 0 ;;
        *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
    esac
    shift 2
done

case "$DATASET" in
    complete_journey) SHORT=cj; CAP="${CAP:-0}"; CPUS=2; MEM="${MEM:-12G}"; WALLTIME="${WALLTIME:-04:00:00}" ;;
    online_retail_ii) SHORT=or2; CAP="${CAP:-0}"; CPUS=2; MEM="${MEM:-16G}"; WALLTIME="${WALLTIME:-04:00:00}" ;;
    instacart) SHORT=ic; CAP="${CAP:-2000}"; CPUS=4; MEM="${MEM:-32G}"; WALLTIME="${WALLTIME:-06:00:00}" ;;
    *) echo 'Use --dataset complete_journey, online_retail_ii, or instacart' >&2; exit 2 ;;
esac
if [[ -z "$SFT_CHECKPOINT" || ! "$RUN_TAG" =~ ^[A-Za-z0-9_-]+$ || ! "$POOL_TAG" =~ ^[A-Za-z0-9_-]+$ \
    || ! "$CAP" =~ ^(0|2000)$ || ! "$SEED" =~ ^(0|[1-9][0-9]*)$ || ! "$TRAIN_EXAMPLES" =~ ^(0|[1-9][0-9]*)$ \
    || ! "$GENERATIONS" =~ ^([2-9]|[1-9][0-9]+)$ || ! "$EPOCHS" =~ ^[1-9][0-9]*$ \
    || ! "$INFER_BATCH" =~ ^[1-9][0-9]*$ || ! "$EXCLUDE" =~ ^[A-Za-z0-9_,-]*$ \
    || ! "$MEM" =~ ^[1-9][0-9]*[KkMmGgTt]?$ || ! "$WALLTIME" =~ ^[0-9]+(-[0-9]+)?(:[0-9]+){0,2}$ ]]; then
    echo 'Missing SFT checkpoint or invalid tag, cohort cap, budget, or Slurm resource' >&2; exit 2
fi
if ! /usr/bin/python3 -B -c 'import math, sys; lr, beta = map(float, sys.argv[1:]); sys.exit(not (math.isfinite(lr) and lr > 0 and math.isfinite(beta) and beta >= 0))' "$LR" "$BETA"; then
    echo 'Learning rate must be finite and positive; KL beta finite and nonnegative' >&2; exit 2
fi

EXP_NAME="recsys-phase3-l5-covrl-${SHORT}-s${SEED}-n${CAP}-${RUN_TAG}"
LOG_DIR="$PROJ/outputs/logs"
GEN_SBATCH="$LOG_DIR/generated_sbatch/${EXP_NAME}.sbatch"
TEMPLATE="$PROJ/scripts/slurm/06_phase3_l5_covrl.sbatch"
RECEIPT_ARGS=(--dataset "$DATASET" --seed "$SEED" --pool-tag="$POOL_TAG" --run-tag="$RUN_TAG"
              --max-test-orders "$CAP" --sft-checkpoint="$SFT_CHECKPOINT")
if [[ -n "$SFT_SLATES" ]]; then RECEIPT_ARGS+=(--l5-sft-slates="$SFT_SLATES"); fi
RUN_ARGS=("${RECEIPT_ARGS[@]}" --model-dir="$MODEL_DIR" --rl-train-examples "$TRAIN_EXAMPLES"
          --num-generations "$GENERATIONS" --kl-beta "$BETA" --lr "$LR" --epochs "$EPOCHS"
          --infer-batch-size "$INFER_BATCH")
printf -v METRICS_CMD 'export PYTHONPATH=%q"${PYTHONPATH:+:$PYTHONPATH}"; .venv/bin/python -B scripts/10_run_l5_covrl.py --verify-only' "$PROJ/src"
printf -v RECEIPT_SUFFIX ' %q' "${RECEIPT_ARGS[@]}"
METRICS_CMD+="$RECEIPT_SUFFIX"
ON_SUCCESS="Ack the event and run $METRICS_CMD. Report paired Recall@10/CatCov@10 deltas and intervals, Appendix C.1, audit and measured latency. Hand off without auto-submitting follow-ups."
ON_FAIL='Ack the event, check CovRL stdout/stderr and the first failed gate. Check the original SFT checkpoint, frozen cohort and store. Never reuse an old receipt; stop after two failed fixes.'
CMD=(/usr/bin/python3 /persist_data/home/guisongxia/bin/expctl submit
     --script "$GEN_SBATCH" --name "$EXP_NAME" --workdir "$PROJ" --metrics-cmd "$METRICS_CMD"
     --on-success "$ON_SUCCESS" --on-fail "$ON_FAIL")
if [[ "$STANDALONE" == 1 ]]; then CMD+=(--standalone); fi

render_sbatch() {
    local line
    while IFS= read -r line; do
        case "$line" in
            '#SBATCH --job-name='*) printf '#SBATCH --job-name=%s\n' "$EXP_NAME" ;;
            '#SBATCH --exclude='*) if [[ -n "$EXCLUDE" ]]; then printf '#SBATCH --exclude=%s\n' "$EXCLUDE"; fi ;;
            '#SBATCH --cpus-per-task='*) printf '#SBATCH --cpus-per-task=%s\n' "$CPUS" ;;
            '#SBATCH --mem='*) printf '#SBATCH --mem=%s\n' "$MEM" ;;
            '#SBATCH --time='*) printf '#SBATCH --time=%s\n' "$WALLTIME" ;;
            '#SBATCH --output='*) printf '#SBATCH --output=%s/%s-%%j.out\n' "$LOG_DIR" "$EXP_NAME" ;;
            '#SBATCH --error='*) printf '#SBATCH --error=%s/%s-%%j.err\n' "$LOG_DIR" "$EXP_NAME" ;;
            '#!'*|'#SBATCH '*) printf '%s\n' "$line" ;;
            *) break ;;
        esac
    done < "$TEMPLATE"
    printf 'exec bash %q' "$TEMPLATE"
    printf ' %q' "${RUN_ARGS[@]}"
    printf '\n'
}

cd "$PROJ"
if [[ "$DRY_RUN" == 1 ]]; then
    render_sbatch
    printf 'Receipt: %s\n' "$METRICS_CMD" >&2
    printf '%q ' "${CMD[@]}"
    printf '\n'
    exit 0
fi
if [[ ! -s "$MODEL_DIR/config.json" || ! -s "$SFT_CHECKPOINT/slate_config.json" \
    || ! -s "$SFT_CHECKPOINT/adapter_config.json" || ! -s "$SFT_CHECKPOINT/adapter_model.safetensors" \
    || ( -n "$SFT_SLATES" && ! -s "$SFT_SLATES" ) ]]; then
    echo 'Missing local base model, SFT checkpoint, or requested Step 2 slate file' >&2; exit 1
fi
export PYTHONPATH="$PROJ/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ "$SKIP_LOCAL_TESTS" == 1 ]]; then
    /usr/bin/python3 -B scripts/verify_repo.py --skip-imports
else
    .venv/bin/python -B scripts/verify_repo.py
    .venv/bin/pytest -q -o cache_dir=/tmp/pytest_cache tests
fi
mkdir -p "$LOG_DIR/generated_sbatch"
# mktemp prevents two submission attempts with the same tag from replacing each other's script.
GEN_SBATCH="$(mktemp "$LOG_DIR/generated_sbatch/${EXP_NAME}.XXXXXX.sbatch")"
CMD[4]="$GEN_SBATCH"
render_sbatch > "$GEN_SBATCH"
bash -n "$GEN_SBATCH"
exec "${CMD[@]}"
