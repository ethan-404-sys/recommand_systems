#!/usr/bin/env bash
# Usage: bash scripts/slurm/submit_phase3_l5_expctl.sh --dataset {complete_journey,online_retail_ii,instacart} --run-tag TAG
#        [--model-dir DIR] [--seed 13] [--pool-tag main_N200] [--max-test-orders N]
#        [--epochs N] [--cat-train-examples N] [--sid-align-examples N] [--sid-align-epochs N] [--sid-sft-examples N]
#        [--train-batch-size N] [--grad-accum-steps N] [--infer-batch-size N] [--learning-rate RATE]
#        [--include-history-counts] [--force-retrain] [--methods METHOD [METHOD ...]]
#        [--mem 32G] [--time 08:00:00] [--exclude gpu10] [--skip-local-tests] [--standalone] [--dry-run]
set -euo pipefail

PROJ="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$PROJ/scripts/slurm/cluster_defaults.env"
DATASET=""
SEED=13
POOL_TAG=main_N200
MAX_TEST_ORDERS="${MAX_TEST_ORDERS:-}"
MODEL_DIR="${MODEL_DIR:-data/models/Qwen2.5-1.5B-Instruct}"
RUN_TAG="${RUN_TAG:-}"
INFER_BATCH_SIZE="${INFER_BATCH_SIZE:-8}"
CAT_TRAIN_EXAMPLES="${CAT_TRAIN_EXAMPLES:-0}"
SID_ALIGN_EXAMPLES="${SID_ALIGN_EXAMPLES:-0}"
SID_ALIGN_EPOCHS="${SID_ALIGN_EPOCHS:-2}"
SID_SFT_EXAMPLES="${SID_SFT_EXAMPLES:-0}"
EPOCHS="${EPOCHS:-1}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-4}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-4}"
LEARNING_RATE="${LEARNING_RATE:-2e-4}"
INCLUDE_HISTORY_COUNTS="${INCLUDE_HISTORY_COUNTS:-0}"
FORCE_RETRAIN="${FORCE_RETRAIN:-0}"
METHODS=()
MEM="${MEM:-32G}"
WALLTIME="${WALLTIME:-08:00:00}"
SKIP_LOCAL_TESTS=0
EXCLUDE="${EXCLUDE-$SLURM_EXCLUDE_GPU}"
DRY_RUN=0
STANDALONE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dataset) DATASET="${2:?Missing --dataset value}"; shift 2 ;;
        --seed) SEED="${2:?Missing --seed value}"; shift 2 ;;
        --pool-tag) POOL_TAG="${2:?Missing --pool-tag value}"; shift 2 ;;
        --max-test-orders) MAX_TEST_ORDERS="${2:?Missing --max-test-orders value}"; shift 2 ;;
        --model-dir) MODEL_DIR="${2:?Missing --model-dir value}"; shift 2 ;;
        --run-tag) RUN_TAG="${2?Missing --run-tag value}"; shift 2 ;;
        --epochs) EPOCHS="${2:?Missing --epochs value}"; shift 2 ;;
        --cat-train-examples) CAT_TRAIN_EXAMPLES="${2:?Missing --cat-train-examples value}"; shift 2 ;;
        --sid-align-examples) SID_ALIGN_EXAMPLES="${2:?Missing --sid-align-examples value}"; shift 2 ;;
        --sid-align-epochs) SID_ALIGN_EPOCHS="${2:?Missing --sid-align-epochs value}"; shift 2 ;;
        --sid-sft-examples) SID_SFT_EXAMPLES="${2:?Missing --sid-sft-examples value}"; shift 2 ;;
        --train-batch-size) TRAIN_BATCH_SIZE="${2:?Missing --train-batch-size value}"; shift 2 ;;
        --grad-accum-steps) GRAD_ACCUM_STEPS="${2:?Missing --grad-accum-steps value}"; shift 2 ;;
        --infer-batch-size) INFER_BATCH_SIZE="${2:?Missing --infer-batch-size value}"; shift 2 ;;
        --learning-rate) LEARNING_RATE="${2:?Missing --learning-rate value}"; shift 2 ;;
        --include-history-counts) INCLUDE_HISTORY_COUNTS=1; shift ;;
        --force-retrain) FORCE_RETRAIN=1; shift ;;
        --methods)
            shift
            if [[ $# == 0 || "$1" == -* ]]; then echo 'Missing --methods value' >&2; exit 2; fi
            while [[ $# != 0 && "$1" != -* ]]; do
                if [[ -z "$1" || "$1" == ,* || "$1" == *, || "$1" == *,,* ]]; then
                    echo 'Empty name in --methods list' >&2; exit 2
                fi
                IFS=, read -r -a PARTS <<< "$1"
                METHODS+=("${PARTS[@]}")
                shift
            done
            ;;
        --mem) MEM="${2:?Missing --mem value}"; shift 2 ;;
        --time) WALLTIME="${2:?Missing --time value}"; shift 2 ;;
        --skip-local-tests) SKIP_LOCAL_TESTS=1; shift ;;
        --exclude) EXCLUDE="${2?Missing --exclude value}"; shift 2 ;;
        --standalone) STANDALONE=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) sed -n '2,7p' "$0"; exit 0 ;;
        *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
    esac
done

case "$DATASET" in
    complete_journey) SHORT=cj; DEFAULT_CAP=0 ;;
    online_retail_ii) SHORT=or2; DEFAULT_CAP=0 ;;
    instacart) SHORT=ic; DEFAULT_CAP=2000 ;;
    *) echo 'Error: --dataset must be complete_journey, online_retail_ii, or instacart' >&2; exit 2 ;;
esac
MAX_TEST_ORDERS="${MAX_TEST_ORDERS:-$DEFAULT_CAP}"
if [[ ! "$SEED" =~ ^(0|[1-9][0-9]*)$ || ! "$MAX_TEST_ORDERS" =~ ^(0|[1-9][0-9]*)$ \
    || ! "$POOL_TAG" =~ ^[a-zA-Z0-9_-]+$ || ! "$RUN_TAG" =~ ^[a-zA-Z0-9_-]*$ || "$RUN_TAG" == stage \
    || ! "$EXCLUDE" =~ ^[a-zA-Z0-9_,-]*$ ]]; then
    echo 'Invalid seed, test order limit, pool tag, run tag (stage is reserved), or exclude list' >&2; exit 2
fi
if [[ -z "$RUN_TAG" && ( "${MODEL_DIR%/}" != */Qwen2.5-7B-Instruct || "$INCLUDE_HISTORY_COUNTS" == 1 ) ]]; then
    echo 'Set --run-tag for a new backbone or frequency run to protect untagged 7B artifacts' >&2; exit 2
fi
for budget in "$CAT_TRAIN_EXAMPLES" "$SID_ALIGN_EXAMPLES" "$SID_SFT_EXAMPLES"; do
    if [[ ! "$budget" =~ ^(0|[1-9][0-9]*)$ ]]; then echo 'Training budgets must be nonnegative' >&2; exit 2; fi
done
for count in "$INFER_BATCH_SIZE" "$TRAIN_BATCH_SIZE" "$GRAD_ACCUM_STEPS" "$EPOCHS" "$SID_ALIGN_EPOCHS"; do
    if [[ ! "$count" =~ ^[1-9][0-9]*$ ]]; then echo 'Batch sizes, accumulation steps, and epochs must be positive' >&2; exit 2; fi
done
if [[ ! "$MEM" =~ ^[1-9][0-9]*[KkMmGgTt]?$ || ! "$WALLTIME" =~ ^[0-9]+(-[0-9]+)?(:[0-9]+){0,2}$ ]]; then
    echo 'Invalid Slurm --mem or --time' >&2; exit 2
fi
if ! /usr/bin/python3 -B -c 'import math, sys; lr = float(sys.argv[1]); sys.exit(not (math.isfinite(lr) and lr > 0))' "$LEARNING_RATE"; then
    echo 'Learning rate must be finite and positive' >&2; exit 2
fi
METHODS_EXPORT=""
for method in "${METHODS[@]}"; do
    case "$method" in
        LLM-Rerank|'LLM-Cat->Item'|LLM-SID-Gen) ;;
        *) printf 'Unknown L5 method: %s\n' "$method" >&2; exit 2 ;;
    esac
    if [[ ",$METHODS_EXPORT," == *",$method,"* ]]; then
        printf 'Repeated L5 method: %s\n' "$method" >&2; exit 2
    fi
    METHODS_EXPORT="${METHODS_EXPORT:+$METHODS_EXPORT,}$method"
done

EXP_NAME="recsys-phase3-l5-${SHORT}-s${SEED}-n${MAX_TEST_ORDERS}${RUN_TAG:+-$RUN_TAG}"
LOG_DIR="$PROJ/outputs/logs"
GEN_DIR="$LOG_DIR/generated_sbatch"
GEN_SBATCH="$GEN_DIR/${EXP_NAME}.sbatch"
TEMPLATE="$PROJ/scripts/slurm/05_phase3_l5_stage.sbatch"
# Phase 2/L4 verify run assumes all three masks and full coverage; L5 has its
# own receipt gate, run on GPU completion and read back by expctl for this job.
printf -v METRICS_CMD 'export PYTHONPATH=%q"${PYTHONPATH:+:$PYTHONPATH}"; .venv/bin/python -B scripts/09_run_l5_stage.py --verify-only --dataset %q --seed %q --pool-tag=%q --max-test-orders %q --run-tag=%q' \
    "$PROJ/src" "$DATASET" "$SEED" "$POOL_TAG" "$MAX_TEST_ORDERS" "$RUN_TAG"
if [[ "${#METHODS[@]}" != 0 ]]; then
    printf -v METHOD_ARGS ' %q' "${METHODS[@]}"
    METRICS_CMD+=" --methods$METHOD_ARGS"
fi
ON_SUCCESS="Ack the event and run $METRICS_CMD. Confirm paired focal-cohort counts, all L5 Appendix C.1 checks and audit rates, and report Recall/CatCov, measured p50/p95 and projected full A800 GPU-hours. Hand off without submitting follow-up runs."
ON_FAIL='Ack the event and examine L5 stdout/stderr for the first failure. Check manifest, adapters and focal cohort integrity as applicable. Do not reuse a previous job receipt or auto-submit; pause after two attempts hit the same failure.'

render_sbatch() {
    while IFS= read -r line; do
        case "$line" in
            '#SBATCH --job-name='*) printf '#SBATCH --job-name=%s\n' "$EXP_NAME" ;;
            '#SBATCH --exclude='*) if [[ -n "$EXCLUDE" ]]; then printf '#SBATCH --exclude=%s\n' "$EXCLUDE"; fi ;;
            '#SBATCH --mem='*) printf '#SBATCH --mem=%s\n' "$MEM" ;;
            '#SBATCH --time='*) printf '#SBATCH --time=%s\n' "$WALLTIME" ;;
            '#SBATCH --output='*) printf '#SBATCH --output=%s/%s-%%j.out\n' "$LOG_DIR" "$EXP_NAME" ;;
            '#SBATCH --error='*) printf '#SBATCH --error=%s/%s-%%j.err\n' "$LOG_DIR" "$EXP_NAME" ;;
            '#!'*|'#SBATCH '*) printf '%s\n' "$line" ;;
            *) break ;;
        esac
    done < "$TEMPLATE"
    echo 'set -euo pipefail'
    printf 'export DATASET=%q SEED=%q POOL_TAG=%q MAX_TEST_ORDERS=%q INFER_BATCH_SIZE=%q\n' \
        "$DATASET" "$SEED" "$POOL_TAG" "$MAX_TEST_ORDERS" "$INFER_BATCH_SIZE"
    printf 'export MODEL_DIR=%q RUN_TAG=%q L5_METHODS=%q\n' "$MODEL_DIR" "$RUN_TAG" "$METHODS_EXPORT"
    printf 'export CAT_TRAIN_EXAMPLES=%q SID_ALIGN_EXAMPLES=%q SID_ALIGN_EPOCHS=%q SID_SFT_EXAMPLES=%q EPOCHS=%q\n' \
        "$CAT_TRAIN_EXAMPLES" "$SID_ALIGN_EXAMPLES" "$SID_ALIGN_EPOCHS" "$SID_SFT_EXAMPLES" "$EPOCHS"
    printf 'export TRAIN_BATCH_SIZE=%q GRAD_ACCUM_STEPS=%q LEARNING_RATE=%q INCLUDE_HISTORY_COUNTS=%q FORCE_RETRAIN=%q\n' \
        "$TRAIN_BATCH_SIZE" "$GRAD_ACCUM_STEPS" "$LEARNING_RATE" "$INCLUDE_HISTORY_COUNTS" "$FORCE_RETRAIN"
    printf 'exec bash %q\n' "$TEMPLATE"
}

CMD=(/usr/bin/python3 /persist_data/home/guisongxia/bin/expctl submit
    --script "$GEN_SBATCH" --name "$EXP_NAME" --workdir "$PROJ"
    --metrics-cmd "$METRICS_CMD" --on-success "$ON_SUCCESS" --on-fail "$ON_FAIL")
if [[ "$STANDALONE" == 1 ]]; then CMD+=(--standalone); fi
cd "$PROJ"
MANIFEST="$MODEL_DIR/DOWNLOAD_MANIFEST.json"
if [[ -s "$MANIFEST" ]]; then
    printf 'PASS: model download manifest %s\n' "$MANIFEST" >&2
else
    printf 'Missing model download manifest: %s\n' "$MANIFEST" >&2
    if [[ "$DRY_RUN" != 1 ]]; then exit 1; fi
fi
if [[ "$DRY_RUN" == 1 ]]; then
    render_sbatch
    printf 'Metrics: %s\n' "$METRICS_CMD" >&2
    printf '%q ' "${CMD[@]}"
    printf '\n'
    exit 0
fi

if [[ "$SKIP_LOCAL_TESTS" == 1 ]]; then
    /usr/bin/python3 -B scripts/verify_repo.py --skip-imports
else
    .venv/bin/python -B scripts/verify_repo.py
    .venv/bin/pytest -q -o cache_dir=/tmp/pytest_cache tests
fi
mkdir -p "$GEN_DIR"
render_sbatch > "$GEN_SBATCH"
bash -n "$GEN_SBATCH"
exec "${CMD[@]}"
