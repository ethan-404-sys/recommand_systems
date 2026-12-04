#!/usr/bin/env bash
# Submit one additive Phase 3 L4 GPU pipeline through expctl.
# Usage: bash scripts/slurm/submit_phase3_l4_expctl.sh --dataset complete_journey [--seed 13] [--standalone] [--dry-run]
set -euo pipefail

PROJ="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
EXPCTL_BIN=/persist_data/home/guisongxia/bin/expctl
SYS_PY=/usr/bin/python3
DATASET=""
SEED=13
POOL_TAG=main_N200
EPOCHS=12
GROUP=""
STANDALONE=0
DRY_RUN=0
ON_SUCCESS=""
ON_FAIL=""
SUBMITTED_BY=""
EXCLUDE="gpu06,gpu10,gpu14,gpu15,gpu43"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dataset) DATASET="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --pool-tag) POOL_TAG="$2"; shift 2 ;;
        --epochs) EPOCHS="$2"; shift 2 ;;
        --group) GROUP="$2"; shift 2 ;;
        --standalone) STANDALONE=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        --on-success) ON_SUCCESS="$2"; shift 2 ;;
        --on-fail) ON_FAIL="$2"; shift 2 ;;
        --submitted-by) SUBMITTED_BY="$2"; shift 2 ;;
        --exclude) EXCLUDE="$2"; shift 2 ;;
        -h|--help) sed -n '2,3p' "$0"; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

case "$DATASET" in
    complete_journey) CPUS=2; MEM=16G; TIME_LIM=04:00:00; SHORT=cj ;;
    instacart) CPUS=4; MEM=40G; TIME_LIM=10:00:00; SHORT=ic ;;
    online_retail_ii) CPUS=2; MEM=16G; TIME_LIM=04:00:00; SHORT=or2 ;;
    *) echo 'Error: --dataset must be complete_journey, instacart, or online_retail_ii' >&2; exit 2 ;;
esac
if [[ ! "$SEED" =~ ^(0|[1-9][0-9]*)$ || ! "$EPOCHS" =~ ^[1-9][0-9]*$ || ! "$POOL_TAG" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo 'Error: expected a nonnegative seed, positive epochs, and alphanumeric pool tag (also allows _ and -)' >&2
    exit 2
fi
if [[ -n "$EXCLUDE" && ! "$EXCLUDE" =~ ^[a-zA-Z0-9_,-]+$ ]]; then
    echo 'Error: --exclude must be a comma-separated list of node names' >&2
    exit 2
fi

EXP_NAME="recsys-phase3-l4-${SHORT}-s${SEED}"
# expctl evaluates this in --workdir, outside Slurm's job environment.
METRICS_CMD="PYTHONPATH=src .venv/bin/python -m slate_basket.verify run --dataset ${DATASET} --pool-tag ${POOL_TAG} --seed ${SEED} --slates-tag phase3_l4"
if [[ -z "$ON_SUCCESS" ]]; then
    ON_SUCCESS="Ack the event when applicable and run $METRICS_CMD. Confirm 15/15 Appendix C.1 checks, 15 Study 1 methods with Fig 4/5, and report Recall/CatCov for TIGER-Set, DMSG-H, and DDBC-H. Confirm Phase 2 slates and optional analysis artifacts remain intact. Do not submit follow-up seeds or Instacart; hand off to the frontend."
fi
if [[ -z "$ON_FAIL" ]]; then
    ON_FAIL='Ack the event when applicable and inspect Phase 3 L4 Slurm stdout/stderr for the first failed stage. Diagnose and rerun gates before any retry, never substitute Phase 2 results, and pause if two repair attempts hit the same error.'
fi

GEN_DIR="$PROJ/outputs/logs/generated_sbatch"
GEN_SBATCH="$GEN_DIR/${EXP_NAME}.sbatch"
render_sbatch() {
    printf '%s\n' '#!/usr/bin/env bash' "#SBATCH --job-name=${EXP_NAME}" \
        '#SBATCH --partition=gre' '#SBATCH --nodes=1' '#SBATCH --ntasks=1' '#SBATCH --gres=gpu:1' \
        "#SBATCH --cpus-per-task=${CPUS}" "#SBATCH --mem=${MEM}" "#SBATCH --time=${TIME_LIM}"
    if [[ -n "$EXCLUDE" ]]; then printf '#SBATCH --exclude=%s\n' "$EXCLUDE"; fi
    printf '%s\n' "#SBATCH --output=${PROJ}/outputs/logs/${EXP_NAME}-%j.out" \
        "#SBATCH --error=${PROJ}/outputs/logs/${EXP_NAME}-%j.err" 'set -euo pipefail'
    printf 'export DATASET=%q SEED=%q POOL_TAG=%q EPOCHS=%q\n' "$DATASET" "$SEED" "$POOL_TAG" "$EPOCHS"
    printf 'exec bash %q\n' "$PROJ/scripts/slurm/04_phase3_l4_pipeline.sbatch"
}

CMD=(
    "$SYS_PY" "$EXPCTL_BIN" submit --script "$GEN_SBATCH" --name "$EXP_NAME" --workdir "$PROJ"
    --metrics-cmd "$METRICS_CMD" --on-success "$ON_SUCCESS" --on-fail "$ON_FAIL"
)
if [[ -n "$GROUP" ]]; then CMD+=(--group "$GROUP"); fi
if [[ -n "$SUBMITTED_BY" ]]; then CMD+=(--submitted-by "$SUBMITTED_BY"); fi
if [[ "$STANDALONE" == 1 ]]; then CMD+=(--standalone); fi
if [[ "$DRY_RUN" == 1 ]]; then
    render_sbatch
    printf '%q ' "${CMD[@]}"
    printf '\n'
    exit 0
fi

cd "$PROJ"
PYTHONPATH=src .venv/bin/python -B scripts/verify_repo.py
mkdir -p "$GEN_DIR"
render_sbatch > "$GEN_SBATCH"
bash -n "$GEN_SBATCH"
exec "${CMD[@]}"
