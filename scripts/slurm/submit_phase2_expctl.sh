#!/usr/bin/env bash
# Submit one Phase 2 GPU pipeline via expctl and bind it to the current Codex session.
# Usage: bash scripts/slurm/submit_phase2_expctl.sh --dataset complete_journey [--seed 13] [--exclude gpu10] [--dry-run]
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
    complete_journey) CPUS=2; MEM=12G; TIME_LIM=04:00:00; SHORT=cj ;;
    instacart) CPUS=4; MEM=40G; TIME_LIM=12:00:00; SHORT=ic ;;
    online_retail_ii) CPUS=2; MEM=12G; TIME_LIM=04:00:00; SHORT=or2 ;;
    *) echo 'Error: --dataset must be complete_journey, instacart, or online_retail_ii' >&2; exit 2 ;;
esac
if [[ ! "$SEED" =~ ^(0|[1-9][0-9]*)$ || ! "$EPOCHS" =~ ^[1-9][0-9]*$ || ! "$POOL_TAG" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo 'Error: expected a nonnegative seed, positive epochs, and alphanumeric pool tag (also allows _/-)' >&2
    exit 2
fi
if [[ -n "$EXCLUDE" && ! "$EXCLUDE" =~ ^[a-zA-Z0-9_,-]+$ ]]; then
    echo 'Error: --exclude must be a comma-separated list of node names' >&2
    exit 2
fi

EXP_NAME="recsys-phase2-${SHORT}-s${SEED}"
TABLES="outputs/tables/${DATASET}"
if [[ "$SEED" != 13 ]]; then TABLES+="/seed${SEED}"; fi
METRICS_CMD="PYTHONPATH=src .venv/bin/python -m slate_basket.verify run --dataset ${DATASET} --pool-tag ${POOL_TAG} --seed ${SEED} --slates-tag phase2"
if [[ -z "$ON_SUCCESS" ]]; then
    ON_SUCCESS="Ack the event when applicable, run $METRICS_CMD, and verify 12/12 Appendix C.1 methods, Study 2 Figure 7 budgets 1/5/10/20, and Table 9 Panel B in $TABLES. For Complete Journey also check Section 8 and Figure 12. Report BCT/AR results and caveats; hand off to the frontend before follow-up submission."
fi
if [[ -z "$ON_FAIL" ]]; then
    ON_FAIL='Ack the event and inspect Phase 2 Slurm stdout/stderr for the first failed stage. Diagnose the root cause and rerun gates before any retry; pause and report if two attempts fail for the same error.'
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
    printf 'export DATASET=%q SEED=%q POOL_TAG=%q EPOCHS=%q WORKERS=%q\n' "$DATASET" "$SEED" "$POOL_TAG" "$EPOCHS" "$CPUS"
    printf 'exec bash %q\n' "$PROJ/scripts/slurm/03_phase2_gpu_pipeline.sbatch"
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
