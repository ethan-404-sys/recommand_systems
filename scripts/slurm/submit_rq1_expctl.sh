#!/usr/bin/env bash
# Submit a self-contained RQ1 GPU pipeline job via expctl (async tracking + metrics-cmd + wakeup relay).
#
# Usage:
#   bash scripts/slurm/submit_rq1_expctl.sh --dataset complete_journey --seed 29
#   bash scripts/slurm/submit_rq1_expctl.sh --dataset instacart --seed 29 --standalone
#   bash scripts/slurm/submit_rq1_expctl.sh --dataset instacart --seed 29 --dry-run
set -euo pipefail

PROJ="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
EXPCTL_BIN="/persist_data/home/guisongxia/bin/expctl"
SYS_PY="/usr/bin/python3"

DATASET=""
SEED="13"
POOL_TAG="main_N200"
EPOCHS="12"
GROUP=""
STANDALONE=0
DRY_RUN=0
ON_SUCCESS=""
ON_FAIL=""
SUBMITTED_BY=""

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
        -h|--help)
            sed -n '2,8p' "$0"
            exit 0
            ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

if [[ "$DATASET" != "complete_journey" && "$DATASET" != "instacart" ]]; then
    echo "Error: --dataset must be 'complete_journey' or 'instacart'" >&2
    exit 2
fi

if [[ "$DATASET" == "complete_journey" ]]; then
    CPUS=2; MEM="12G"; TIME_LIM="04:00:00"; WORKERS=2; SHORT="cj"
else
    CPUS=4; MEM="32G"; TIME_LIM="08:00:00"; WORKERS=4; SHORT="ic"
fi

EXP_NAME="recsys-rq1-${SHORT}-s${SEED}"
SLATES_TAG="${SLATES_TAG:-phase1}"
if [[ ! "$SLATES_TAG" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo 'Error: SLATES_TAG must be a simple path component' >&2
    exit 2
fi
OVERWRITE_FROZEN=0
if [[ "${ALLOW_OVERWRITE_FROZEN:-0}" == "1" ]]; then OVERWRITE_FROZEN=1; fi
if [[ -z "$ON_SUCCESS" ]]; then
    ON_SUCCESS="Run verify digest, inspect outputs/tables/${DATASET}/ and outputs/metrics/run_verification_${DATASET}_${POOL_TAG}_seed${SEED}.json, update docs/CURRENT_STATE.md if baseline changed, and report concise <=25-line briefing."
fi
if [[ -z "$ON_FAIL" ]]; then
    ON_FAIL="Inspect Slurm .out/.err logs, diagnose root cause, fix within <=2 attempts or stop and report blocker."
fi

# Generate a self-contained .sbatch under outputs/logs/ (gitignored) so expctl submit needs no --export
GEN_DIR="$PROJ/outputs/logs/generated_sbatch"
mkdir -p "$GEN_DIR"
GEN_SBATCH="$GEN_DIR/${EXP_NAME}.sbatch"

cat > "$GEN_SBATCH" <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=${EXP_NAME}
#SBATCH --partition=gre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=${CPUS}
#SBATCH --mem=${MEM}
#SBATCH --time=${TIME_LIM}
#SBATCH --output=${PROJ}/outputs/logs/rq1-${EXP_NAME}-%j.out
#SBATCH --error=${PROJ}/outputs/logs/rq1-${EXP_NAME}-%j.err
set -euo pipefail

export DATASET="${DATASET}"
export SEED="${SEED}"
export POOL_TAG="${POOL_TAG}"
export EPOCHS="${EPOCHS}"
export WORKERS="${WORKERS}"
export SKIP_QQ=1

export SLATES_TAG="${SLATES_TAG}"
export ALLOW_OVERWRITE_FROZEN="${OVERWRITE_FROZEN}"
exec bash "${PROJ}/scripts/slurm/02_rq1_gpu_pipeline.sbatch"
EOF
chmod +x "$GEN_SBATCH"

METRICS_CMD="PYTHONPATH=src ${PROJ}/.venv/bin/python -m slate_basket.verify run --dataset ${DATASET} --pool-tag ${POOL_TAG} --seed ${SEED} --slates-tag ${SLATES_TAG}"

CMD=(
    "$SYS_PY" "$EXPCTL_BIN" submit
    --script "$GEN_SBATCH"
    --name "$EXP_NAME"
    --workdir "$PROJ"
    --metrics-cmd "$METRICS_CMD"
    --on-success "$ON_SUCCESS"
    --on-fail "$ON_FAIL"
)
if [[ -n "$GROUP" ]]; then CMD+=(--group "$GROUP"); fi
if [[ -n "$SUBMITTED_BY" ]]; then CMD+=(--submitted-by "$SUBMITTED_BY"); fi
if [[ "$STANDALONE" == "1" ]]; then CMD+=(--standalone); fi

if [[ "$DRY_RUN" == "1" ]]; then
    echo "=== Generated sbatch: $GEN_SBATCH ==="
    cat "$GEN_SBATCH"
    echo "=== Command ==="
    printf '%q ' "${CMD[@]}"
    echo
    exit 0
fi

# Mandatory preflight before submitting
"$PROJ/.venv/bin/python" -B "$PROJ/scripts/verify_repo.py"
exec "${CMD[@]}"
