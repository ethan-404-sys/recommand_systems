#!/usr/bin/env bash
#SBATCH --job-name=recsys-rq1
#SBATCH --partition=gre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/guisongxia02/pangchao/wangyihan/recommand_systems/outputs/logs/rq1-%x-%j.out
#SBATCH --error=/guisongxia02/pangchao/wangyihan/recommand_systems/outputs/logs/rq1-%x-%j.err
set -euo pipefail

ROOT="/guisongxia01/pangchao/wangyihan"
PROJ="/guisongxia02/pangchao/wangyihan/recommand_systems"
PYTHON="$PROJ/.venv/bin/python"

DATASET="${DATASET:?Must pass DATASET=complete_journey or DATASET=instacart}"
SEED="${SEED:-13}"
POOL_TAG="${POOL_TAG:-main_N200}"
SLATES_TAG="${SLATES_TAG:-phase1}"
EPOCHS="${EPOCHS:-12}"
D_MODEL="${D_MODEL:-256}"
BCT_LAYERS="${BCT_LAYERS:-4}"
SASREC_LAYERS="${SASREC_LAYERS:-2}"
BATCH_SIZE="${BATCH_SIZE:-512}"
LR="${LR:-1.5e-3}"
PATIENCE="${PATIENCE:-3}"
WORKERS="${WORKERS:-4}"

if [[ "${ALLOW_OVERWRITE_FROZEN:-0}" != "1" ]]; then
    slate_dir="$PROJ/outputs/slates/$DATASET"
    ckpt_dir="$PROJ/outputs/checkpoints/$DATASET"
    for artifact in "$slate_dir/slates_${SLATES_TAG}_${POOL_TAG}_seed${SEED}.parquet" \
        "$slate_dir/slates_${POOL_TAG}_seed${SEED}_${SLATES_TAG}.parquet" \
        "$ckpt_dir/bct_seed${SEED}.pt" "$ckpt_dir/sasrec_seed${SEED}.pt" "$ckpt_dir/type_then_item.pkl"; do
        if [[ -e "$artifact" || -L "$artifact" ]]; then
            echo "Refusing to overwrite frozen RQ1 artifact: $artifact (requires ALLOW_OVERWRITE_FROZEN=1)" >&2
            exit 1
        fi
    done
fi

STARTED=$(date +%s)
finish() {
    code=$?
    trap - EXIT
    status="success"
    if [[ "$code" -ne 0 ]]; then status="failed"; fi
    elapsed=$(( $(date +%s) - STARTED ))
    if [[ "${SKIP_QQ:-0}" != "1" ]]; then
        QQ_SUB="[recommand_systems] RQ1 GPU ($DATASET, seed=$SEED): $status" \
        QQ_BODY="job: ${SLURM_JOB_ID:-local} on $(hostname -s); dataset: $DATASET; seed: $SEED; status: $status (exit=$code); elapsed: ${elapsed}s; tables: $PROJ/outputs/tables/$DATASET; figures: $PROJ/outputs/figures/$DATASET; logs: $PROJ/outputs/logs/rq1-${SLURM_JOB_NAME:-rq1}-${SLURM_JOB_ID:-local}.{out,err}" \
            "$ROOT/.local/bin/wangyihan-send-qq" >/dev/null 2>&1 || echo "QQ notification failed"
    fi
    exit "$code"
}
trap finish EXIT

echo "=== [$(date -u +%FT%TZ)] Node=$(hostname -s) Job=${SLURM_JOB_ID:-local} Dataset=$DATASET Seed=$SEED ==="
nvidia-smi || true
cd "$PROJ"
export PYTHONPATH="$PROJ/src${PYTHONPATH:+:$PYTHONPATH}"

echo ">>> Step 1/5: Train BCT (d=$D_MODEL, L=$BCT_LAYERS), SASRec (d=$D_MODEL, L=$SASREC_LAYERS), Type-then-Item"
"$PYTHON" scripts/03_train_models.py \
    --dataset "$DATASET" \
    --seed "$SEED" \
    --epochs "$EPOCHS" \
    --d-model "$D_MODEL" \
    --bct-layers "$BCT_LAYERS" \
    --sasrec-layers "$SASREC_LAYERS" \
    --batch-size "$BATCH_SIZE" \
    --lr "$LR" \
    --patience "$PATIENCE" \
    --max-samples-per-epoch 0

echo ">>> Step 2/5: Build frozen shared candidate pools ($POOL_TAG)"
pool_dir="data/pools/$DATASET"
if [[ -s "$pool_dir/pools_$POOL_TAG.parquet" && -s "$pool_dir/ceilings_$POOL_TAG.json" ]]; then
    echo "Reusing frozen shared pool and ceilings: $POOL_TAG"
else
    "$PYTHON" scripts/02_build_candidate_pools.py --dataset "$DATASET" --pool-size 200 --seed "$SEED" --workers "$WORKERS"
fi

echo ">>> Step 3/5: Calibrate, tune on disjoint val splits, and generate L0-L3 slates"
"$PYTHON" scripts/04_generate_slates.py \
    --dataset "$DATASET" \
    --pool-tag "$POOL_TAG" \
    --seed "$SEED" \
    --slates-tag "$SLATES_TAG" \
    --k 10 \
    --workers "$WORKERS"

echo ">>> Step 4/5: Mandatory Appendix C.1 diagnostics"
"$PYTHON" scripts/05_run_diagnostics.py \
    --dataset "$DATASET" \
    --pool-tag "$POOL_TAG" \
    --seed "$SEED" \
    --slates-tag "$SLATES_TAG" \
    --k 10

echo ">>> Step 5/6: Study 1 (RQ1) tables, paired user-clustered bootstrap CIs, and Figures 4 & 5"
"$PYTHON" scripts/06_run_studies.py \
    --dataset "$DATASET" \
    --pool-tag "$POOL_TAG" \
    --seed "$SEED" \
    --slates-tag "$SLATES_TAG" \
    --k 10 \
    --n-bootstrap 2000

echo ">>> Step 6/6: Executable Run Contract & Evidence Digest (slate_basket.verify)"
"$PYTHON" -m slate_basket.verify run \
    --dataset "$DATASET" \
    --pool-tag "$POOL_TAG" \
    --seed "$SEED" --slates-tag "$SLATES_TAG"

echo "=== [$(date -u +%FT%TZ)] RQ1 pipeline finished for $DATASET (seed=$SEED) ==="
