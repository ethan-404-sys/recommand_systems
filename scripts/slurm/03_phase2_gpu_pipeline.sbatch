#!/usr/bin/env bash
#SBATCH --job-name=recsys-phase2
#SBATCH --partition=gre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --output=outputs/logs/phase2-%x-%j.out
#SBATCH --error=outputs/logs/phase2-%x-%j.err
set -euo pipefail

: "${SLURM_JOB_ID:?Submit through Slurm; do not run this pipeline on the login node}"
PROJ="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
# A directly submitted .sbatch lives in Slurm's spool, not in the checkout.
if [[ ! -f "$PROJ/scripts/03_train_models.py" ]]; then PROJ="${SLURM_SUBMIT_DIR:?Submit from the repo root}"; fi
cd "$PROJ"
PYTHON=.venv/bin/python
export PYTHONPATH="$PROJ/src${PYTHONPATH:+:$PYTHONPATH}"

DATASET="${DATASET:?Set DATASET=complete_journey, instacart, or online_retail_ii}"
SEED="${SEED:-13}"
POOL_TAG="${POOL_TAG:-main_N200}"
EPOCHS="${EPOCHS:-12}"
WORKERS="${WORKERS:-${SLURM_CPUS_PER_TASK:-2}}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg

printf '=== [%s] Node=%s Job=%s Dataset=%s Seed=%s ===\n' "$(date -u +%FT%TZ)" "$(hostname -s)" "$SLURM_JOB_ID" "$DATASET" "$SEED"
nvidia-smi

HIST_RES_DROPOUT="${HIST_RES_DROPOUT:-0.0}"
HIST_WEIGHT_DECAY="${HIST_WEIGHT_DECAY:-0.0}"
echo '>>> Step 1/6: Train BCT, SASRec, Type-then-Item, and AR-Gen'
"$PYTHON" -u scripts/03_train_models.py --dataset "$DATASET" --seed "$SEED" --include-ar-gen \
    --epochs "$EPOCHS" --d-model 256 --bct-layers 4 --sasrec-layers 2 --batch-size 512 --lr 1.5e-3 \
    --patience 3 --hist-res-dropout "$HIST_RES_DROPOUT" --hist-weight-decay "$HIST_WEIGHT_DECAY" --max-samples-per-epoch 0

echo '>>> Step 2/6: Check the frozen shared candidate pool'
POOL="data/pools/$DATASET/pools_${POOL_TAG}.parquet"
if [[ -f "$POOL" ]]; then
    echo "Reusing $POOL"
elif [[ "$POOL_TAG" == main_N200 ]]; then
    "$PYTHON" -u scripts/02_build_candidate_pools.py --dataset "$DATASET" --pool-size 200 --seed "$SEED" --workers "$WORKERS"
else
    echo "Missing frozen pool $POOL; only main_N200 can be built by this pipeline" >&2
    exit 2
fi

RUN_ARGS=(--dataset "$DATASET" --pool-tag "$POOL_TAG" --seed "$SEED")
echo '>>> Step 3/6: Calibrate and store L0–L4 slates at K=20'
"$PYTHON" -u scripts/04_generate_slates.py "${RUN_ARGS[@]}" --slates-tag phase2 --k 20 --workers "$WORKERS"

echo '>>> Step 4/6: Appendix C.1 diagnostics at K=10'
"$PYTHON" -u scripts/05_run_diagnostics.py "${RUN_ARGS[@]}" --slates-tag phase2 --k 10

echo '>>> Step 5/6: Study 1, Study 2, Study 3 Panel B, and Section 8 (Complete Journey only)'
STUDY_ARGS=(--run-study2 --run-ar-diagnostics)
if [[ "$DATASET" == complete_journey ]]; then STUDY_ARGS+=(--run-sec8); fi
"$PYTHON" -u scripts/06_run_studies.py "${RUN_ARGS[@]}" --slates-tag phase2 --k 10 --n-bootstrap 2000 "${STUDY_ARGS[@]}"

echo '>>> Step 6/6: Verify run and print evidence digest'
"$PYTHON" -m slate_basket.verify run "${RUN_ARGS[@]}" --slates-tag phase2
