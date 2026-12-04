#!/usr/bin/env bash
#SBATCH --job-name=recsys-phase3-l4
#SBATCH --partition=gre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --exclude=gpu10,gpu14,gpu15
#SBATCH --output=outputs/logs/phase3-l4-%x-%j.out
#SBATCH --error=outputs/logs/phase3-l4-%x-%j.err
set -euo pipefail

: "${SLURM_JOB_ID:?Submit through Slurm; do not run this pipeline on the login node}"
PROJ="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ ! -f "$PROJ/scripts/08_run_l4_expansion.py" ]]; then PROJ="${SLURM_SUBMIT_DIR:?Submit from the repo root}"; fi
cd "$PROJ"
PYTHON=.venv/bin/python
export PYTHONPATH="$PROJ/src${PYTHONPATH:+:$PYTHONPATH}"

DATASET="${DATASET:?Set DATASET=complete_journey, instacart, or online_retail_ii}"
SEED="${SEED:-13}"
POOL_TAG="${POOL_TAG:-main_N200}"
EPOCHS="${EPOCHS:-12}"
export HF_HOME=/guisongxia02/pangchao/wangyihan/.cache/huggingface
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg

printf '=== [%s] Node=%s Job=%s Dataset=%s Seed=%s ===\n' "$(date -u +%FT%TZ)" "$(hostname -s)" "$SLURM_JOB_ID" "$DATASET" "$SEED"
nvidia-smi

RUN_ARGS=(--dataset "$DATASET" --seed "$SEED" --pool-tag "$POOL_TAG")
STORED_ARGS=("${RUN_ARGS[@]}" --slates-tag phase3_l4)
echo '>>> Step 1/4: Train L4 additions and append K=20 slates to Phase 2'
"$PYTHON" -u scripts/08_run_l4_expansion.py "${RUN_ARGS[@]}" --k 20 --epochs "$EPOCHS"

echo '>>> Step 2/4: Appendix C.1 diagnostics at K=10 (15 methods)'
"$PYTHON" -u scripts/05_run_diagnostics.py "${STORED_ARGS[@]}" --k 10

echo '>>> Step 3/4: Study 1 only (Table 5, Figure 4 and Figure 5)'
"$PYTHON" -u scripts/06_run_studies.py "${STORED_ARGS[@]}" --k 10 --n-bootstrap 2000

echo '>>> Step 4/4: Verify the 15-method run and print evidence'
"$PYTHON" -m slate_basket.verify run "${STORED_ARGS[@]}"
