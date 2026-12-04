#!/usr/bin/env bash
#SBATCH --job-name=recsys-prep
#SBATCH --partition=gre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/guisongxia02/pangchao/wangyihan/recommand_systems/outputs/logs/prep-%j.out
#SBATCH --error=/guisongxia02/pangchao/wangyihan/recommand_systems/outputs/logs/prep-%j.err
set -euo pipefail

ROOT="/guisongxia01/pangchao/wangyihan"
PROJ="/guisongxia02/pangchao/wangyihan/recommand_systems"
PYTHON="$PROJ/.venv/bin/python"
STARTED=$(date +%s)

finish() {
    code=$?
    trap - EXIT
    status="success"
    if [[ "$code" -ne 0 ]]; then status="failed"; fi
    elapsed=$(( $(date +%s) - STARTED ))
    QQ_SUB="[recommand_systems] data unzip & prepare: $status" \
    QQ_BODY="job: ${SLURM_JOB_ID:-local} on $(hostname -s); status: $status (exit=$code); elapsed: ${elapsed}s; outputs: $PROJ/data/processed/{instacart,complete_journey}; logs: $PROJ/outputs/logs/prep-${SLURM_JOB_ID:-local}.{out,err}" \
        "$ROOT/.local/bin/wangyihan-send-qq" >/dev/null 2>&1 || echo "QQ notification failed"
    exit "$code"
}
trap finish EXIT

echo "=== [$(date -u +%FT%TZ)] Node=$(hostname -s) Job=${SLURM_JOB_ID:-local} ==="
cd "$PROJ"

# 1. Unzip Instacart & Complete Journey, verify CSVs, and remove zip archives to save disk
"$PYTHON" - <<'PY'
import pathlib, zipfile

root = pathlib.Path("/guisongxia02/pangchao/wangyihan/recommand_systems/data/raw")
checks = {
    "instacart": (
        root / "instacart" / "instacart.zip",
        ["orders.csv", "order_products__prior.csv", "order_products__train.csv", "products.csv", "aisles.csv", "departments.csv"],
    ),
    "complete_journey": (
        root / "complete_journey" / "complete_journey.zip",
        ["transaction_data.csv", "product.csv"],
    ),
}

for name, (zpath, required) in checks.items():
    out_dir = zpath.parent
    if zpath.exists():
        print(f"[{name}] Extracting {zpath} ...", flush=True)
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(out_dir)
    # Flatten one nested folder if zip created a subdirectory
    for req in required:
        if not (out_dir / req).exists():
            matches = list(out_dir.rglob(req))
            if matches:
                for p in matches[0].parent.iterdir():
                    if p.is_file():
                        p.rename(out_dir / p.name)
    missing = [req for req in required if not (out_dir / req).exists()]
    if missing:
        raise FileNotFoundError(f"[{name}] Missing extracted files: {missing}")
    if zpath.exists():
        zpath.unlink()
        print(f"[{name}] Removed zip archive after verified extraction.", flush=True)
    print(f"[{name}] Ready in {out_dir}", flush=True)
PY

# 2. Build leakage-free splits, masks, and training-only co-purchase statistics
"$PYTHON" scripts/01_prepare_data.py --datasets instacart complete_journey
echo "=== [$(date -u +%FT%TZ)] Data preparation complete ==="
