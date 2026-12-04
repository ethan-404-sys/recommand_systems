#!/usr/bin/env bash
# Submit Step 6 via expctl. Usage:
#   bash scripts/slurm/submit_step6_audit_expctl.sh --mode MODE [--dataset DATASET]
#   [--standalone] [--skip-local-tests] [--dry-run] [--exclude=HOSTS]
# Other options are forwarded to scripts/14_audit_controls.py.
set -euo pipefail

PROJ="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
runner=scripts/14_audit_controls.py
template="$PROJ/scripts/slurm/10_step6_audit_controls.sbatch"
logs="$PROJ/outputs/logs"
exclude=gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu43,gpu48
dry=0 standalone=0 skip=0
forward=()
while (($#)); do
    case "$1" in
        --dry-run) dry=1 ;;
        --standalone) standalone=1 ;;
        --skip-local-tests) skip=1 ;;
        --exclude=*) exclude="${1#*=}" ;;
        --exclude) exclude="${2?Missing excluded hosts}"; shift ;;
        --verify-only|--expected-job-id*) printf '%s\n' 'Use the runner directly for receipt checks.' >&2; exit 2 ;;
        -h|--help) sed -n '2,5p' "$0"; exec /usr/bin/python3 -B "$PROJ/$runner" --help ;;
        *) forward+=("$1") ;;
    esac
    shift
done
if [[ ! "$exclude" =~ ^[A-Za-z0-9_,.-]*$ ]]; then
    printf '%s\n' 'Invalid Slurm node exclusion.' >&2
    exit 2
fi

cd "$PROJ"
plan=$(/usr/bin/python3 -B -c '
import runpy, sys
runner = runpy.run_path(sys.argv[1])
args = runner["parse_args"](sys.argv[2:])
print(args.mode, args.dataset, args.seed, args.max_orders or (2000 if runner["use_pilot"](args) else 0), int(bool(args.refresh_from_stored)))
' "$runner" "${forward[@]}")
read -r mode dataset seed cap refresh <<< "$plan"
cpus=2 mem=16G wall=04:00:00 gpu=0
if [[ "$dataset" == instacart || "$dataset" == all ]]; then
    cpus=4 mem=32G
fi
if [[ "$mode" == rerank_perm && "$refresh" == 0 ]]; then
    gpu=1
    # Full Instacart is allowed but use the fixed 2k pilot for the formal control.
    if [[ "$dataset" == instacart && ( "$cap" == 0 || "$cap" -gt 2000 ) ]]; then wall=12:00:00; fi
fi
if [[ -n "${STEP6_CPUS:-}" ]]; then cpus="$STEP6_CPUS"; fi
name="recsys-step6-${mode//_/-}-$dataset-s$seed"
printf -v quoted ' %q' "${forward[@]}"
metrics="/usr/bin/python3 -B $runner --verify-only$quoted"
success="Ack Step 6; run $metrics and review exact cohort counts, Appendix C.1, paired CIs, and held-out Brier as applicable."
failure="Ack Step 6; inspect $logs/$name-<job>.out and .err for the first failure. Do not accept receipts from older jobs."

render() {
    local line
    while IFS= read -r line; do
        case "$line" in
            '#SBATCH --job-name='*) printf '#SBATCH --job-name=%s\n' "$name" ;;
            '#SBATCH --cpus-per-task='*) printf '#SBATCH --cpus-per-task=%s\n' "$cpus" ;;
            '#SBATCH --mem='*) printf '#SBATCH --mem=%s\n' "$mem" ;;
            '#SBATCH --time='*) printf '#SBATCH --time=%s\n' "$wall" ;;
            '#SBATCH --exclude='*) if [[ -n "$exclude" ]]; then printf '#SBATCH --exclude=%s\n' "$exclude"; fi ;;
            '#SBATCH --output='*) printf '#SBATCH --output=%s/%s-%%j.out\n' "$logs" "$name" ;;
            '#SBATCH --error='*) printf '#SBATCH --error=%s/%s-%%j.err\n' "$logs" "$name" ;;
            '#!'*|'#SBATCH '*) printf '%s\n' "$line" ;;
            *) break ;;
        esac
    done < "$template"
    if ((gpu)); then printf '%s\n' '#SBATCH --gres=gpu:1'; fi
    printf 'exec bash %q%s\n' "$template" "$quoted"
}

spec="$logs/generated_sbatch/$name.sbatch"
if ((!dry)); then
    if ((skip)); then
        /usr/bin/python3 -B scripts/verify_repo.py --skip-imports
    else
        .venv/bin/python -B scripts/verify_repo.py
        PYTHONPATH="$PROJ/src${PYTHONPATH:+:$PYTHONPATH}" .venv/bin/python -B -m pytest -q -p no:cacheprovider tests
    fi
    mkdir -p "$logs/generated_sbatch"
    spec="$(mktemp "$logs/generated_sbatch/$name.XXXXXX.sbatch")"
    render > "$spec"
    bash -n "$spec"
fi
cmd=(/usr/bin/python3 /persist_data/home/guisongxia/bin/expctl submit --script "$spec" --name "$name"
     --workdir "$PROJ" --metrics-cmd "$metrics" --on-success "$success" --on-fail "$failure")
if ((standalone)); then cmd+=(--standalone); fi
if ((dry)); then
    render
    printf 'Receipt: %s\n' "$metrics"
    printf '%q ' "${cmd[@]}"
    printf '\n'
else
    exec "${cmd[@]}"
fi
