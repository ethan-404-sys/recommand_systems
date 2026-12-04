#!/usr/bin/env bash
set -euo pipefail

proj="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
template="$proj/scripts/slurm/11_step7_decoder_decomp.sbatch"
script=scripts/12_run_l5_ablations.py
dataset="" tag="" max_orders=0 walltime="" mem="" cpus=""
exclude="gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu43,gpu48"
dry=0 standalone=0 skip=0 smoke_tag=step7-or2-smoke128
forward=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dataset) dataset="${2:?Missing dataset}"; shift ;;
        --run-tag) tag="${2:?Missing run tag}"; shift ;;
        --max-orders) max_orders="${2:?Missing order cap}"; shift ;;
        --time) walltime="${2:?Missing walltime}"; shift ;;
        --mem) mem="${2:?Missing memory request}"; shift ;;
        --cpus-per-task) cpus="${2:?Missing CPU count}"; shift ;;
        --exclude) exclude="${2?Missing exclude list}"; shift ;;
        --smoke-run-tag) smoke_tag="${2:?Missing verified OR2 smoke tag}"; shift ;;
        --standalone) standalone=1 ;;
        --skip-local-tests) skip=1 ;;
        --dry-run) dry=1 ;;
        --mode|--mode=*|--verify-only|--dataset=*|--run-tag=*|--max-orders=*)
            printf 'Use wrapper-managed flags as documented (two arguments): %s\n' "$1" >&2; exit 2 ;;
        -h|--help)
            printf '%s\n' 'Usage: bash scripts/slurm/submit_step7_decoder_expctl.sh --dataset DATASET --run-tag TAG' \
                '  [--max-orders N] [--exact-batch-size N] [--arms ARM ...] [--fresh-covrl-reference]' \
                '  [--smoke-run-tag TAG] [--time TIME] [--mem MEM] [--cpus-per-task N] [--exclude HOSTS]' \
                '  [--dry-run] [--standalone] [--skip-local-tests]' \
                'Full OR2/IC requires a passing all-arm OR2 128-order smoke (default tag step7-or2-smoke128).'
            exit 0 ;;
        *) forward+=("$1") ;;
    esac
    shift
done
case "$dataset" in
    online_retail_ii) short=or2; full=2770; mem="${mem:-16G}"; cpus="${cpus:-2}" ;;
    instacart) short=ic; full=2000; mem="${mem:-32G}"; cpus="${cpus:-4}" ;;
    complete_journey) short=cj; full=1590; mem="${mem:-12G}"; cpus="${cpus:-2}" ;;
    *) printf 'Invalid or missing --dataset\n' >&2; exit 2 ;;
esac
if [[ ! "$tag" =~ ^[A-Za-z0-9_-]+$ || ! "$smoke_tag" =~ ^[A-Za-z0-9_-]+$ \
   || ! "$max_orders" =~ ^(0|[1-9][0-9]{0,3})$ || ! "$cpus" =~ ^[1-9][0-9]{0,2}$ \
   || ! "$mem" =~ ^[1-9][0-9]*[KkMmGgTt]?$ || ! "$exclude" =~ ^[A-Za-z0-9_,.-]*$ ]]; then
    printf 'Invalid tag, order cap or Slurm resource\n' >&2
    exit 2
fi
if [[ "$max_orders" -gt 0 && "$max_orders" -le 128 ]]; then
    walltime="${walltime:-01:00:00}"
else
    walltime="${walltime:-12:00:00}"
fi
if [[ ! "$walltime" =~ ^[0-9]+(-[0-9]+)?(:[0-9]+){0,2}$ ]]; then
    printf 'Invalid Slurm walltime\n' >&2
    exit 2
fi

cd "$proj"
args=(--dataset "$dataset" --run-tag "$tag" --max-orders "$max_orders" "${forward[@]}")
# Validate without executing main or loading any model.
/usr/bin/python3 -B -c '
import runpy, sys
runpy.run_path(sys.argv[1])["parse_args"](["--mode", "decoder_decomp", *sys.argv[2:]])
' "$script" "${args[@]}"

name="recsys-step7-decoder-$short-$tag"
logs="$proj/outputs/logs"
printf -v receipt '.venv/bin/python -B %q --mode decoder_decomp --verify-only' "$script"
printf -v suffix ' %q' "${args[@]}"
receipt+="$suffix"
on_success="Ack and verify this allocation using $receipt. Review C.1, C/D slot-1 equivalence, A/D endpoint parity, paired intervals and throughput; after OR2 smoke use measured walltime to size the requested full runs."
on_fail="Ack this allocation. Inspect $logs/$name-<job>.out and .err for the first failure. If endpoint parity or slot-1 equivalence fails, do not advance or substitute cached results."

render() {
    local line
    while IFS= read -r line; do
        case "$line" in
            '#SBATCH --job-name='*) printf '#SBATCH --job-name=%s\n' "$name" ;;
            '#SBATCH --cpus-per-task='*) printf '#SBATCH --cpus-per-task=%s\n' "$cpus" ;;
            '#SBATCH --mem='*) printf '#SBATCH --mem=%s\n' "$mem" ;;
            '#SBATCH --time='*) printf '#SBATCH --time=%s\n' "$walltime" ;;
            '#SBATCH --exclude='*) if [[ -n "$exclude" ]]; then printf '#SBATCH --exclude=%s\n' "$exclude"; fi ;;
            '#SBATCH --output='*) printf '#SBATCH --output=%s/%s-%%j.out\n' "$logs" "$name" ;;
            '#SBATCH --error='*) printf '#SBATCH --error=%s/%s-%%j.err\n' "$logs" "$name" ;;
            '#!'*|'#SBATCH '*) printf '%s\n' "$line" ;;
            *) break ;;
        esac
    done < "$template"
    printf 'exec bash %q' "$template"
    printf ' %q' "${args[@]}"
    printf '\n'
}

if [[ "$dry" == 1 ]]; then
    spec="$logs/generated_sbatch/$name.sbatch"
else
    if [[ "$dataset" != complete_journey && ("$max_orders" == 0 || "$max_orders" == "$full") ]]; then
        .venv/bin/python -B -c '
import runpy, sys
runpy.run_path(sys.argv[1])["verify_decoder_smoke"](sys.argv[2])
' "$script" "$smoke_tag"
    fi
    if [[ "$skip" == 1 ]]; then
        /usr/bin/python3 -B scripts/verify_repo.py --skip-imports
    else
        .venv/bin/python -B scripts/verify_repo.py
        .venv/bin/python -B -m pytest -q -p no:cacheprovider tests
    fi
    mkdir -p "$logs/generated_sbatch"
    spec="$(mktemp "$logs/generated_sbatch/$name.XXXXXX.sbatch")"
    render > "$spec"
    bash -n "$spec"
fi

cmd=(/usr/bin/python3 /persist_data/home/guisongxia/bin/expctl submit --script "$spec" --name "$name"
     --workdir "$proj" --metrics-cmd "$receipt" --on-success "$on_success" --on-fail "$on_fail")
if [[ "$standalone" == 1 ]]; then cmd+=(--standalone); fi
if [[ "$dry" == 1 ]]; then
    render
    printf 'Receipt: %s\n' "$receipt"
    printf '%q ' "${cmd[@]}"
    printf '\n'
    exit 0
fi
exec "${cmd[@]}"
