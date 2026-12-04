#!/usr/bin/env bash
# Submit selected Table 11 settings or --assemble-table11 via expctl.
#   [--settings SETTING ...] [--run-tag TAG] [--seed N] [--max-test-orders N]
#   [--cpus-per-task N] [--mem SIZE] [--time TIME] [--exclude HOSTS]
#   [--standalone] [--skip-local-tests] [--dry-run]
# Additional arguments are passed to the Table 11 runner.
set -euo pipefail

PROJ="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
runner=scripts/13_run_sec9_robustness.py
template="$PROJ/scripts/slurm/09_phase5_sec9_robustness.sbatch"
log_dir="$PROJ/outputs/logs"
exclude=gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu43,gpu48
cpus="" mem="" wall="" dry=0 standalone=0 skip=0
forward=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --cpus-per-task) cpus="${2:?Missing CPU count}"; shift ;;
        --mem) mem="${2:?Missing memory}"; shift ;;
        --time) wall="${2:?Missing time limit}"; shift ;;
        --exclude) exclude="${2?Missing excluded nodes}"; shift ;;
        --standalone) standalone=1 ;;
        --skip-local-tests) skip=1 ;;
        --dry-run) dry=1 ;;
        --verify-only) printf '%s\n' 'Run receipt checks directly with the Python runner.' >&2; exit 2 ;;
        -h|--help) sed -n '2,6p' "$0"; exec /usr/bin/python3 -B "$PROJ/$runner" --help ;;
        *) forward+=("$1") ;;
    esac
    shift
done

cd "$PROJ"
# Validate the same CLI as the compute job, without importing any ML packages.
plan=$(/usr/bin/python3 -B -c '
import runpy, sys
m = runpy.run_path(sys.argv[1])
a = m["parse_args"](sys.argv[2:])
if m["ANON"] in a.settings and not a.assemble_table11 and a.cj_sft_checkpoint is None:
    sys.exit("--cj-sft-checkpoint is required for complete_journey_anonymized_names")
label = "assemble" if a.assemble_table11 else a.settings[0].replace("instacart_", "ic_").replace("complete_journey_", "cj_")
print(m["allocation"](a), a.run_tag, a.seed, label)
' "$runner" "${forward[@]}")
read -r resource tag seed label <<< "$plan"
case "$resource" in
    cpu) cpus="${cpus:-2}"; mem="${mem:-16G}"; wall="${wall:-04:00:00}" ;;
    ic) cpus="${cpus:-4}"; mem="${mem:-32G}"; wall="${wall:-12:00:00}" ;;
    cj) cpus="${cpus:-2}"; mem="${mem:-12G}"; wall="${wall:-04:00:00}" ;;
    *) exit 2 ;;
esac
if [[ ! "$cpus" =~ ^[1-9][0-9]*$ || ! "$mem" =~ ^[1-9][0-9]*[KkMmGgTt]?$ \
    || ! "$exclude" =~ ^[A-Za-z0-9_,.-]*$ || ! "$wall" =~ ^[0-9]+(-[0-9]+)?(:[0-9]+){0,2}$ ]]; then
    printf 'Invalid Slurm resource\n' >&2
    exit 2
fi
name="recsys-phase5-sec9-${label}-${tag}-s${seed}"
preview="$log_dir/generated_sbatch/$name.sbatch"
printf -v metrics 'export PYTHONPATH=%q"${PYTHONPATH:+:$PYTHONPATH}"; /usr/bin/python3 -B %q --verify-only' "$PROJ/src" "$runner"
if (("${#forward[@]}" > 0)); then
    printf -v quoted ' %q' "${forward[@]}"
    metrics+="$quoted"
fi
on_success="Ack the allocation; run $metrics and review cohort, paired intervals, and Appendix C.1. Assemble when all ten same-tag receipts pass."
on_fail="Ack the allocation; inspect $log_dir/$name-<job>.out and .err for the first failing setting. Diagnose before retrying with a fresh run tag; do not accept an older receipt."

render() {
    local line
    while IFS= read -r line; do
        case "$line" in
            '#SBATCH --job-name='*) printf '#SBATCH --job-name=%s\n' "$name" ;;
            '#SBATCH --gres='*) if [[ "$resource" != cpu ]]; then printf '%s\n' "$line"; fi ;;
            '#SBATCH --cpus-per-task='*) printf '#SBATCH --cpus-per-task=%s\n' "$cpus" ;;
            '#SBATCH --mem='*) printf '#SBATCH --mem=%s\n' "$mem" ;;
            '#SBATCH --time='*) printf '#SBATCH --time=%s\n' "$wall" ;;
            '#SBATCH --exclude='*) if [[ -n "$exclude" ]]; then printf '#SBATCH --exclude=%s\n' "$exclude"; fi ;;
            '#SBATCH --output='*) printf '#SBATCH --output=%s/%s-%%j.out\n' "$log_dir" "$name" ;;
            '#SBATCH --error='*) printf '#SBATCH --error=%s/%s-%%j.err\n' "$log_dir" "$name" ;;
            '#!'*|'#SBATCH '*) printf '%s\n' "$line" ;;
            *) break ;;
        esac
    done < "$template"
    printf 'exec bash %q' "$template"
    if (("${#forward[@]}" > 0)); then printf ' %q' "${forward[@]}"; fi
    printf '\n'
}

spec="$preview"
if [[ "$dry" == 0 ]]; then
    export PYTHONPATH="$PROJ/src${PYTHONPATH:+:$PYTHONPATH}"
    if [[ "$skip" == 1 ]]; then
        /usr/bin/python3 -B scripts/verify_repo.py --skip-imports
    else
        .venv/bin/python -B scripts/verify_repo.py
        .venv/bin/python -B -m pytest -q -p no:cacheprovider tests
    fi
    mkdir -p "$log_dir/generated_sbatch"
    spec="$(mktemp "$log_dir/generated_sbatch/$name.XXXXXX.sbatch")"
    render > "$spec"
    bash -n "$spec"
fi
cmd=(/usr/bin/python3 /persist_data/home/guisongxia/bin/expctl submit --script "$spec" --name "$name"
     --workdir "$PROJ" --metrics-cmd "$metrics" --on-success "$on_success" --on-fail "$on_fail")
if [[ "$standalone" == 1 ]]; then cmd+=(--standalone); fi
if [[ "$dry" == 1 ]]; then
    render
    printf 'Receipt: %s\n' "$metrics"
    printf '%q ' "${cmd[@]}"
    printf '\n'
else
    exec "${cmd[@]}"
fi
