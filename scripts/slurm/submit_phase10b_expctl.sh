#!/usr/bin/env bash
set -euo pipefail

proj="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
script=scripts/18_run_sid_modality_and_fig10.py
dataset="" mode="" modality="" walltime="" seed=13
exclude=gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu43,gpu48
dry=0 skip=0 aggregate=0
forward=()

while (($#)); do
    case "$1" in
        --dataset) dataset="${2:?Missing dataset}"; shift ;;
        --mode) mode="${2:?Missing mode}"; shift ;;
        --modality) modality="${2:?Missing modality}"; shift ;;
        --seed) seed="${2:?Missing seed}"; shift ;;
        --time) walltime="${2:?Missing walltime}"; shift ;;
        --exclude) exclude="${2?Missing host list}"; shift ;;
        --aggregate-modalities) aggregate=1; forward+=("$1") ;;
        --standalone) ;; # This frontend always submits in standalone mode.
        --skip-local-tests) skip=1 ;;
        --dry-run) dry=1 ;;
        --verify-only|--verify-mode|--verify-mode=*|--expected-job-id|--expected-job-id=*|--dataset=*|--mode=*|--modality=*|--seed=*)
            printf 'Submitter controls flag or requires a separate value: %s\n' "$1" >&2; exit 2 ;;
        -h|--help)
            printf '%s\n' 'Usage: bash scripts/slurm/submit_phase10b_expctl.sh --dataset DATASET --mode MODE' \
                '  MODE: build_sids | train_eval_sid | fig10_benchmark' \
                '  train_eval_sid: --modality MODALITY [--eval-exact4tok] [--max-orders N]' \
                '  Aggregation only: --mode train_eval_sid --aggregate-modalities (omit --modality)' \
                '  [--standalone] [--skip-local-tests] [--dry-run] [--time TIME] [--exclude HOSTS]' \
                '  Additional runner flags are forwarded unchanged. Dry-run never submits or creates files.'
            exit 0 ;;
        *) forward+=("$1") ;;
    esac
    shift
done

case "$dataset" in
    online_retail_ii) short=or2; mem=16G; cpus=2 ;;
    complete_journey) short=cj; mem=16G; cpus=2 ;;
    instacart) short=ic; mem=32G; cpus=4 ;;
    *) printf 'Invalid or missing --dataset\n' >&2; exit 2 ;;
esac

args=(--dataset "$dataset" --seed "$seed" "${forward[@]}")
gpu=1
case "$mode" in
    build_sids)
        template=17_phase10b_sid_modality.sbatch; label=sids; walltime="${walltime:-02:00:00}" ;;
    train_eval_sid)
        template=17_phase10b_sid_modality.sbatch
        if [[ -n "$modality" ]]; then
            label="sid-$modality"; walltime="${walltime:-24:00:00}"
        elif ((aggregate)); then
            label=sid-aggregate; gpu=0; walltime="${walltime:-02:00:00}"
        else
            printf 'Select a modality or --aggregate-modalities\n' >&2; exit 2
        fi ;;
    fig10_benchmark)
        template=18_phase10b_fig10_bench.sbatch; label=fig10; walltime="${walltime:-04:00:00}" ;;
    *) printf 'Invalid or missing --mode\n' >&2; exit 2 ;;
esac
if [[ ! "$walltime" =~ ^[0-9]+(-[0-9]+)?(:[0-9]+){0,2}$ || ! "$exclude" =~ ^[A-Za-z0-9_,.-]*$ ]]; then
    printf 'Invalid Slurm walltime or excluded host list\n' >&2; exit 2
fi
if [[ -n "$modality" ]]; then args+=(--modality "$modality"); fi

cd "$proj"
# Validate the complete CLI without touching CUDA or loading external weights.
/usr/bin/python3 -B -c '
import runpy, sys
runpy.run_path(sys.argv[1])["parse_args"](sys.argv[2:])
' "$script" --mode "$mode" "${args[@]}"

logs="$proj/outputs/logs"
template="$proj/scripts/slurm/$template"
name="recsys-step10b-$short-$label-s$seed"
receipt=".venv/bin/python -B $script --mode verify-only --verify-mode $mode"
printf -v suffix ' %q' "${args[@]}"
receipt+="$suffix"
on_success="Ack and run $receipt. Check SID collision/cold counts or Appendix C.1 as applicable; when all three SID arms pass, run the matching aggregation; for Fig. 10 verify all 18 measured methods and the full-cohort quality source."
on_fail="Ack and inspect $logs/$name-<job>.err and .out; verify the selected mode's inputs and receipt. Do not reuse unverified or mismatched modality artifacts."

render() {
    local line
    while IFS= read -r line; do
        case "$line" in
            '#SBATCH --job-name='*) printf '#SBATCH --job-name=%s\n' "$name" ;;
            '#SBATCH --cpus-per-task='*) printf '#SBATCH --cpus-per-task=%s\n' "$cpus" ;;
            '#SBATCH --mem='*) printf '#SBATCH --mem=%s\n' "$mem" ;;
            '#SBATCH --time='*) printf '#SBATCH --time=%s\n' "$walltime" ;;
            '#SBATCH --gres='*) if ((gpu)); then printf '%s\n' "$line"; fi ;;
            '#SBATCH --exclude='*) if [[ -n "$exclude" ]]; then printf '#SBATCH --exclude=%s\n' "$exclude"; fi ;;
            '#SBATCH --output='*) printf '#SBATCH --output=%s/%s-%%j.out\n' "$logs" "$name" ;;
            '#SBATCH --error='*) printf '#SBATCH --error=%s/%s-%%j.err\n' "$logs" "$name" ;;
            '#!'*|'#SBATCH '*) printf '%s\n' "$line" ;;
            *) break ;;
        esac
    done < "$template"
    printf 'exec bash %q' "$template"
    if [[ "$mode" != fig10_benchmark ]]; then printf ' --mode %q' "$mode"; fi
    printf ' %q' "${args[@]}"
    printf '\n'
}

if ((dry)); then
    spec="$logs/generated_sbatch/$name.sbatch"
else
    if ((skip)); then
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

cmd=(/usr/bin/python3 /persist_data/home/guisongxia/bin/expctl submit --standalone --script "$spec"
     --name "$name" --workdir "$proj" --metrics-cmd "$receipt" --on-success "$on_success" --on-fail "$on_fail")
if ((dry)); then
    render
    printf 'Receipt: %s\n' "$receipt"
    printf '%q ' "${cmd[@]}"
    printf '\n'
    exit 0
fi
exec "${cmd[@]}"
