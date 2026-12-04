#!/usr/bin/env bash
set -euo pipefail

proj="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
script=scripts/17_run_ar_mechanisms.py
exclude="gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu43,gpu48"
phase="" dataset="" variant=all scope=eval dependency="" walltime="" cpus="" mem=""
skip=0 dry=0 standalone=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --phase) phase="${2:?Pass train or eval}"; shift ;;
        --dataset) dataset="${2:?Pass a dataset}"; shift ;;
        --variant) variant="${2:?Pass a variant}"; shift ;;
        --scope) scope="${2:?Pass an eval mode or eval}"; shift ;;
        --dependency) dependency="${2:?Pass a numeric Slurm job ID}"; shift ;;
        --time) walltime="${2:?Pass a Slurm walltime}"; shift ;;
        --cpus-per-task) cpus="${2:?Pass a CPU count}"; shift ;;
        --mem) mem="${2:?Pass a memory request}"; shift ;;
        --exclude) exclude="${2?Pass an exclusion list (possibly empty)}"; shift ;;
        --skip-local-tests) skip=1 ;;
        --dry-run) dry=1 ;;
        --standalone) standalone=1 ;;
        -h|--help)
            printf '%s\n' 'Usage: bash scripts/slurm/submit_step9_expctl.sh --phase {train,eval} --dataset DATASET' \
                '  [--variant {all,ar_cat,ar_no_o,ar_no_h,ar_fixed}]' \
                '  [--scope {eval,table9a_eval,table9b_tost,fig8_frontiers,fig9_dependence}]' \
                '  [--dependency TRAIN_JOB_ID] [--time TIME] [--cpus-per-task N] [--mem RAM] [--exclude HOSTS]' \
                '  [--dry-run] [--standalone] [--skip-local-tests]' \
                'Pass a training job ID to --dependency for an afterok eval job, or submit eval after passing train receipts.'
            exit 0 ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
    esac
    shift
done

die() { printf '%s\n' "$*" >&2; exit 2; }
if [[ "$phase" == eval && "$scope" == fig9_dependence ]]; then
    cpus="${cpus:-2}"
    mem="${mem:-16G}"
fi
case "$dataset" in
    instacart) short=ic; cpus="${cpus:-4}"; mem="${mem:-32G}" ;;
    online_retail_ii) short=or2; cpus="${cpus:-2}"; mem="${mem:-16G}" ;;
    complete_journey) short=cj; cpus="${cpus:-2}"; mem="${mem:-12G}" ;;
    *) die "Invalid or missing --dataset" ;;
esac
case "$variant" in
    all|ar_cat|ar_no_o|ar_no_h|ar_fixed) ;;
    *) die "Invalid --variant" ;;
esac
case "$scope" in
    eval|table9a_eval|table9b_tost|fig8_frontiers|fig9_dependence) ;;
    *) die "Invalid --scope" ;;
esac
case "$phase" in
    train)
        [[ "$dataset" != complete_journey && "$scope" == eval && -z "$dependency" ]] || die "Invalid training options"
        template="$proj/scripts/slurm/15_step9_ar_train.sbatch"
        args=(--dataset "$dataset" --variant "$variant")
        receipt_scope=train_ablations
        name="step9-train-$short-$variant"
        if [[ "$dataset" == instacart && "$variant" == all ]]; then
            walltime="${walltime:-36:00:00}"
        else
            walltime="${walltime:-12:00:00}"
        fi
        ;;
    eval)
        [[ "$variant" == all ]] || die "--variant is only for training"
        [[ "$dataset" != complete_journey || "$scope" != table9a_eval ]] || die "CJ has no Step 9 ablations"
        template="$proj/scripts/slurm/16_step9_ar_eval_frontiers.sbatch"
        args=("$dataset" "$scope")
        receipt_scope="$scope"
        name="step9-eval-$short-$scope"
        if [[ "$scope" == fig9_dependence ]]; then
            walltime="${walltime:-04:00:00}"
        elif [[ "$dataset" == instacart ]]; then
            walltime="${walltime:-72:00:00}"
        else
            walltime="${walltime:-24:00:00}"
        fi
        ;;
    *) die "Specify --phase train or --phase eval" ;;
esac
[[ "$dependency" =~ ^([1-9][0-9]*)?$ && "$cpus" =~ ^[1-9][0-9]*$ &&
   "$mem" =~ ^[1-9][0-9]*[KkMmGgTt]?$ && "$exclude" =~ ^[A-Za-z0-9_,.-]*$ &&
   "$walltime" =~ ^[0-9]+(-[0-9]+)?(:[0-9]+){0,2}$ ]] || die "Invalid Slurm resources or dependency"

cd "$proj"
logs="$proj/outputs/logs"
printf -v receipt '/usr/bin/python3 -B %q --mode verify-only --dataset %q --receipt-for %q --variant %q' \
    "$script" "$dataset" "$receipt_scope" "$variant"
if [[ "$phase" == train ]]; then
    on_success="Ack this Step 9 allocation and run $receipt. Once all four Step 9 variants pass, run the eval allocation and verify Appendix C.1, contrasts, exact check, and timing receipts."
else
    on_success="Ack this Step 9 allocation and run $receipt. Inspect Appendix C.1, independent draw utility, exact solver gap, Holm and TOST, and Fig. 8/9 protocol where applicable."
fi
on_fail="Ack and inspect $logs/$name-<job>.err and .out. Resolve the first failure; do not substitute old receipts or change the cohort or SESOI."

render() {
    local line
    while IFS= read -r line; do
        case "$line" in
            '#SBATCH --job-name='*) printf '#SBATCH --job-name=%s\n' "$name" ;;
            '#SBATCH --cpus-per-task='*) printf '#SBATCH --cpus-per-task=%s\n' "$cpus" ;;
            '#SBATCH --mem='*) printf '#SBATCH --mem=%s\n' "$mem" ;;
            '#SBATCH --time='*) printf '#SBATCH --time=%s\n' "$walltime" ;;
            '#SBATCH --exclude='*) if [[ -n "$exclude" ]]; then printf '#SBATCH --exclude=%s\n' "$exclude"; fi ;;
            '#SBATCH --gres='*) if [[ "$scope" != fig9_dependence ]]; then printf '%s\n' "$line"; fi ;;
            '#SBATCH --output='*) printf '#SBATCH --output=%s/%s-%%j.out\n' "$logs" "$name" ;;
            '#SBATCH --error='*) printf '#SBATCH --error=%s/%s-%%j.err\n' "$logs" "$name" ;;
            '#!'*|'#SBATCH '*) printf '%s\n' "$line" ;;
            *) break ;;
        esac
    done < "$template"
    if [[ -n "$dependency" ]]; then
        printf '#SBATCH --dependency=afterok:%s\n' "$dependency"
    fi
    printf 'exec bash %q' "$template"
    printf ' %q' "${args[@]}"
    printf '\n'
}

if [[ "$dry" == 1 ]]; then
    spec="$logs/generated_sbatch/$name.sbatch"
else
    if [[ "$skip" == 1 ]]; then
        /usr/bin/python3 -B scripts/verify_repo.py --skip-imports
    else
        .venv/bin/python -B scripts/verify_repo.py
        .venv/bin/python -B -m pytest -q -p no:cacheprovider tests
    fi
    if [[ "$phase" == eval && -z "$dependency" && "$dataset" != complete_journey &&
          ("$scope" == eval || "$scope" == table9a_eval) ]]; then
        /usr/bin/python3 -B "$script" --mode verify-only --receipt-for train_ablations --dataset "$dataset"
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
