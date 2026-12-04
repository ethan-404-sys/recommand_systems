#!/usr/bin/env bash
set -euo pipefail

proj="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
mode="" dataset="" tasks="" cpus="" mem="" walltime="" device=""
exclude="gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu43,gpu48"
standalone=0 skip=0 dry=0 order_cap=0 pilot=0 only_table11=0 setting=""
forward=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode) mode="${2:?Missing mode}"; shift ;;
        --dataset) dataset="${2:?Missing dataset}"; shift ;;
        --num-shards) tasks="${2:?Missing shard count}"; shift ;;
        --cpus-per-task) cpus="${2:?Missing CPU count}"; shift ;;
        --time) walltime="${2:?Missing time request}"; shift ;;
        --mem) mem="${2:?Missing memory request}"; shift ;;
        --exclude) exclude="${2?Missing exclude list}"; shift ;;
        --device) device="${2:?Missing device}"; shift ;;
        --max-orders) order_cap=1; forward+=("$1" "${2:?Missing order cap}"); shift ;;
        --setting) setting="${2:?Missing Table 11 setting}"; forward+=("$1" "$setting"); shift ;;
        --cohort-pilot2k) pilot=1; forward+=("$1") ;;
        --only-table11) only_table11=1; forward+=("$1") ;;
        --standalone) standalone=1 ;;
        --skip-local-tests) skip=1 ;;
        --dry-run) dry=1 ;;
        --shard-idx*|--merge-shards|--verify-only|--num-shards=*|--mode=*|--dataset=*|--device=*|--help=*)
            printf 'Unsupported wrapper argument: %s\n' "$1" >&2; exit 2 ;;
        -h|--help)
            printf '%s\n' 'Usage: bash scripts/slurm/submit_step8_expctl.sh --mode MODE --dataset DATASET [options]' \
              'Modes: cpu_tables, l5_selection, l5_leave_one, l5_table11_gaps, appendix_c2_probe' \
              'IC full L5 defaults to 4 shards/GPUs; CJ/OR2 use one. C.2 defaults to CPU.' \
              'Options: --num-shards {1,4} --device {cpu,cuda} --setting NAME --cohort-pilot2k --max-orders N' \
              'CPU: --only-table11 or --skip-table11. Resources: --time T --mem M --cpus-per-task N --exclude HOSTS.' \
              'Submission: --standalone --skip-local-tests --dry-run'
            exit 0 ;;
        *) forward+=("$1") ;;
    esac
    shift
done
case "$dataset" in
    instacart) short=ic ;;
    online_retail_ii) short=or2 ;;
    complete_journey) short=cj ;;
    all) short=all ;;
    *) printf 'Invalid or missing dataset\n' >&2; exit 2 ;;
esac
if [[ "$mode" == cpu_tables ]]; then
    [[ -z "$tasks$device" ]] || { printf 'CPU tables do not take GPU/shard options\n' >&2; exit 2; }
    template="$proj/scripts/slurm/13_step8_cpu_tables.sbatch"
    script=scripts/07_build_figures_tables.py
    tasks=1 gpus=0
    if [[ "$dataset" == instacart || "$dataset" == all || "$only_table11" == 1 ]]; then
        cpus="${cpus:-4}" mem="${mem:-32G}" walltime="${walltime:-12:00:00}"
    else
        cpus="${cpus:-2}" mem="${mem:-16G}" walltime="${walltime:-04:00:00}"
    fi
    args=(--dataset "$dataset" "${forward[@]}")
    verify_args=("${args[@]}")
else
    template="$proj/scripts/slurm/14_step8_gpu_l5_gaps.sbatch"
    script=scripts/15_step8_l5_gaps_and_probe.py
    if [[ "$mode" == appendix_c2_probe ]]; then
        device="${device:-cpu}" tasks="${tasks:-1}"
        [[ "$tasks" == 1 ]] || { printf 'C.2 requires one task\n' >&2; exit 2; }
        gpus=0
        [[ "$device" != cuda ]] || gpus=1
    else
        device="${device:-cuda}"
        if [[ "$dataset" == instacart && "$order_cap" == 0 && "$pilot" == 0 ]]; then
            tasks="${tasks:-4}"
        else
            tasks="${tasks:-1}"
        fi
        [[ "$tasks" == 1 || ( "$dataset" == instacart && "$tasks" == 4 ) ]] ||
            { printf 'Only Instacart can use four shards\n' >&2; exit 2; }
        gpus="$tasks"
    fi
    if [[ "$tasks" == 4 ]]; then
        cpus="${cpus:-4}" mem="${mem:-96G}" walltime="${walltime:-12:00:00}"
    elif [[ "$dataset" == instacart ]]; then
        cpus="${cpus:-4}" mem="${mem:-32G}" walltime="${walltime:-12:00:00}"
    elif [[ "$dataset" == online_retail_ii ]]; then
        cpus="${cpus:-2}" mem="${mem:-16G}" walltime="${walltime:-04:00:00}"
    else
        cpus="${cpus:-2}" mem="${mem:-12G}" walltime="${walltime:-04:00:00}"
    fi
    args=(--mode "$mode" --dataset "$dataset" --device "$device" "${forward[@]}")
    verify_args=("${args[@]}" --num-shards "$tasks")
fi
if [[ ! "$cpus" =~ ^[1-9][0-9]{0,2}$ || ! "$mem" =~ ^[1-9][0-9]*[KkMmGgTt]?$ \
      || ! "$walltime" =~ ^[0-9]+(-[0-9]+)?(:[0-9]+){0,2}$ || ! "$exclude" =~ ^[A-Za-z0-9_,.-]*$ ]]; then
    printf 'Invalid Slurm resources\n' >&2
    exit 2
fi
cd "$proj"
/usr/bin/python3 -B -c '
import runpy, sys
runpy.run_path(sys.argv[1])["parse_args"](sys.argv[2:])
' "$script" "${verify_args[@]}"

name="recsys-step8-${mode//_/-}-$short"
[[ -z "$setting" ]] || name+="-${setting#instacart_}"
logs="$proj/outputs/logs"
printf -v metrics '.venv/bin/python -B %q --verify-only' "$script"
printf -v suffix ' %q' "${verify_args[@]}"
metrics+="$suffix"
on_success="Verify Step 8 output receipt: $metrics. Inspect cohort, C.1 and stats; after completing all L5 selection jobs refresh Table 7 with cpu_tables; after the four full Table 11 gap settings refresh --only-table11."
on_fail="Inspect $logs/$name-<job>.out and .err. Do not publish incomplete shards or substitute test/pilot rows. Fix the first failing contract and resubmit only the affected mode."

render() {
    printf '%s\n' '#!/usr/bin/env bash' '#SBATCH --partition=gre' '#SBATCH --nodes=1'
    printf '#SBATCH --job-name=%s\n#SBATCH --ntasks=%s\n#SBATCH --cpus-per-task=%s\n#SBATCH --mem=%s\n#SBATCH --time=%s\n' \
        "$name" "$tasks" "$cpus" "$mem" "$walltime"
    [[ "$gpus" == 0 ]] || printf '#SBATCH --gres=gpu:%s\n' "$gpus"
    [[ -z "$exclude" ]] || printf '#SBATCH --exclude=%s\n' "$exclude"
    printf '#SBATCH --output=%s/%s-%%j.out\n#SBATCH --error=%s/%s-%%j.err\n' "$logs" "$name" "$logs" "$name"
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
    mkdir -p "$logs/generated_sbatch"
    spec="$(mktemp "$logs/generated_sbatch/$name.XXXXXX.sbatch")"
    render > "$spec"
    bash -n "$spec"
fi
cmd=(/usr/bin/python3 /persist_data/home/guisongxia/bin/expctl submit --script "$spec" --name "$name"
     --workdir "$proj" --metrics-cmd "$metrics" --on-success "$on_success" --on-fail "$on_fail")
[[ "$standalone" == 0 ]] || cmd+=(--standalone)
if [[ "$dry" == 1 ]]; then
    render
    printf 'Receipt: %s\n' "$metrics"
    printf '%q ' "${cmd[@]}"
    printf '\n'
    exit 0
fi
exec "${cmd[@]}"
