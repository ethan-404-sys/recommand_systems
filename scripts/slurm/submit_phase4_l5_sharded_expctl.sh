#!/usr/bin/env bash
# Inference: --dataset DATASET --run-tag TAG [--num-shards S]
#   [--methods 'LLM-Rerank' 'LLM-Cat->Item' 'LLM-SID-Gen' 'LLM-SID-Gen+CovRL']
#   Supply --cat-checkpoint, --sft-checkpoint and/or --covrl-checkpoint for each selected adapter.
# Both wrappers: [--mem NODE_MEM] [--cpus-per-task N] [--time TIME] [--exclude HOSTS]
#   [--standalone] [--skip-local-tests] [--dry-run]. Other flags go to the Python parser.
set -euo pipefail

phase4_submit() {
    local kind="$1" proj dataset="" tag="" shards="" cpus="" mem="" walltime=""
    local exclude=gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu43,gpu48 dry=0 standalone=0 skip=0 per_gpu short
    local template py_script name log_dir spec receipt suffix on_success on_fail preview
    local -a forward=() manifest=() python_args=() cmd=()
    shift
    proj="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
    case "$kind" in
        sharded) template="$proj/scripts/slurm/07_phase4_l5_sharded_infer.sbatch"
                 py_script=scripts/11_run_l5_sharded_infer.py ;;
        ablations) template="$proj/scripts/slurm/08_phase4_l5_ablations.sbatch"
                   py_script=scripts/12_run_l5_ablations.py ;;
        *) return 2 ;;
    esac
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --dataset) dataset="${2:?Missing dataset}"; shift ;;
            --run-tag) tag="${2:?Missing run tag}"; shift ;;
            --num-shards) shards="${2:?Missing shard count}"; shift ;;
            --cpus-per-task) cpus="${2:?Missing CPU count}"; shift ;;
            --mem) mem="${2:?Missing node memory}"; shift ;;
            --time) walltime="${2:?Missing walltime}"; shift ;;
            --exclude) exclude="${2?Missing exclude list}"; shift ;;
            --dry-run) dry=1 ;;
            --standalone) standalone=1 ;;
            --skip-local-tests) skip=1 ;;
            --verify-only|--merge-shards|--shard-idx|--shard-idx=*|--same-job-shards|--num-shards=*)
                printf 'Execution mode and shard count are managed by this wrapper: %s\n' "$1" >&2; return 2 ;;
            -h|--help)
                if [[ "$kind" == sharded ]]; then
                    sed -n '2,6p' "$proj/scripts/slurm/submit_phase4_l5_sharded_expctl.sh"
                else
                    sed -n '2,6p' "$proj/scripts/slurm/submit_phase4_l5_ablations_expctl.sh"
                fi
                (cd "$proj" && /usr/bin/python3 -B "$py_script" --help)
                return ;;
            *) forward+=("$1") ;;
        esac
        shift
    done
    case "$dataset" in
        instacart) short=ic; per_gpu=32; cpus="${cpus:-4}" ;;
        complete_journey) short=cj; per_gpu=12; cpus="${cpus:-2}" ;;
        online_retail_ii) short=or2; per_gpu=16; cpus="${cpus:-2}" ;;
        *) printf 'Use --dataset instacart, complete_journey, or online_retail_ii\n' >&2; return 2 ;;
    esac
    if [[ "$kind" == sharded ]]; then
        if [[ -z "$shards" ]]; then
            if [[ "$dataset" == instacart ]]; then shards=4; else shards=1; fi
        fi
        walltime="${walltime:-12:00:00}"
    else
        if [[ -n "$shards" ]]; then printf '%s\n' '--num-shards is only for sharded inference' >&2; return 2; fi
        shards=1
        walltime="${walltime:-24:00:00}"
    fi
    if [[ ! "$tag" =~ ^[A-Za-z0-9_-]+$ || ! "$shards" =~ ^[1-9][0-9]{0,2}$ \
        || ! "$cpus" =~ ^[1-9][0-9]{0,2}$ || ! "$exclude" =~ ^[A-Za-z0-9_,.-]*$ \
        || ! "$walltime" =~ ^[0-9]+(-[0-9]+)?(:[0-9]+){0,2}$ ]]; then
        printf 'Invalid tag or Slurm resource\n' >&2; return 2
    fi
    mem="${mem:-$((per_gpu * shards))G}"
    if [[ ! "$mem" =~ ^[1-9][0-9]*[KkMmGgTt]?$ ]]; then
        printf 'Invalid node memory\n' >&2; return 2
    fi
    name="recsys-phase4-l5-${kind}-${short}-${tag}"
    log_dir="$proj/outputs/logs"
    preview="$log_dir/generated_sbatch/$name.sbatch"
    python_args=(--dataset "$dataset" --run-tag "$tag" "${forward[@]}")
    manifest=("${python_args[@]}")
    if [[ "$kind" == sharded ]]; then manifest+=(--num-shards "$shards" --same-job-shards); fi
    cd "$proj"
    # Validate the actual parser in lightweight mode; never call main or load weights.
    /usr/bin/python3 -B -c '
import runpy, sys
runpy.run_path(sys.argv[1])["parse_args"](["--verify-only", *sys.argv[2:]])
' "$py_script" "${manifest[@]}"
    printf -v receipt 'export PYTHONPATH=%q"${PYTHONPATH:+:$PYTHONPATH}"; .venv/bin/python -B %q --verify-only' \
        "$proj/src" "$py_script"
    printf -v suffix ' %q' "${manifest[@]}"
    receipt+="$suffix"
    on_success="Ack this allocation and check $receipt. Report cohort, Appendix C.1, paired intervals, audits and latency; do not launch follow-ups implicitly."
    on_fail="Ack this allocation; inspect $log_dir/$name-<job>.out and .err and the first failing shard or evaluation gate. Do not accept an older receipt; diagnose before any rerun."

    phase4_render() {
        local line
        while IFS= read -r line; do
            case "$line" in
                '#SBATCH --job-name='*) printf '#SBATCH --job-name=%s\n' "$name" ;;
                '#SBATCH --ntasks='*) printf '#SBATCH --ntasks=%s\n' "$shards" ;;
                '#SBATCH --gres='*) printf '#SBATCH --gres=gpu:%s\n' "$shards" ;;
                '#SBATCH --cpus-per-task='*) printf '#SBATCH --cpus-per-task=%s\n' "$cpus" ;;
                '#SBATCH --mem='*) printf '#SBATCH --mem=%s\n' "$mem" ;;
                '#SBATCH --time='*) printf '#SBATCH --time=%s\n' "$walltime" ;;
                '#SBATCH --exclude='*) if [[ -n "$exclude" ]]; then printf '#SBATCH --exclude=%s\n' "$exclude"; fi ;;
                '#SBATCH --output='*) printf '#SBATCH --output=%s/%s-%%j.out\n' "$log_dir" "$name" ;;
                '#SBATCH --error='*) printf '#SBATCH --error=%s/%s-%%j.err\n' "$log_dir" "$name" ;;
                '#!'*|'#SBATCH '*) printf '%s\n' "$line" ;;
                *) break ;;
            esac
        done < "$template"
        printf 'exec bash %q' "$template"
        printf ' %q' "${python_args[@]}"
        printf '\n'
    }

    if [[ "$dry" == 1 ]]; then
        spec="$preview"
    else
        export PYTHONPATH="$proj/src${PYTHONPATH:+:$PYTHONPATH}"
        if [[ "$skip" == 1 ]]; then
            /usr/bin/python3 -B scripts/verify_repo.py --skip-imports
        else
            .venv/bin/python -B scripts/verify_repo.py
            .venv/bin/python -B -m pytest -q -p no:cacheprovider tests
        fi
        mkdir -p "$log_dir/generated_sbatch"
        spec="$(mktemp "$log_dir/generated_sbatch/$name.XXXXXX.sbatch")"
        phase4_render > "$spec"
        bash -n "$spec"
    fi
    cmd=(/usr/bin/python3 /persist_data/home/guisongxia/bin/expctl submit --script "$spec" --name "$name"
         --workdir "$proj" --metrics-cmd "$receipt" --on-success "$on_success" --on-fail "$on_fail")
    if [[ "$standalone" == 1 ]]; then cmd+=(--standalone); fi
    if [[ "$dry" == 1 ]]; then
        phase4_render
        printf 'Receipt: %s\n' "$receipt"
        printf '%q ' "${cmd[@]}"
        printf '\n'
        return 0
    fi
    exec "${cmd[@]}"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    phase4_submit sharded "$@"
fi
