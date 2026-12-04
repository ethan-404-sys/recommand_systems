#!/usr/bin/env bash
# Usage: bash scripts/slurm/submit_phase10a_expctl.sh [--skip-local-tests] [--standalone] [--dry-run]
set -euo pipefail

PROJ="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJ"
runner=scripts/16_run_phase10a_cpu.py
template=scripts/slurm/12_phase10a_cpu.sbatch
test_python="$PROJ/.venv/bin/python"
standalone=() dry=0 skip=0
for arg in "$@"; do
    case "$arg" in
        --skip-local-tests) skip=1 ;;
        --dry-run) dry=1 ;;
        --standalone) standalone=(--standalone) ;;
        -h|--help) sed -n '2p' "$0"; exit 0 ;;
        *) printf 'Unknown argument: %s\n' "$arg" >&2; exit 2 ;;
    esac
done

printf -v metrics '/usr/bin/python3 -B %q --verify-only --expected-job-id "${EXPCTL_SLURM_JOB_ID:?}"' "$runner"
on_success='Ack the wake and verify the artifact receipt for this job with scripts/16_run_phase10a_cpu.py --verify-only --expected-job-id <job_id>; review the three figures, paired routing deltas vs All-Cheap/random and the CJ exact/fallback cohorts, then update CURRENT_STATE.md with the observed H4 scope and go/no-go.'
on_fail='Ack the wake and inspect outputs/logs/phase10a-cpu-<job_id>.out and .err for the first failing input, memory or protocol check; do not accept earlier artifacts. Diagnose before resubmission.'
cmd=(/usr/bin/python3 /persist_data/home/guisongxia/bin/expctl submit
     --script "$PROJ/$template" --name recsys-phase10a-cpu --workdir "$PROJ"
     --metrics-cmd "$metrics" --on-success "$on_success" --on-fail "$on_fail" "${standalone[@]}")
if [[ "$dry" == 1 ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
    exit 0
fi

/usr/bin/python3 -B scripts/verify_repo.py --skip-imports
bash -n "$template"
if [[ "$skip" == 0 ]]; then
    export PYTHONPATH="$PROJ/src${PYTHONPATH:+:$PYTHONPATH}"
    "$test_python" -B -m pytest -q -p no:cacheprovider tests/test_phase10a_cpu.py
fi
mkdir -p outputs/logs
exec "${cmd[@]}"
