#!/usr/bin/env bash
# Table 10: --dataset DATASET --run-tag TAG --sft-checkpoint DIR
#   [--max-test-orders N] [--sid-score-batch-size N] [--infer-batch-size N]
#   Optional training flags assert saved Step 2 settings; omitted values are inherited.
#   [--mem NODE_MEM] [--cpus-per-task N] [--time TIME] [--exclude HOSTS]
#   [--standalone] [--skip-local-tests] [--dry-run]
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/submit_phase4_l5_sharded_expctl.sh"
phase4_submit ablations "$@"
