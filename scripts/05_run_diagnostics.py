"""Step 5: Run mandatory Appendix C.1 implementation checks on stored slates before analysis."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import pandas as pd

from slate_basket.evaluation.diagnostics import run_pre_analysis_checks
from slate_basket.evaluation.slate_store import load_slates

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Appendix C.1 diagnostics on stored slates.")
    parser.add_argument("--dataset", required=True, choices=["instacart", "complete_journey"])
    parser.add_argument("--pool-tag", default="main_N200")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    proc_dir = PROJECT_ROOT / "data" / "processed" / args.dataset
    pool_dir = PROJECT_ROOT / "data" / "pools" / args.dataset
    slate_path = PROJECT_ROOT / "outputs" / "slates" / args.dataset / f"slates_phase1_{args.pool_tag}_seed{args.seed}.parquet"

    slates_df = load_slates(slate_path)
    masks_df = pd.read_parquet(proc_dir / "masks.parquet")
    pools_df = pd.read_parquet(pool_dir / f"pools_{args.pool_tag}.parquet")

    report = run_pre_analysis_checks(slates_df, masks_df, pools_df, k_check=args.k)
    out_path = PROJECT_ROOT / "outputs" / "metrics" / f"diagnostics_{args.dataset}_{args.pool_tag}_seed{args.seed}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    all_passed = all(v["passed"] for v in report.values())
    print(json.dumps(report, indent=2), flush=True)
    if not all_passed:
        print("FAILED mandatory pre-analysis checks!", file=sys.stderr)
        sys.exit(1)
    print(f"ALL {len(report)} METHODS PASSED mandatory Appendix C.1 implementation checks.", flush=True)


if __name__ == "__main__":
    main()
