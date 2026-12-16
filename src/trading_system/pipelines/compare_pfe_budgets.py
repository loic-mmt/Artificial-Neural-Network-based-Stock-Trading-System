"""CPU budget selection, without changing PFE preparation or neural runners."""
from __future__ import annotations

import argparse
import json

from trading_system.training.feature_selection.comparison import BudgetConfig, compare_budgets


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screening-dir", default="artifacts/feature-selection/pfe-hourly-h5-v2")
    parser.add_argument("--output-dir", default="artifacts/feature-selection/pfe-hourly-h5-budgets-v1")
    parser.add_argument("--budgets", type=int, nargs="+", default=[256, 512, 1024])
    parser.add_argument("--stage", choices=("select", "compare"), default="compare")
    parser.add_argument("--correlation", type=float, default=.98)
    parser.add_argument("--correlation-rows", type=int, default=4096)
    parser.add_argument("--selection-tolerance", type=float, default=.002)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--exploratory-non-pit", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    config = BudgetConfig(budgets=tuple(args.budgets), correlation=args.correlation,
                          correlation_rows=args.correlation_rows, selection_tolerance=args.selection_tolerance,
                          threads=args.threads)
    result = compare_budgets(args.screening_dir, args.output_dir, config=config, stage=args.stage,
             resume=args.resume, allow_non_pit=args.exploratory_non_pit, dry_run=args.dry_run)
    summary = {k: v for k, v in result.items() if k in ("status", "budgets", "fits", "maximum_fits", "recommendations")}
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return result
