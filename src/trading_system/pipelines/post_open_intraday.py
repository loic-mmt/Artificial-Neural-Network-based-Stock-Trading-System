"""CLI orchestration only: matched daily/H1 post-open GRU, GCN and frozen fusion."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from trading_system.experiments.post_open_intraday.config import load_config,tasks
from trading_system.experiments.post_open_intraday.run import run


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/benchmark/us_post_open_intraday.json",type=Path)
    parser.add_argument("--output-dir",default="artifacts/comparisons/us-post-open-intraday",type=Path)
    parser.add_argument("--stage",choices=("audit","prepare","smoke","run","report"),default="run")
    parser.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--reuse-warmup-from",type=Path,
                        help="Import verified OHLCV warmup from another prepared/warmup folder; never adopts its selections or models")
    parser.add_argument("--exploratory-non-pit",action="store_true")
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--max-tasks",type=int,help="Stop after N newly completed tasks; not a reduced training budget")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    study,training = load_config(args.config)
    training = replace(training,device=args.device)
    if args.dry_run:
        result = {"status":"dry_run","configurations":len(tasks(study)),"branch_fits":len(tasks(study))*2//3,
                  "fusion_heads":len(tasks(study))//3,"features":study.features,"context_sessions":study.context_sessions,
                  "holdout_opened":False,"stage":args.stage}
    else:
        root = Path(__file__).resolve().parents[3]
        result = run(root,args.output_dir,study,training,resume=args.resume,stage=args.stage,
                     allow_non_pit=args.exploratory_non_pit,max_tasks=args.max_tasks,
                     reuse_warmup_from=args.reuse_warmup_from)
    print(json.dumps({k:v for k,v in result.items() if k!="outputs"},ensure_ascii=True,indent=2),flush=True)
    return result
