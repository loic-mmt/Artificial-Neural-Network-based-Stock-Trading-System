"""Finite, resumable counterparty pipeline; no training or implicit option downloads."""
from __future__ import annotations

# Layout v2: real implementations live in domain folders.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_REPO_ROOT = next(p for p in _LayoutPath(__file__).resolve().parents
                  if (p / "pyproject.toml").is_file())
for _layout_dir in (_REPO_ROOT, _REPO_ROOT / "src"):
    if str(_layout_dir) not in _layout_sys.path:
        _layout_sys.path.insert(0, str(_layout_dir))
from scripts.pfe._source_identity import sealed_sha256, sealed_code, script_path, sealed_inputs, logical_path
import argparse
from pathlib import Path
import subprocess
import sys

STAGES={
    'qualify':'qualify_us_counterparties.py',
    'inventory':'inventory_us_counterparties.py',
    'collect':'download_us_counterparty_ohlcv.py',
    'public-fallback':'complete_us_counterparty_prices.py',
    'features':'build_us_counterparty_features.py',
    'supplement':'build_us_counterparty_supplement.py',
    'graph':'build_us_counterparty_graph.py',
    'audit':'audit_us_counterparty_features.py',
}


def reuse_sealed(name):
    """A completed stage is immutable: not even a fresh quota/status request."""
    if name not in ('collect','public-fallback','features','graph'):return False
    from scripts.pfe.graph.us_counterparty_common import RAW,OUTPUT,read_json,sha256,verify_entry
    location={'collect':RAW/'hourly-v2','public-fallback':RAW/'public-hourly',
        'features':OUTPUT/'prices','graph':OUTPUT/'graph'}[name]
    if (location/'.writer.lock').exists():raise ValueError('Another writer owns '+str(location))
    if not (location/'report.json').exists():return False
    frozen=read_json(location/'recipe.json')
    for category in ('inputs','code'):
        for path,expected in frozen[category].items():
            if sealed_sha256(path)!=expected:raise ValueError('Changed sealed stage input/code: '+path)
    report=read_json(location/'report.json')
    if name in ('collect','public-fallback'):
        for item in report['records'].values():
            if item.get('path'):verify_entry(item.get('source_root',location),item)
        if name=='public-fallback' and read_json(OUTPUT/'price_sources.json')!=report:
            raise ValueError('Changed final price registry')
    elif name=='features':
        receipts=list((location/'ohlcv/receipts').glob('*.json'))
        if len(receipts)!=report['completed_tickers']:raise ValueError('Incomplete sealed features')
        for path in receipts:
            item=read_json(path)
            for field in ('features','profile'):verify_entry(location/'ohlcv',item[field])
    else:
        from trading_system.data import economic_gnn as eg
        for item in read_json(location/'manifest.json'):eg.registered_path(location,item['path'])
    print('Verified sealed stage reused:',name,flush=True)
    return True


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['all',*STAGES],default='all')
    parser.add_argument('--resume',action='store_true');args=parser.parse_args(argv)
    root=_REPO_ROOT
    for name in STAGES if args.stage=='all' else [args.stage]:
        if args.resume and reuse_sealed(name):continue
        command=[sys.executable,'-u',str(script_path(STAGES[name]))]
        if args.resume and name not in ('qualify','inventory','audit'):command.append('--resume')
        print('Counterparty stage:',name,flush=True)
        subprocess.run(command,cwd=root,check=True)


if __name__=='__main__':main()
