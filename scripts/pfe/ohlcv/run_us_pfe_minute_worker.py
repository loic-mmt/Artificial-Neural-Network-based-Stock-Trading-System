"""Finite supervisor for transient Windows/OneDrive file locks; persistent API budget remains unchanged."""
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
import json
import subprocess
import sys
import time
from pathlib import Path
from scripts.pfe.us_pfe_completion_common import ROOT,OUTPUT,now,atomic_json

RAW=ROOT/'data/external/lse/us-minute-20251014-20261014-v1'


def retryable(text):
    return 'PermissionError: [WinError 5]' in text or 'PermissionError: [WinError 32]' in text


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempts',type=int,default=5)
    args=parser.parse_args(argv)
    if not 1<=args.attempts<=5:raise ValueError('1..5 attempts only')
    if (RAW/'.writer.lock').exists():raise ValueError('Minute writer active/stale; inspect its PID')
    source_report=RAW/'report.json';stage='all'
    if source_report.exists() and json.loads(source_report.read_text())['status']=='complete':
        stage='features'
        derived_report=OUTPUT/'intrabar/publication_proxy/report.json'
        if derived_report.exists() and json.loads(derived_report.read_text())['status']=='complete':
            from scripts.pfe.validate_us_pfe_completion import validate_recipes,validate_blocks
            validate_recipes(RAW);validate_recipes(OUTPUT/'intrabar')
            validate_blocks(OUTPUT,selected=('intrabar/publication_proxy',))
            print('Minute source and features complete and verified; no API call or recomputation')
            return
    run=RAW/'workers'/now().replace(':','-');run.mkdir(parents=True,exist_ok=False)
    state=dict(status='running',started_at=now(),attempt=0,run=run.relative_to(ROOT).as_posix())
    for attempt in range(1,args.attempts+1):
        state['attempt']=attempt;atomic_json(RAW/'worker_status.json',state)
        with (run/f'{attempt}.stdout.log').open('w',encoding='utf-8') as out,(run/f'{attempt}.stderr.log').open('w',encoding='utf-8') as err:
            result=subprocess.run([sys.executable,'-u',str(ROOT/'scripts/pfe/ohlcv/run_us_minute_pfe.py'),'--stage',stage,'--resume'],
                cwd=ROOT,stdout=out,stderr=err)
        if result.returncode==0:
            progress=json.loads((RAW/'report.json').read_text())
            state.update(status=progress['status'],updated_at=now(),exit_code=0)
            atomic_json(RAW/'worker_status.json',state);return
        message=(run/f'{attempt}.stderr.log').read_text(encoding='utf-8')
        if (RAW/'STOP').exists() or not retryable(message) or attempt==args.attempts:
            state.update(status='stopped' if (RAW/'STOP').exists() else 'failed',updated_at=now(),exit_code=result.returncode)
            atomic_json(RAW/'worker_status.json',state);raise SystemExit(result.returncode)
        time.sleep(10*attempt)


if __name__=='__main__':main()
