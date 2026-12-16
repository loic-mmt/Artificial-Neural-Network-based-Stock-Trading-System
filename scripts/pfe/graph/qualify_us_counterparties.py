"""Small immutable official/security-master captures for the counterparty extension."""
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
import os
from pathlib import Path
from urllib.parse import urlparse
from scripts.pfe.ohlcv.download_us_hourly_pfe import ROOT,initialize,atomic_json
from scripts.pfe.ohlcv.build_us_hourly_pfe_features import sha256
from scripts.pfe.download_us_pfe_completion import atomic_bytes

RAW=ROOT/'data/external/pfe-counterparties/20251014-20261014-v1'


def capture(directory,name,url,transport,maximum,*,secret=None):
    meta=directory/'receipts'/(name+'.json')
    if meta.exists():
        row=json.loads(meta.read_text(encoding='utf-8'))
        path=directory/row['path']
        if row['url']!=url or sha256(path)!=row['sha256']:raise ValueError('Changed security-master capture')
        return json.loads(path.read_bytes()),row
    response=transport.get(url,max_bytes=maximum)
    if secret and secret.encode() in response.body:raise ValueError('Credential echoed by source; capture refused')
    payload=json.loads(response.body)
    path=directory/'pages'/(name+'.json');atomic_bytes(path,response.body)
    row=dict(url=url,path=path.relative_to(directory).as_posix(),sha256=sha256(path),
        bytes=len(response.body),received_at=response.received_at)
    atomic_json(meta,row);return payload,row


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir',type=Path,default=RAW)
    args=parser.parse_args(argv);initialize(ROOT/'.cache/PFE')
    from dotenv import dotenv_values
    from pfe.data.http import BoundedHTTPTransport
    from pfe.data.qualification import VAULT_URL
    from pfe.data.storage import RawStore
    values=dotenv_values(ROOT/'.env');directory=args.raw_dir/'discovery'
    sec=values.get('SEC_USER_AGENT');key=values.get('LSE_API_KEY')
    results={}
    for name,url,headers,maximum,secret in (
        ('sec_exchange','https://www.sec.gov/files/company_tickers_exchange.json',{'User-Agent':sec},4194304,sec),
        ('lse_profiles',VAULT_URL+'/ref/company_profiles?order=asc&limit=5000',{'x-api-key':key,'User-Agent':'pfe-counterparty/1'},16777216,key),
        ('lse_usage',VAULT_URL+'/usage',{'x-api-key':key,'User-Agent':'pfe-counterparty/1'},1048576,key)):
        if not secret:results[name]=dict(status='blocked',reason='Required local credential/contact absent');continue
        try:
            transport=BoundedHTTPTransport(allowed_hosts=(urlparse(url).hostname,),headers=headers,min_interval=1,timeout=45)
            payload,receipt=capture(directory,name,url,transport,maximum,secret=secret)
            results[name]=dict(status='ready',receipt=receipt,rows=len(payload) if isinstance(payload,list) else None)
        except Exception as error:results[name]=dict(status='failed',error_type=type(error).__name__)
        print(name,results[name]['status'],flush=True)
    store=RawStore(ROOT/'data/external/lse/us-hourly-20261014/raw',max_page_bytes=33554432)
    collection='19550956523af1939b5b24ade017e878bf6a87f63439a1b80c9f155632a8eb3c'
    body=store.read_page(collection,'catalog')
    path=directory/'pages/lse_catalog.json'
    if not path.exists():atomic_bytes(path,body)
    elif path.read_bytes()!=body:raise ValueError('Cached provider catalogue changed')
    results['lse_catalog']=dict(status='ready',path=path.relative_to(directory).as_posix(),sha256=sha256(path),
        origin='Existing immutable hourly discovery '+collection,not_a_fresh_snapshot=True)
    atomic_json(directory/'report.json',results)
    print(json.dumps({k:{f:v for f,v in r.items() if f in ('status','rows','error_type')} for k,r in results.items()},indent=2))


if __name__=='__main__':main()
