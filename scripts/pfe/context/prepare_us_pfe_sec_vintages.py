"""Offline SEC vintage preparation; immutable raw captures, no network or guessed tie-break."""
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
from pathlib import Path

from scripts.pfe.us_pfe_completion_common import (
    ROOT, RAW, initialize, locked, recipe, sha256, digest, atomic_json, atomic_parquet,
)


def prepare_payload(payload, filings, received_at):
    """Filter requested filings BEFORE normalization and retain accepted vintages.

    Native receipt-mode intentionally collapses older declarations learned in one
    batch. This separate exploratory view needs accepted-time vintages instead;
    actual receipt stays in ingested_at/receipt_available_at, never backdated.
    A rejected concept is quarantined as a whole, not resolved by picking a value.
    """
    import pandas as pd
    from pfe.data.sec import normalize_company_facts
    selected=set(filings.accession)
    pieces=[]; quarantined=[]
    for taxonomy, concepts in payload['facts'].items():
        for concept, metadata in concepts.items():
            units={unit:[row for row in rows if row.get('accn') in selected]
                   for unit,rows in metadata['units'].items()}
            units={unit:rows for unit,rows in units.items() if rows}
            if not units: continue
            subset=dict(payload,facts={taxonomy:{concept:dict(metadata,units=units)}})
            try:
                result=normalize_company_facts(subset,filings=filings,received_at=received_at,
                    availability='publication')
                result['receipt_available_at']=pd.Timestamp(received_at)
                result['timing_policy']='native acceptance reconstruction; publication NOT verified'
                pieces.append(result)
            except (ValueError,TypeError,OverflowError) as error:
                quarantined.append(dict(taxonomy=taxonomy,concept=concept,
                    rows=sum(map(len,units.values())),error_type=type(error).__name__,
                    reason=str(error)[:180],selected_raw_facts=subset['facts']))
    if not pieces: raise ValueError('No unambiguous selected SEC facts')
    return pd.concat(pieces,ignore_index=True),quarantined


def execute(args):
    import pandas as pd
    from pfe.data.sec import normalize_sec_filings
    from pfe.data.storage import RawStore
    source=Path(args.raw_dir)/'sec'; output=Path(args.raw_dir)/'sec_vintages'
    if (source/'.writer.lock').exists(): raise ValueError('SEC source collector still active')
    manifests=sorted((source/'raw').glob('*/manifest.json'))
    with locked(output):
        rec=recipe(output,[source/'report.json',source/'bindings.parquet',*manifests],
            resume=args.resume,code_paths=[__file__,ROOT/'scripts/pfe/us_pfe_completion_common.py'])
        if (output/'report.json').exists():
            report=json.loads((output/'report.json').read_text())
            for saved in report['records'].values():
                for field in ('facts','filings'):
                    if sha256(output/saved[field]['path'])!=saved[field]['sha256']:
                        raise ValueError('Changed prepared SEC vintage')
            return report
        store=RawStore(source/'raw',max_page_bytes=33554432)
        records={}
        for manifest_path in manifests:
            manifest=store.manifest(manifest_path.parent.name)
            cik=manifest['request']['cik']
            pages={p['page_id']:p for p in manifest['pages']}
            if not {'submissions','companyfacts'}<=pages.keys(): continue
            meta=json.loads(store.read_page(manifest_path.parent.name,'submissions'))
            filings=normalize_sec_filings(meta,cik=cik,
                received_at=pages['submissions']['metadata']['received_at'],availability='receipt')
            filings=filings.loc[filings.form.isin(('10-K','10-Q','10-K/A','10-Q/A'))
                &filings.filingDate.ge('2023-01-01')&filings.filingDate.lt('2026-10-14')].reset_index(drop=True)
            payload=json.loads(store.read_page(manifest_path.parent.name,'companyfacts'))
            if str(int(payload['cik'])).zfill(10)!=cik: raise ValueError('SEC raw CIK mismatch')
            facts,quarantined=prepare_payload(payload,filings,pages['companyfacts']['metadata']['received_at'])
            saved=dict(status='partial' if quarantined else 'ready',rows=len(facts),
                filing_count=len(filings),quarantined_concepts=len(quarantined),
                point_in_time=False,raw_collection_id=manifest_path.parent.name)
            for name,frame in (('facts',facts),('filings',filings)):
                target=output/name/(cik+'.parquet'); atomic_parquet(frame,target)
                saved[name]=dict(path=target.relative_to(output).as_posix(),sha256=sha256(target),bytes=target.stat().st_size)
            atomic_json(output/'quarantine'/(cik+'.json'),quarantined)
            atomic_json(output/'receipts'/(cik+'.json'),saved)
            records[cik]=saved
            print(f'SEC vintage {len(records)}/141 {cik}; quarantine={len(quarantined)}',flush=True)
        atomic_parquet(pd.read_parquet(source/'bindings.parquet'),output/'bindings.parquet')
        report=dict(status='complete_with_quarantine' if len(records)==141 else 'partial',
            recipe_sha256=digest(rec),records=records,issuers=len(records),bindings=142,
            quarantine_concepts=sum(s['quarantined_concepts'] for s in records.values()),
            point_in_time=False,receipt_time_preserved=True,network_requests=0,
            timing='accepted reconstruction only; real receipt retained separately')
        atomic_json(output/'report.json',report)
        return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir',type=Path,default=RAW)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args(argv); initialize(ROOT/'.cache/PFE')
    result=execute(args)
    print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2))


if __name__=='__main__': main()
