"""Inventory every named external company before downloading price/features."""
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
import json
from scripts.pfe.graph.us_counterparty_common import *


def compile_inventory(entities,facts,config,catalogue,profiles,sec):
    import pandas as pd
    rows=[]
    listed={r[0]:dict(zip(config['listing_fields'],r)) for r in config['listed']}
    if len(listed)!=len(config['listed']):raise ValueError('Duplicate curated entity')
    if len({r['provider_symbol'] for r in listed.values()})!=len(listed):raise ValueError('Duplicate security; approve aliases explicitly')
    stocks={r['symbol']:r for r in catalogue if r.get('dataset')=='stocks'}
    profile={r['symbol']:r for r in profiles}
    seccodes={r['ticker']:r for r in sec}
    company=entities.loc[entities.node_type.eq('company') & entities.entity_id.str.startswith('external:')]
    universe=company[['entity_id','label']].to_dict('records')
    for name in listed:
        if 'external:'+name not in set(company.entity_id):
            if name!='seven_i_holdings':raise ValueError('Undeclared external expansion: '+name)
            universe.append(dict(entity_id='external:'+name,label='Seven & i Holdings (parent, not 7-Eleven price proxy)'))
    for item in universe:
        identity=item['entity_id'];name=identity.split(':',1)[1]
        evidence=facts.loc[facts.subject.eq(identity)|facts.object.eq(identity)]
        row=dict(item,listing_status='unresolved_no_security_invented',provider_symbol=None,
            currency=None,calendar=None,timezone=None,representation=None,cik=None,
            verified_at=now(),historical_identity_certified=False,
            supporting_fact_count=len(evidence),source_ids=json.dumps(sorted(set(evidence.source_id))),
            trading_counterparties=json.dumps(sorted((set(evidence.subject)|set(evidence.object))-{identity})))
        if name in config.get('not_independently_priced',{}):
            blocked=config['not_independently_priced'][name]
            row.update(listing_status=blocked['status'],reason=blocked.get('note'),
                parent_entity=blocked.get('parent'),proof_url=blocked.get('proof_url') or config['sources'][blocked['proof']])
        if name in listed:
            security=listed[name];symbol=security['provider_symbol'];market=config['markets'][security['market']]
            lookup={'AZN.L':'AZN','MOG.A':'MOG-A'}.get(symbol,symbol)
            regulatory=seccodes.get(lookup)
            if security['proof']=='sec' and not regulatory:
                row.update(listing_status='blocked_sec_identity_not_found',provider_symbol=symbol)
            else:
                p=profile.get(symbol,{})
                currency=market['currency']
                if p.get('currency') and currency_code(p['currency'])!=currency_code(currency):
                    raise ValueError('Currency conflicts with curated venue: '+symbol)
                row.update(provider_symbol=symbol,market=security['market'],currency=currency,
                    calendar=market['calendar'],timezone=market['timezone'],representation=security['representation'],
                    listing_status='listed_verified',proof_url=config['sources'][security['proof']],
                    catalogue_present=symbol in stocks,provider_name=stocks.get(symbol,{}).get('name'),
                    profile_name=p.get('company_name'),profile_exchange=p.get('exchange'),profile_currency=p.get('currency'),
                    profile_is_adr=p.get('is_adr'),provider_ipo_date_unqualified=p.get('ipo_date'),
                    sec_name=regulatory.get('name') if regulatory else None,
                    sec_exchange=regulatory.get('exchange') if regulatory else None,
                    cik=str(regulatory['cik']).zfill(10) if regulatory else config.get('listing_windows',{}).get(name,{}).get('cik'))
                window=config.get('listing_windows',{}).get(name,{})
                row['listing_from']=window.get('from');row['listing_until']=window.get('until')
                ratio=config.get('depositary_ratios',{}).get(name,{})
                row['ordinary_per_receipt']=ratio.get('ordinary_per_receipt');row['ratio_proof_url']=ratio.get('url')
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    import pandas as pd
    initialize(ROOT/'.cache/PFE')
    sealed=OUTPUT/'inventory/report.json'
    if sealed.exists():
        saved=read_json(sealed);path=OUTPUT/'inventory/entities.parquet'
        if saved['config_sha256']!=sha256(CONFIG):raise ValueError('Inventory sealed for another curation; use a new version')
        if saved.get('entities_sha256') and saved['entities_sha256']!=sha256(path):raise ValueError('Changed sealed inventory')
        if not saved.get('entities_sha256'):
            saved['entities_sha256']=sha256(path);atomic_json(sealed,saved)
        print('Existing immutable counterparty inventory reused');print(json.dumps(saved,indent=2));return
    discovery=RAW/'discovery';report=read_json(discovery/'report.json')
    for name,row in report.items():
        if row.get('receipt'):verify_entry(discovery,row['receipt'])
    catalogue=read_json(discovery/'pages/lse_catalog.json')
    profiles=read_json(discovery/'pages/lse_profiles.json')
    rawsec=read_json(discovery/'pages/sec_exchange.json')
    sec=[dict(zip(rawsec['fields'],r)) for r in rawsec['data']]
    entities=pd.read_parquet(ECONOMIC/'entities.parquet');facts=pd.read_parquet(ECONOMIC/'facts.parquet')
    frame=compile_inventory(entities,facts,settings(),catalogue,profiles,sec)
    root=OUTPUT/'inventory';root.mkdir(parents=True,exist_ok=True)
    atomic_parquet(frame,root/'entities.parquet')
    atomic_json(root/'entities.json',json.loads(frame.to_json(orient='records')))
    stats=dict(observed_at=now(),external_company_count=int(entities.node_type.eq('company').sum()),
        inventoried=len(frame),listed_verified=int(frame.listing_status.eq('listed_verified').sum()),
        provider_catalogue_matches=int(frame.catalogue_present.eq(True).sum()),
        statuses=frame.listing_status.value_counts().to_dict(),profiles_hit_5000_cap=len(profiles)>=5000,
        config_sha256=sha256(CONFIG),entities_sha256=sha256(root/'entities.parquet'),point_in_time=False,
        scope='Frozen external company corpus plus one explicit parent; no recursive screening or performance selection')
    atomic_json(root/'report.json',stats)
    print(json.dumps(stats,indent=2))
    print(frame.loc[frame.listing_status.str.startswith('blocked'),['entity_id','provider_symbol','listing_status']].to_string(index=False))


if __name__=='__main__':main()
