"""Add verified parent/JV evidence and register prices on distinct company nodes."""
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
from scripts.pfe.graph.us_counterparty_common import *
from scripts.pfe.graph.build_us_economic_gnn import extend_bundle
from trading_system.data import economic_gnn as eg

CURATION=ROOT/'configs/data/active/us_counterparty_relations_v1.json'
SUPPLEMENT=ROOT/'configs/data/active/us_counterparty_supplement_v1.json'


def company_inventory(original,curation,facts,sources):
    """Owned/venture evidence is not proof that shares never traded independently."""
    import pandas as pd
    table=original.copy().set_index('entity_id')
    # Correct an operating-company/holding ambiguity without altering old inputs.
    for child,parent in curation['price_entity_overrides'].items():
        holding=table.loc[child].copy();holding['label']='ASE Technology Holding (separate listed parent)'
        holding['representation']='ordinary_holding_not_child_proxy'
        table.loc[parent]=holding
        table.loc[child,'listing_status']='subsidiary_not_parent_security'
        table.loc[child,['provider_symbol','currency','market','calendar','timezone','cik']]=None
        table.loc[child,'parent_entity']=parent
    for identity,changes in curation['representation_updates'].items():
        for key,value in changes.items():
            table.loc[identity,key if key!='url' else 'representation_proof_url']=value
    ownership=facts.loc[facts.predicate.isin(['owns','joint_venture','acquisition']) & facts.topology_eligible]
    parent_map={}
    for identity in table.index:
        candidates=ownership.loc[ownership.object.eq(identity) & ownership.subject.ne(identity)]
        parent_map[identity]=json.dumps(sorted(set(candidates.subject)))
        if table.loc[identity,'listing_status']=='unresolved_no_security_invented' and len(candidates):
            table.loc[identity,'listing_status']='owned_or_venture_no_verified_security'
    table['documented_owners_or_venture_partners']=pd.Series(parent_map)
    for identity,review in curation.get('nonquoted_reviews',{}).items():
        if identity not in table.index:raise ValueError('Unknown nonquoted review entity')
        table.loc[identity,'listing_status']=review['status']
        table.loc[identity,'proof_url']=review['url']
        table.loc[identity,'reason']=review['note']
    table['historical_identity_certified']=False
    for item in read_json(SUPPLEMENT)['listings']:
        for key,value in item.items():
            if key=='entity_id':continue
            table.loc[item['entity_id'],key]=value
    return table.reset_index()


def execute(args):
    import pandas as pd
    root=OUTPUT/'graph';curation=read_json(CURATION)
    with locked(root):
        rec=recipe(root,[CURATION,CONFIG,ECONOMIC/'manifest.json',OUTPUT/'inventory_final/entities.parquet',
            OUTPUT/'price_sources.json',OUTPUT/'prices/report.json',SUPPLEMENT,OUTPUT/'supplement/report.json'],resume=args.resume,
            code_paths=[__file__,ROOT/'scripts/pfe/graph/us_counterparty_common.py',ROOT/'scripts/pfe/graph/build_us_economic_gnn.py',
                ROOT/'src/trading_system/data/counterparty_graph.py',ROOT/'src/trading_system/data/economic_gnn.py'])
        if (root/'manifest.json').exists():
            for record in read_json(root/'manifest.json'):eg.registered_path(root,record['path'])
            return read_json(root/'report.json')
        facts,measures,entities,sources,instruments=extend_bundle(ECONOMIC,curation,rec['captured_at'])
        inventory=company_inventory(pd.read_parquet(OUTPUT/'inventory_final/entities.parquet'),curation,facts,sources)
        selected=dict(read_json(OUTPUT/'price_sources.json')['records'])
        selected.update(read_json(OUTPUT/'supplement/report.json')['records']);registry={};securities=[]
        # Duplicate traded classes are represented once at the economic issuer.
        for issuer,classes in instruments.loc[instruments.hourly_available].groupby('issuer_id'):
            ticker=sorted(classes.ticker)[0];path=BASE/'receipts'/(ticker+'.json');receipt=read_json(path)
            verify_entry(BASE,receipt['features'])
            registry[issuer]=dict(root=str(BASE),**receipt['features'],rows=receipt['rows'],instrument=ticker,source='frozen_traded_universe')
            securities.append(dict(entity_id=issuer,provider_symbol=ticker,currency='USD',timezone='America/New_York',
                market='US',representation='frozen_original_instrument',listing_from=None,listing_until=None))
        for identifier,item in selected.items():
            if item['status']!='ready':continue
            identity=curation['price_entity_overrides'].get(item['entity_id'],item['entity_id'])
            feature_root=Path(item.get('feature_root',OUTPUT/'prices/ohlcv'))
            receipt=read_json(feature_root/'receipts'/(identifier+'.json'))
            verify_entry(feature_root,receipt['features'])
            if identity in registry:raise ValueError('Duplicate priced company; no ADR/parent alias permitted')
            registry[identity]=dict(root=str(feature_root),**receipt['features'],rows=receipt['rows'],
                instrument=item['symbol'],source=item['source'])
            security=inventory.loc[inventory.entity_id.eq(identity)].iloc[0].to_dict()
            securities.append(security)
        entities['hourly_available']=entities.entity_id.isin(registry)
        files=[]
        def save(table,name):
            path=root/name;atomic_parquet(table,path)
            files.append(dict(path=name,sha256=sha256(path),bytes=path.stat().st_size))
        for table,name in ((facts,'facts'),(measures,'measurements'),(entities,'entities'),(sources,'sources'),
                           (instruments,'instruments'),(inventory,'counterparties'),(pd.DataFrame(securities),'securities')):
            save(table,name+'.parquet')
        atomic_json(root/'node_features.json',registry)
        files.append(dict(path='node_features.json',sha256=sha256(root/'node_features.json')))
        report=dict(status='complete',facts=len(facts),entities=len(entities),new_facts=len(curation['claims']),
            new_sources=len(curation['sources']),inventoried_companies=len(inventory),
            traded_issuers=int(instruments.loc[instruments.hourly_available].issuer_id.nunique()),
            counterparties_with_prices=len(registry)-int(instruments.loc[instruments.hourly_available].issuer_id.nunique()),
            listing_statuses=inventory.listing_status.value_counts().to_dict(),point_in_time=False,
            price_clock='last source bar close <= decision; bounded 96h carry; listing interval respected',
            parent_security_substitution=False,recursive_universe_expansion=False,
            no_training=True,recipe_sha256=digest(rec))
        atomic_json(root/'report.json',report)
        files.append(dict(path='report.json',sha256=sha256(root/'report.json')))
        atomic_json(root/'manifest.json',files)
        return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args(argv);initialize(ROOT/'.cache/PFE')
    print(json.dumps(execute(args),indent=2))


if __name__=='__main__':main()
