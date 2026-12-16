"""Bounded explicit primary-source corpus, independently versioned from FinBERT/FNSPID."""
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
import re
from urllib.parse import urlsplit
from scripts.pfe.us_pfe_completion_common import ROOT,ECONOMIC,initialize,now,locked,recipe,digest,sha256,atomic_json,atomic_parquet
from scripts.pfe.download_us_pfe_completion import atomic_bytes
from trading_system.data import economic_gnn as eg
from trading_system.data.pfe_news import canonical_url,extract_publication,validate_news_rows

CONFIG=ROOT/'configs/data/archive/us_pfe_news_sources_v1.json'
RAW=ROOT/'data/external/pfe-news/20251014-20261014-curated-v1'
OUTPUT=ROOT/'data/derived/pfe-news/20251014-20261014-curated-v1'


def inventory(config):
    import pandas as pd
    sources=pd.read_parquet(eg.registered_path(ECONOMIC,'sources.parquet'))
    facts=pd.read_parquet(eg.registered_path(ECONOMIC,'facts.parquet'))
    rows=[];excluded=[]
    for row in sources.to_dict('records'):
        date=row['published_date'];url=row['url'];path=urlsplit(url).path.lower()
        if not date or not config['start']<=date<config['end_exclusive']:continue
        if '.pdf' in path or not re.search(r'news|press|announcement|release|story|stories|notices|blogs|learn-grow|signals',path):
            excluded.append(dict(source_id=row['source_id'],url=url,reason='Not a qualified HTML news article; no annual filing/PDF relabelled as news'));continue
        subset=facts.loc[facts.source_id.eq(row['source_id'])]
        entities=sorted({v for v in set(subset.subject)|set(subset.object) if v.startswith(('issuer:','external:'))})
        rows.append(dict(source_id=row['source_id'],url=url,published_date=date,entities=entities,
            association_basis='Reviewed named endpoints in frozen economic source, not exhaustive article entity recognition'))
    rows.extend(dict(r,association_basis='Explicit assistant primary-source review') for r in config['additions'])
    merged={}
    for row in rows:
        row=dict(row,url=canonical_url(row['url']))
        if row['url'] in merged:
            prior=merged[row['url']]
            if prior['published_date'] and row['published_date'] and prior['published_date']!=row['published_date']:
                raise ValueError('Conflicting reviewed date for duplicate URL')
            prior['entities']=sorted(set(prior['entities'])|set(row['entities']));continue
        merged[row['url']]=row
    if len(merged)>config['limits']['max_sources']:raise ValueError('Explicit source cap exceeded')
    return list(merged.values()),excluded


def verify_capture(row):
    path=(RAW/row['path']).resolve()
    if RAW.resolve() not in path.parents or sha256(path)!=row['sha256']:raise ValueError('Changed news raw capture')
    return path


def collect(args):
    from dotenv import dotenv_values
    from pfe.data.http import BoundedHTTPTransport
    config=json.loads(CONFIG.read_bytes())
    with locked(RAW):
        rec=recipe(RAW,[CONFIG,ECONOMIC/'manifest.json'],resume=args.resume,
            code_paths=[__file__,ROOT/'src/trading_system/data/pfe_news.py'])
        if (RAW/'report.json').exists():
            result=json.loads((RAW/'report.json').read_bytes())
            for row in result['records']:
                if row.get('path'):verify_capture(row)
            return result
        entries,excluded=inventory(config)
        atomic_json(RAW/'inventory.json',dict(sources=entries,excluded=excluded,selection=config['selection']))
        ledger=RAW/'budget.json'
        budget=json.loads(ledger.read_bytes()) if ledger.exists() else dict(requests=0,response_bytes=0)
        hosts=sorted({urlsplit(r['url']).hostname for r in entries})
        transport=BoundedHTTPTransport(allowed_hosts=hosts,headers={'User-Agent':'pfe-primary-news-research/1'},
            timeout=config['limits']['timeout_seconds'],min_interval=config['limits']['min_interval_seconds'])
        contact=os.environ.get('SEC_USER_AGENT') or dotenv_values(ROOT/'.env').get('SEC_USER_AGENT')
        records=[]
        for item in entries:
            identity=digest(item['url']);receipt=RAW/'receipts'/(identity+'.json')
            if receipt.exists():
                saved=json.loads(receipt.read_bytes())
                if saved.get('path'):verify_capture(saved)
                records.append(saved);continue
            maximum=config['limits']['max_response_bytes']
            if budget['requests']>=config['limits']['max_sources'] or budget['response_bytes']+maximum>config['limits']['max_total_response_bytes']:
                raise ValueError('Durable news request/byte cap reached; no request issued')
            budget['requests']+=1;budget['response_bytes']+=maximum;atomic_json(ledger,budget)
            try:
                headers={'User-Agent':contact} if urlsplit(item['url']).hostname=='www.sec.gov' and contact else None
                response=transport.get(item['url'],max_bytes=maximum,headers=headers)
                if contact and contact.encode() in response.body:raise ValueError('Contact echoed by source')
                if response.body.startswith(b'%PDF'):raise ValueError('PDF is not the requested news HTML')
                budget['response_bytes']+=len(response.body)-maximum;atomic_json(ledger,budget)
                path=RAW/'pages'/(identity+'.html');atomic_bytes(path,response.body)
                saved=dict(item,status='captured',path=path.relative_to(RAW).as_posix(),sha256=sha256(path),
                    bytes=len(response.body),received_at=response.received_at,content_type=response.content_type)
            except Exception as error:
                saved=dict(item,status='unavailable',error_type=type(error).__name__,
                    reason='Bounded primary request refused/failed; no retry, proxy, subscription or alternate host')
            atomic_json(receipt,saved);records.append(saved)
            print(f'News capture {len(records)}/{len(entries)} {item["source_id"]}: {saved["status"]}',flush=True)
            atomic_json(RAW/'progress.json',dict(completed=len(records),expected=len(entries),requests=budget['requests']))
        result=dict(records=records,captured=sum(r['status']=='captured' for r in records),requested=len(entries),
            excluded=len(excluded),budget=budget,recipe_sha256=digest(rec),coverage_status='unknown')
        atomic_json(RAW/'report.json',result);return result


def build(args):
    import pandas as pd
    from pfe import DocumentStore,DocumentLimits,documents_frame
    config=json.loads(CONFIG.read_bytes());capture=json.loads((RAW/'report.json').read_bytes())
    with locked(OUTPUT):
        rec=recipe(OUTPUT,[CONFIG,RAW/'report.json',ECONOMIC/'instruments.parquet'],resume=args.resume,
            code_paths=[__file__,ROOT/'src/trading_system/data/pfe_news.py'])
        if (OUTPUT/'manifest.json').exists():
            for record in json.loads((OUTPUT/'manifest.json').read_bytes()):eg.registered_path(OUTPUT,record['path'])
            return json.loads((OUTPUT/'report.json').read_bytes())
        store=DocumentStore(RAW/'documents',limits=DocumentLimits(max_document_bytes=2097152,max_text_bytes=524288,
            max_total_bytes=268435456,max_documents=config['limits']['max_sources']))
        documents=[];articles=[];routes=[];rejected=[]
        for item in capture['records']:
            if item['status']!='captured':continue
            try:
                body=verify_capture(item).read_bytes()
                # First parse only; passing final publication metadata to import
                # creates one immutable document identity, not two versions.
                from pfe.data.documents import parse_document
                text,_=parse_document(body,'text/html',limits=store.limits)
                meta=extract_publication(body,text,reviewed_date=item['published_date'],source_url=item['url'])
                if meta['publication_issues'] or not meta['published_date']:
                    raise ValueError('; '.join(meta['publication_issues']) or 'Unknown publication day')
                if not config['start']<=meta['published_date']<config['end_exclusive']:
                    raise ValueError('Publication outside frozen pilot')
                if not meta['title']:raise ValueError('No original article title')
                document=store.import_bytes(body,logical_id=item['url'],source_id=item['source_id'],media_type='text/html',
                    received_at=item['received_at'],published_at=meta['published_at'],url=item['url'],
                    rights='Public primary source; local research capture; redistribution rights NOT qualified')
                documents.append(document)
                article_id='article:'+digest(item['url'])
                articles.append(dict(article_id=article_id,url=item['url'],source_id=item['source_id'],
                    source_document_id=document.source_document_id,collection_id=document.collection_id,
                    title=meta['title'],text=text,finbert_text=meta['title'],finbert_text_kind='original_headline_only',
                    text_sha256=document.text_sha256,raw_sha256=document.raw_sha256,
                    published_at=meta['published_at'],published_date=meta['published_date'],
                    publication_precision=meta['publication_precision'],publication_basis=meta['publication_basis'],
                    publication_evidence_json=json.dumps(meta['publication_evidence']),
                    modified_values_json=json.dumps(meta['modified_values']),received_at=document.received_at,
                    available_at=document.available_at,historical_pit_certified=False,coverage_status='unknown',
                    selection_kind='curated_primary_sources_not_all_news',rights=document.rights))
                for entity in item['entities']:
                    routes.append(dict(article_id=article_id,entity_id=entity,available_at=document.available_at,
                        association_basis=item['association_basis'],source_document_id=document.source_document_id))
            except Exception as error:
                rejected.append(dict(source_id=item['source_id'],url=item['url'],error_type=type(error).__name__,reason=str(error)[:220]))
        if not articles:raise ValueError('No admissible news article; no empty successful corpus')
        frame=pd.DataFrame(articles);links=pd.DataFrame(routes)
        validate_news_rows(frame,links)
        instruments=pd.read_parquet(ECONOMIC/'instruments.parquet')
        traded=instruments.loc[instruments.hourly_available,['ticker','issuer_id']]
        company=links.merge(traded,left_on='entity_id',right_on='issuer_id',how='inner')
        per=frame[['article_id','published_date']].merge(company,on='article_id')
        coverage=traded.rename(columns={'issuer_id':'entity_id'}).copy()
        counts=per.groupby('ticker').article_id.nunique()
        coverage['observed_articles']=coverage.ticker.map(counts).fillna(0).astype(int)
        coverage['coverage_status']='unknown';coverage['full_year_news_coverage']=False
        files=[]
        def save(table,name):
            path=OUTPUT/name;atomic_parquet(table,path);files.append(dict(path=name,sha256=sha256(path),bytes=path.stat().st_size))
        save(frame,'articles.parquet');save(links,'article_entity_links.parquet');save(company,'article_ticker_links.parquet')
        save(documents_frame(documents),'source_documents.parquet');save(coverage,'ticker_coverage.parquet')
        atomic_json(OUTPUT/'rejected.json',rejected);files.append(dict(path='rejected.json',sha256=sha256(OUTPUT/'rejected.json')))
        report=dict(status='curated_partial',articles=len(frame),article_entity_links=len(links),
            traded_tickers_with_articles=int(coverage.observed_articles.gt(0).sum()),traded_tickers=len(coverage),
            exact_reported_timestamps=int(frame.published_at.notna().sum()),day_precision_only=int(frame.published_at.isna().sum()),
            rejected=len(rejected),first_publication_day=frame.published_date.min(),last_publication_day=frame.published_date.max(),
            full_year_news_coverage=False,historical_pit_certified=False,finbert_scores_created=False,
            original_text_not_assistant_summary=True,macro_not_replicated_to_tickers=True,recipe_sha256=digest(rec))
        atomic_json(OUTPUT/'report.json',report);files.append(dict(path='report.json',sha256=sha256(OUTPUT/'report.json')))
        atomic_json(OUTPUT/'manifest.json',files);return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',choices=('all','collect','build'),default='all')
    parser.add_argument('--resume',action='store_true');args=parser.parse_args(argv);initialize(ROOT/'.cache/PFE')
    if args.stage in ('all','collect'):result=collect(args)
    if args.stage in ('all','build'):result=build(args)
    print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2))


if __name__=='__main__':main()
