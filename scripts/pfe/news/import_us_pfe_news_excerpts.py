"""Import explicitly labelled web-inspected excerpts; never manufacture full articles."""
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
from scripts.pfe.us_pfe_completion_common import ROOT,initialize,now,locked,recipe,digest,sha256,atomic_json,atomic_parquet
from trading_system.data import economic_gnn as eg

CONFIG=ROOT/'configs/data/archive/us_pfe_news_web_excerpts_v1.json'
RAW=ROOT/'data/external/pfe-news/web-excerpts-v1'
OUTPUT=ROOT/'data/derived/pfe-news/20251014-20261014-web-excerpts-v1'


def execute(args):
    import pandas as pd
    from pfe import DocumentStore,DocumentLimits,documents_frame
    with locked(OUTPUT):
        rec=recipe(OUTPUT,[CONFIG],resume=args.resume,code_paths=[__file__])
        if (OUTPUT/'manifest.json').exists():
            for item in json.loads((OUTPUT/'manifest.json').read_bytes()):eg.registered_path(OUTPUT,item['path'])
            return json.loads((OUTPUT/'report.json').read_bytes())
        config=json.loads(CONFIG.read_bytes());articles=[];links=[];documents=[]
        store=DocumentStore(RAW/'documents',limits=DocumentLimits(max_documents=10))
        for row in config['articles']:
            text=row['title']
            if len(text.split())>25:raise ValueError('Excerpt word cap exceeded')
            document=store.import_bytes(text.encode(),logical_id=row['url'],source_id=row['source_id'],
                media_type='text/plain',received_at=rec['captured_at'],published_at=None,url=row['url'],
                rights='Short primary-source headline excerpt, inspected with web tool; NOT original full HTML or an assistant-generated summary')
            documents.append(document);article_id='article:'+digest(row['url'])
            articles.append(dict(article_id=article_id,url=row['url'],source_id=row['source_id'],
                source_document_id=document.source_document_id,collection_id=document.collection_id,title=text,text=text,
                finbert_text=text,finbert_text_kind='original_headline_only',text_sha256=document.text_sha256,
                raw_sha256=document.raw_sha256,published_at=None,published_date=row['published_date'],
                publication_precision='day',publication_basis='FDA posting-date index reviewed via web tool',
                publication_evidence_json=json.dumps(dict(url=config['publication_date_proof_url'],scope=config['date_proof_scope'],
                    review_config_sha256=sha256(CONFIG),hash_scope='authored transcription, NOT full primary page')),
                modified_values_json='[]',received_at=document.received_at,available_at=document.available_at,
                historical_pit_certified=False,coverage_status='unknown',selection_kind='curated_regulatory_notice',
                capture_kind=config['capture_kind'],rights=document.rights))
            for alias,entity in row['entities'].items():
                links.append(dict(article_id=article_id,entity_id=entity,alias=alias,available_at=document.available_at,
                    association_basis='Assistant reviewed explicit FDA headline company, not a guessed ticker',
                    source_document_id=document.source_document_id))
        files=[]
        for name,frame in [('articles',pd.DataFrame(articles)),('article_entity_links',pd.DataFrame(links)),
                           ('source_documents',documents_frame(documents))]:
            path=OUTPUT/(name+'.parquet');atomic_parquet(frame,path)
            files.append(dict(path=path.name,sha256=sha256(path)))
        report=dict(status='curated_excerpt_supplement',articles=len(articles),full_article_bodies=0,
            day_precision_only=len(articles),historical_pit_certified=False,coverage_status='unknown',network_requests=0,
            publication_date_not_recall_initiation=True,recipe_sha256=digest(rec))
        atomic_json(OUTPUT/'report.json',report);files.append(dict(path='report.json',sha256=sha256(OUTPUT/'report.json')))
        atomic_json(OUTPUT/'manifest.json',files);return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--resume',action='store_true')
    a=p.parse_args();initialize(ROOT/'.cache/PFE');print(json.dumps(execute(a),indent=2))
