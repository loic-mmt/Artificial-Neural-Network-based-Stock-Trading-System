"""Explicitly exploratory readers for versioned PFE completion sidecars.

No PFE runtime import: these readers also work in the Python 3.10 training env.
Unknown/missing rows stay missing; no automatic historical forward filling.
"""
from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

BLOCKS={
    'local/macro':('local/macro',True),'local/references':('local/references',True),
    'local/daily':('local/daily',False),'public/market':('public/market',True),
    'public/politics':('public/politics',True),'graphs':('graphs/publication_proxy',False),
    'pagerank':('pagerank/publication_proxy',False),'sec':('sec_sparse_v2/publication_proxy',False),
    'intrabar':('intrabar/publication_proxy',False),
}
KEYS=['timestamp','ticker','structural_bar_close']


def _registered(root,entry):
    path=(root/entry['path']).resolve()
    if root.resolve() not in path.parents:raise ValueError('Sidecar path escapes registered block')
    checksum=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1048576),b''):checksum.update(chunk)
    if checksum.hexdigest()!=entry['sha256']:raise ValueError('Changed registered PFE sidecar')
    return path


def read_completion_block(directory,block,ticker,*,allow_non_pit=False):
    if not allow_non_pit:
        raise ValueError('PFE completion is NOT certified historical PIT; explicit allow_non_pit=True required')
    if block not in BLOCKS:raise ValueError('Unknown completion block')
    if not isinstance(ticker,str) or not re.fullmatch(r'[A-Z][A-Z0-9.\-]{0,15}',ticker):raise ValueError('Invalid ticker')
    relative,global_block=BLOCKS[block]
    root=Path(directory)/relative
    receipt=root/'receipts'/(('GLOBAL' if global_block else ticker)+'.json')
    saved=json.loads(receipt.read_text(encoding='utf-8'))
    frame=pd.read_parquet(_registered(root,saved['features']))
    if len(frame)!=saved['rows'] or frame.duplicated(KEYS).any():raise ValueError('Invalid sidecar keys/count')
    if not frame.ticker.eq('GLOBAL' if global_block else ticker).all():raise ValueError('Wrong sidecar ticker')
    if not frame.structural_bar_close.eq(frame.timestamp+pd.Timedelta('1h')).all():raise ValueError('Sidecar clock mismatch')
    if np.isinf(frame[saved['columns']].to_numpy(float)).any():raise ValueError('Infinite sidecar feature')
    return frame


def join_completion_features(base,directory,ticker,*,blocks,allow_non_pit=False):
    if not base.ticker.eq(ticker).all() or base.duplicated(KEYS).any():raise ValueError('Pass one ticker with unique keys')
    if not base.structural_bar_close.eq(base.timestamp+pd.Timedelta('1h')).all():raise ValueError('Base clock mismatch')
    result=base.copy()
    for block in blocks:
        frame=read_completion_block(directory,block,ticker,allow_non_pit=allow_non_pit)
        if BLOCKS[block][1]:frame=frame.assign(ticker=ticker)
        extras=[c for c in frame if c not in KEYS]
        if set(extras)&set(result):raise ValueError('Duplicate feature names; select blocks/columns explicitly')
        original_index=result.index
        result=result.merge(frame[KEYS+extras],on=KEYS,how='left',validate='one_to_one',sort=False)
        result.index=original_index
    return result
