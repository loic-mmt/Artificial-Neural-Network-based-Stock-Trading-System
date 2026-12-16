import hashlib
import json
from pathlib import Path
import pandas as pd
import pytest
from trading_system.data.pfe_completion import read_completion_block,join_completion_features


def write_block(root,block='local/daily',ticker='AAPL',column='example.value'):
    directory=root/block
    (directory/'receipts').mkdir(parents=True)
    (directory/'features').mkdir()
    timestamp=pd.date_range('2025-10-14',periods=2,freq='h',tz='UTC')
    frame=pd.DataFrame(dict(timestamp=timestamp,ticker=ticker,structural_bar_close=timestamp+pd.Timedelta('1h')))
    frame[column]=[1.,2.]
    path=directory/'features'/(ticker+'.parquet');frame.to_parquet(path,index=False)
    (directory/'receipts'/(ticker+'.json')).write_text(json.dumps(dict(ticker=ticker,rows=2,columns=[column],
        features=dict(path='features/'+ticker+'.parquet',sha256=hashlib.sha256(path.read_bytes()).hexdigest()))))
    return frame


def test_non_pit_requires_explicit_consent(tmp_path):
    write_block(tmp_path)
    with pytest.raises(ValueError,match='NOT certified'):read_completion_block(tmp_path,'local/daily','AAPL')


def test_exact_keys_join_global_and_missing_rows_no_forward_fill(tmp_path):
    frame=write_block(tmp_path)
    base=frame.drop(columns='example.value').copy()
    base.loc[1,'timestamp']+=pd.Timedelta('10h');base.loc[1,'structural_bar_close']+=pd.Timedelta('10h')
    joined=join_completion_features(base,tmp_path,'AAPL',blocks=['local/daily'],allow_non_pit=True)
    assert joined['example.value'].iloc[0]==1 and pd.isna(joined['example.value'].iloc[1])
    write_block(tmp_path,'local/macro','GLOBAL','macro.x')
    joined=join_completion_features(frame,tmp_path,'AAPL',blocks=['local/macro'],allow_non_pit=True)
    assert joined['macro.x'].tolist()==[1,2]


def test_changed_parquet_rejected(tmp_path):
    write_block(tmp_path)
    path=tmp_path/'local/daily/features/AAPL.parquet'
    with path.open('ab') as stream:stream.write(b'changed')
    with pytest.raises(ValueError,match='Changed registered'):read_completion_block(tmp_path,'local/daily','AAPL',allow_non_pit=True)


def test_duplicate_columns_rejected(tmp_path):
    frame=write_block(tmp_path)
    with pytest.raises(ValueError,match='Duplicate feature'):join_completion_features(frame,tmp_path,'AAPL',blocks=['local/daily'],allow_non_pit=True)


def test_ticker_and_registered_path_escape_rejected(tmp_path):
    write_block(tmp_path)
    with pytest.raises(ValueError,match='ticker'):read_completion_block(tmp_path,'local/daily','../../elsewhere',allow_non_pit=True)
    receipt=tmp_path/'local/daily/receipts/AAPL.json';saved=json.loads(receipt.read_text())
    saved['features']['path']='../../outside.parquet';receipt.write_text(json.dumps(saved))
    with pytest.raises(ValueError,match='escapes'):read_completion_block(tmp_path,'local/daily','AAPL',allow_non_pit=True)
