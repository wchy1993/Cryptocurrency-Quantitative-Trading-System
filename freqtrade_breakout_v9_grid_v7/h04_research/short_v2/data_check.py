"""Reconcile the independent 40-contract minute maps with every pinned native market file."""
import numpy as np
import pandas as pd

from paths import HOLD,RESULTS,digest,read_json,save_json,stem

def check():
    ledger=read_json(RESULTS/'external'/'early_inputs.json')
    source=HOLD/'data'/'futures'
    count=0
    for pair,facts in ledger['data'].items():
        name=stem(pair)
        for kind,r in facts.items():
            file=source/(name+'-'+kind+'.feather')
            if digest(file)!=r['digest']:
                raise ValueError(f'Changed market data for {pair}: {kind}')
            if kind=='1m-futures':
                frame=pd.read_feather(file)
                folder=HOLD/'minutes'/name
                times=np.load(folder/'time.npy',mmap_mode='r')
                bars=np.load(folder/'ohlcv.npy',mmap_mode='r')
                np.testing.assert_array_equal(times,pd.DatetimeIndex(frame.date).as_unit('s').asi8)
                for j,col in enumerate(('open','high','low','close','volume')):
                    np.testing.assert_array_equal(bars[:,j],frame[col].to_numpy())
                count+=len(times)
    btc=read_json(RESULTS/'external'/'benchmark.json')
    if digest(source/'BTC_USDT_USDT-1h-futures.feather')!=btc['sha256']:
        raise ValueError('Informative BTC changed')
    funding=read_json(RESULTS/'external'/'benchmark_funding.json')
    if digest(source/'BTC_USDT_USDT-1h-funding_rate.feather')!=funding['sha256']:
        raise ValueError('Informative BTC funding changed')
    result=dict(markets=len(ledger['pairs']),audited_minutes=count,data_sha256=digest(RESULTS/'external'/'early_inputs.json'))
    result['btc_funding_sha256']=funding['sha256']
    result['market_limits_sha256']=digest(RESULTS/'external'/'market_limits.json')
    if result['market_limits_sha256']!=digest(HOLD/'markets.json'):
        raise ValueError('Archived contract limits differ from the replay inputs')
    save_json(RESULTS/'external'/'verification.json',result)
    print(result)

if __name__=='__main__':
    check()
