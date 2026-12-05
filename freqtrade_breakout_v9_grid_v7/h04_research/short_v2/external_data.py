"""Construct the two reserved baskets using June 2023 liquidity only, and seal their market inputs."""
import hashlib
import os
from unittest.mock import patch

import ccxt
import pandas as pd
import requests

from paths import ALL,CANDLES,HOLD,RESULTS,RULES,default_source,digest,read_json,save_json,stem,utc
import prepare_early


def membership():
    key=RESULTS/'external_members.json'
    if key.exists():
        return read_json(key)
    snapshot=HOLD/'exchange_info.json'
    if not snapshot.exists():
        reply=requests.get('https://fapi.binance.com/fapi/v1/exchangeInfo',timeout=30)
        reply.raise_for_status()
        save_json(snapshot,reply.json())
    client=ccxt.binance()
    source=default_source()
    candidates={}
    june,july=map(utc,['2023-06-01','2023-07-01'])
    for record in read_json(snapshot)['symbols']:
        if (record.get('contractType')!='PERPETUAL' or record.get('quoteAsset')!='USDT' or record.get('status')!='TRADING'
            or pd.Timestamp(record['onboardDate'],unit='ms',tz='UTC')>=june):
            continue
        m=client.parse_market(record)
        pair=m['symbol']
        path=source/(stem(pair)+'-1h-futures.feather')
        if pair in ALL or not path.is_file() or not m['linear'] or m['contractSize']!=1:
            continue
        bars=pd.read_feather(path,columns=['date','close','volume'])
        bars=bars[bars.date.between(june,july,inclusive='left')].set_index('date')
        days=(bars.close*bars.volume).resample('D').sum(min_count=20)
        if days.count()>=28 and days.median()>=5e6:
            candidates[pair]=m
    ranked=sorted(candidates,key=lambda p:hashlib.sha256(('weakness-short-v2-20261205|'+p).encode()).hexdigest())
    if len(ranked)<40:
        raise ValueError(f'Insufficient untouched markets: {len(ranked)}')
    chosen=ranked[:40]
    save_json(HOLD/'markets.json',{p:candidates[p] for p in chosen})
    result=dict(eligible=len(ranked),ranked=ranked,baskets=dict(outside_a=chosen[::2],outside_b=chosen[1::2]),
                protocol=digest(RESULTS.parent/'protocol.json'),metadata_sha256=digest(snapshot))
    save_json(key,result)
    return result


def build():
    groups=membership()['baskets']
    pairs=sorted(groups['outside_a']+groups['outside_b'])
    if set(pairs)&set(ALL) or len(set(pairs))!=40:
        raise ValueError('Holdout overlaps the earlier study')
    start,end=map(utc,RULES['external'])
    with patch.multiple(prepare_early,EARLY=HOLD,RESULTS=RESULTS/'external',MARKETS=HOLD/'markets.json',
                        REFERENCE=pairs,FIRST=utc('2023-06-01'),START=start,END=end):
        prepare_early.prepare(default_source())
    # BTC is informative only on these baskets, including during the warm-up.
    name='BTC_USDT_USDT-1h-futures.feather'
    source=default_source()/name
    target=HOLD/'data'/'futures'/name
    raw=pd.read_feather(source)
    raw=raw[raw.date.between(utc('2023-06-01'),end,inclusive='left')]
    if raw.date.duplicated().any() or len(raw)!=int((end-utc('2023-06-01')).total_seconds()/3600):
        raise ValueError('Incomplete BTC informative tape')
    raw.reset_index(drop=True).to_feather(target)
    save_json(RESULTS/'external'/'benchmark.json',dict(pair='BTC/USDT:USDT',sha256=digest(target)))


if __name__=='__main__':
    build()
