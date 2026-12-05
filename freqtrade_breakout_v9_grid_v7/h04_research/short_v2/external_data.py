"""Construct the two reserved baskets using June 2023 liquidity only, and seal their market inputs."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from unittest.mock import patch
import zipfile

import ccxt
import numpy as np
import pandas as pd
import requests

from paths import ALL,HOLD,MARKETS,RESULTS,WINDOWS,default_source,digest,read_json,save_json,stem,utc
import prepare_early
from archives import archive_key,fetch
from inputs import OHLCV


def request_public(*args,**kwargs):
    for attempt in range(5):
        response=requests.get(*args,**kwargs)
        if response.status_code not in (429,418) or attempt==4:
            return response
        time.sleep(max(2,min(60,int(response.headers.get('Retry-After','60')))))


def restore_archives(path,pair,kind,days):
    if days.empty:
        return
    keys=[archive_key(pair,kind,month) for month in sorted(set(days.strftime('%Y-%m')))]
    archive=HOLD/'archives'
    def load(key):
        fetch(archive,key)
        with zipfile.ZipFile(archive/key) as z,z.open(z.namelist()[0]) as f:
            raw=pd.read_csv(f,header=None,usecols=range(6),names=OHLCV,low_memory=False)
        stamps=pd.to_numeric(raw.date,errors='coerce')
        raw=raw[stamps.notna()].copy()
        raw['date']=pd.to_datetime(stamps.dropna().astype('int64'),unit='ms',utc=True)
        raw=raw[raw.date.dt.floor('D').isin(days)]
        raw[OHLCV[1:]]=raw[OHLCV[1:]].astype(float)
        return raw
    with ThreadPoolExecutor(max_workers=4) as pool:
        official=pd.concat(pool.map(load,keys),ignore_index=True)
    original=pd.read_feather(path)
    extra=official.loc[~official.date.isin(original.date)]
    if extra.empty:
        return
    overlap=original.merge(official,on='date',suffixes=('_local','_official'))
    for k in OHLCV[1:]:
        np.testing.assert_allclose(overlap[k+'_local'],overlap[k+'_official'],rtol=1e-6,atol=1e-9)
    merged=pd.concat([original,extra],ignore_index=True).sort_values('date').reset_index(drop=True)
    if merged.date.duplicated().any():
        raise ValueError(f'Duplicated archived {kind} for {pair}')
    merged['date']=merged.date.dt.as_unit('ms')
    with TemporaryDirectory(dir=HOLD) as temp:
        tmp=Path(temp)/path.name
        merged.to_feather(tmp)
        tmp.replace(path)


original_days=prepare_early.restore_traded_days
original_marks=prepare_early.complete_marks
original_funding=prepare_early.official_funding


def archive_fixings(symbol,month):
    key=archive_key(symbol.removesuffix('USDT')+'/USDT:USDT','1h-funding_rate',month)
    fetch(HOLD/'archives',key)
    with zipfile.ZipFile(HOLD/'archives'/key) as z,z.open(z.namelist()[0]) as stream:
        df=pd.read_csv(stream,usecols=['calc_time','last_funding_rate'],dtype={'last_funding_rate':str})
    return [dict(symbol=symbol,fundingTime=int(r.calc_time),fundingRate=r.last_funding_rate) for r in df.itertuples()]


def funding_history(symbol):
    receipt=HOLD/'funding'/(symbol+'.json')
    if not receipt.exists():
        months=pd.period_range('2023-06','2026-07',freq='M')
        with ThreadPoolExecutor(max_workers=5) as pool:
            rows=[r for month in pool.map(lambda m:archive_fixings(symbol,str(m)),months) for r in month]
        times=[r['fundingTime'] for r in rows]
        if times!=sorted(set(times)):
            raise ValueError('Unordered or duplicate archived funding settlements')
        save_json(receipt,rows)
    return original_funding(symbol)


def complete_days(path,pair,symbol,kind,active):
    dates=pd.read_feather(path,columns=['date']).date.dt.floor('D')
    count=dates.value_counts().reindex(active,fill_value=0)
    restore_archives(path,pair,kind,count[count<(1440 if kind=='1m-futures' else 24)].index)
    original_days(path,pair,symbol,kind,active)


def complete_marks(futures,pair,symbol):
    path=futures/(stem(pair)+'-1h-mark.feather')
    expected=pd.DatetimeIndex(pd.read_feather(futures/(stem(pair)+'-1h-futures.feather'),columns=['date']).date)
    observed=pd.DatetimeIndex(pd.read_feather(path,columns=['date']).date)
    restore_archives(path,pair,'1h-mark',expected.difference(observed).floor('D').unique())
    original_marks(futures,pair,symbol)


def membership():
    key=RESULTS/'external_members.json'
    if key.exists():
        members=read_json(key)
        pinned=RESULTS/'external'/'market_limits.json'
        if pinned.exists():
            records=read_json(pinned)
            required={p for group in members['baskets'].values() for p in group}|{'BTC/USDT:USDT'}
            if set(records)!=required:
                raise ValueError('Market snapshot differs from the registered baskets')
            cached=HOLD/'markets.json'
            if cached.is_file() and digest(cached)!=digest(pinned):
                raise ValueError('Local contract metadata differs from the sealed snapshot')
            if not cached.is_file():
                save_json(cached,records)
        return members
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


def benchmark_funding():
    """Also provision the BTC settlement series read by the legacy rotation context."""
    target=HOLD/'data'/'futures'/'BTC_USDT_USDT-1h-funding_rate.feather'
    with patch.object(prepare_early,'EARLY',HOLD):
        frame=funding_history('BTCUSDT')
    dates=pd.date_range(utc('2023-06-01'),utc(WINDOWS['data_coverage'][1]),freq='8h',inclusive='left')
    if not pd.DatetimeIndex(frame.date).equals(dates.as_unit('ms')) or not np.isfinite(frame.open).all():
        raise ValueError('Incomplete archived BTC funding settlements')
    frame.to_feather(target)
    save_json(RESULTS/'external'/'benchmark_funding.json',dict(pair='BTC/USDT:USDT',rows=len(frame),sha256=digest(target)))


def build():
    groups=membership()['baskets']
    pairs=sorted(groups['outside_a']+groups['outside_b'])
    if set(pairs)&set(ALL) or len(set(pairs))!=40:
        raise ValueError('Holdout overlaps the earlier study')
    metadata=read_json(HOLD/'markets.json')
    metadata['BTC/USDT:USDT']=read_json(MARKETS)['BTC/USDT:USDT']
    save_json(HOLD/'markets.json',metadata)
    pinned=RESULTS/'external'/'market_limits.json'
    if not pinned.exists():
        save_json(pinned,metadata)
    if digest(pinned)!=digest(HOLD/'markets.json'):
        raise ValueError('External replay would use different market limits')
    start,end=map(utc,WINDOWS['data_coverage'])
    with patch.multiple(prepare_early,EARLY=HOLD,RESULTS=RESULTS/'external',MARKETS=HOLD/'markets.json',
                        REFERENCE=pairs,FIRST=utc('2023-06-01'),START=start,END=end,
                        restore_traded_days=complete_days,complete_marks=complete_marks,
                        official_funding=funding_history,
                        requests=SimpleNamespace(get=request_public)):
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
    benchmark_funding()


if __name__=='__main__':
    build()
