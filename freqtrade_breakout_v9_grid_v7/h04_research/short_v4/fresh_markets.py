"""Prepare two previously unused asset baskets without reading any strategy outcomes."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import zipfile

import ccxt
import numpy as np
import pandas as pd
import requests

from locations import *
from archives import archive_key, fetch
from inputs import OHLCV, read_month
from external_data import request_public

FIRST,END=utc('2023-10-01'),utc('2026-12-01')
MONTHS=pd.period_range('2023-10','2026-11',freq='M').astype(str)
KINDS=('1m-futures','1h-futures','1h-mark','1h-funding_rate')


def members():
    reference=read_json(RESEARCH/'short_v2/results/external_members.json')
    ranked=reference['ranked']
    pools={'fresh_c':ranked[40:60],'fresh_d':ranked[60:79]}
    pairs=pools['fresh_c']+pools['fresh_d']
    previous=set(REFERENCE)|set(reference['baskets']['outside_a'])|set(reference['baskets']['outside_b'])
    if len(set(pairs))!=39 or previous.intersection(pairs):
        raise ValueError('Validation universe overlaps earlier markets')
    return pools


def exchange_repairs(symbol,kind,missing):
    rows=[]
    endpoint='markPriceKlines' if kind=='1h-mark' else 'klines'
    step=pd.Timedelta(minutes=1) if kind.startswith('1m') else pd.Timedelta(hours=1)
    for day in missing.floor('D').unique():
        start=int(day.timestamp()*1000)
        path=FRESH/'repairs'/symbol/kind/(str(day.date())+'.json')
        if not path.exists():
            answer=request_public('https://fapi.binance.com/fapi/v1/'+endpoint,params=dict(symbol=symbol,
                        interval='1m' if kind.startswith('1m') else '1h',startTime=start,endTime=start+86400000-1,
                        limit=1440 if kind.startswith('1m') else 24),timeout=35)
            answer.raise_for_status()
            save_json(path,answer.json())
        rows.extend(read_json(path))
    if not rows:
        return pd.DataFrame(columns=OHLCV)
    raw=pd.DataFrame([i[:6] for i in rows],columns=OHLCV)
    raw.date=pd.to_datetime(raw.date,unit='ms',utc=True)
    return raw.loc[raw.date.isin(missing)].astype({k:float for k in OHLCV[1:]})


def prepare_market(pair):
    symbol=pair.split('/')[0]+'USDT'
    receipt=FRESH/'checks'/(symbol+'.json')
    if receipt.exists():
        proof=read_json(receipt)
        if all(digest(FRESH/k)==v for k,v in proof['files'].items()):
            return
    folder=FRESH/'data/futures'
    folder.mkdir(parents=True,exist_ok=True)
    files={}
    facts={}
    for kind in KINDS:
        if pair=='BTC/USDT:USDT' and kind=='1m-futures':
            continue
        keys=[archive_key(pair,kind,m) for m in MONTHS]
        root=FRESH/'archives'
        def download(key):
            fetch(root,key)
            return read_month(root/key,kind)
        with ThreadPoolExecutor(max_workers=5) as io:
            raw=pd.concat(io.map(download,keys),ignore_index=True)
        raw.date=raw.date.dt.as_unit('ms')
        if raw.date.duplicated().any() or not raw.date.is_monotonic_increasing:
            raise ValueError('Invalid archive chronology '+symbol+' '+kind)
        if kind!='1h-funding_rate':
            grid=pd.date_range(FIRST,END,inclusive='left',freq='min' if kind.startswith('1m') else 'h').as_unit('ms')
            missing=grid.difference(pd.DatetimeIndex(raw.date))
            if len(missing):
                additions=exchange_repairs(symbol,kind,missing)
                if not additions.empty:
                    raw=pd.concat([raw,additions],ignore_index=True).sort_values('date').reset_index(drop=True)
            absent=grid.difference(pd.DatetimeIndex(raw.date))
            # Preserve genuine exchange halts and disclose them. Native fills must have a real price.
            if any(not(FIRST<=t<END) for t in raw.date.iloc[[0,-1]]):
                raise ValueError('Data outside intended window')
            facts[kind]=dict(rows=len(raw),missing=len(absent),first_gap=str(absent[0]) if len(absent) else None)
        else:
            if raw.date.iloc[0]>FIRST+pd.Timedelta(hours=24) or raw.date.iloc[-1]<END-pd.Timedelta(hours=24):
                raise ValueError('Missing boundary funding for '+symbol)
            facts[kind]=dict(rows=len(raw),max_hours=float(raw.date.diff().dt.total_seconds().max()/3600))
        if not np.isfinite(raw[OHLCV[1:]].to_numpy()).all():
            raise ValueError('Nonfinite market sample '+symbol)
        dest=folder/(stem(pair)+'-'+kind+'.feather')
        raw.to_feather(dest)
        files[dest.relative_to(FRESH).as_posix()]=digest(dest)
        if kind=='1m-futures':
            minute=FRESH/'minutes'/stem(pair)
            minute.mkdir(parents=True,exist_ok=True)
            for name,value in [('time',pd.DatetimeIndex(raw.date).as_unit('s').asi8),('ohlcv',np.ascontiguousarray(raw[OHLCV[1:]].to_numpy(dtype=float)))]:
                dest=minute/(name+'.npy')
                np.save(dest,value)
                files[dest.relative_to(FRESH).as_posix()]=digest(dest)
    save_json(receipt,dict(pair=pair,coverage=facts,files=files))


def build():
    groups=members()
    manifest=RESULTS/'fresh_members.json'
    pairs=sum(groups.values(),[])
    fresh=read_json(HOLD/'exchange_info.json')
    ct=ccxt.binance()
    markets={m['symbol']:m for row in fresh['symbols'] if row.get('contractType')=='PERPETUAL'
            for m in [ct.parse_market(row)] if m['symbol'] in set(pairs)|{'BTC/USDT:USDT'}}
    if len(markets)!=40:
        raise ValueError('Public market specifications incomplete')
    save_json(manifest,dict(pools=groups,selection_source=digest(RESEARCH/'short_v2/results/external_members.json'),
                            source='Existing June 2023 liquidity screen, previously unused ranks 41-79.',
                            start=PLAN['primary'][0],end=PLAN['primary'][1]))
    save_json(FRESH/'markets.json',markets)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(prepare_market,p) for p in [*pairs,'BTC/USDT:USDT']]
        for n,future in enumerate(as_completed(futures),1):
            future.result()
            print('Prepared independent market',n,'of',len(futures),flush=True)
    proofs={p:read_json(FRESH/'checks'/(p.split('/')[0]+'USDT.json')) for p in markets}
    save_json(RESULTS/'fresh_data.json',dict(markets=digest(FRESH/'markets.json'),checks=proofs,
                membership_sha256=digest(manifest),source='Binance USD-M checksum-verified monthly archives; REST for absent intervals'))


if __name__=='__main__':
    build()
