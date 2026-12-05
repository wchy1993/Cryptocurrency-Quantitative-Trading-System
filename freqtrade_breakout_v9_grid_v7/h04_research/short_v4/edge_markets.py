"""Prepare real monthly Binance history for the independent, rolling-admission E/F cohorts."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from functools import partial
import os
from pathlib import Path
import ccxt
import numpy as np
import pandas as pd
import requests
from locations import *
from fresh_markets import KINDS
from archives import archive_key,fetch
from inputs import OHLCV,read_month

ROOT=CACHE/'edge_markets'
FIRST,END=map(utc,['2023-10-01','2026-12-01'])


def specifications():
    spec=read_json(RESULTS/'edge_members.json')
    selected=set(spec['active_from'])
    client=ccxt.binance()
    markets={}
    for row in read_json(HOLD/'exchange_info.json')['symbols']:
        if row.get('quoteAsset')!='USDT' or row.get('contractType')!='PERPETUAL' or row.get('status')!='TRADING':
            continue
        pair=row.get('baseAsset','')+'/USDT:USDT'
        if pair in selected:
            market=client.parse_market(row)
            if market['symbol']!=pair or not market['linear'] or market['contractSize']!=1:raise ValueError('Market contract units differ')
            markets[pair]=market
    if set(markets)!=selected:raise ValueError('Incomplete reserve metadata')
    return spec,markets


def months(market):
    onboard=pd.to_datetime(market['info']['onboardDate'],unit='ms',utc=True)
    start=max(FIRST,onboard.floor('D').replace(day=1))
    return pd.period_range(start.strftime('%Y-%m'),'2026-11',freq='M').astype(str)


def obtain(task):
    pair,kind,month=task
    key=archive_key(pair,kind,month)
    dest=ROOT/'archives'
    try:
        fetch(dest,key)
    except requests.HTTPError as err:
        if err.response is None or err.response.status_code!=404:raise
        return None
    return dest/key


def download():
    _,markets=specifications()
    tasks=[(p,k,m) for p,row in markets.items() for k in KINDS for m in months(row)]
    with ThreadPoolExecutor(max_workers=9) as group:
        for i,_ in enumerate(group.map(obtain,tasks),1):
            if i%500==0:print('Archive requests',i,'/',len(tasks),flush=True)


def prepare_pair(pair,market):
    receipt=ROOT/'checks'/(stem(pair)+'.json')
    if receipt.exists():return
    folder=ROOT/'data/futures'
    folder.mkdir(parents=True,exist_ok=True)
    hashes={};coverage={}
    periods=months(market)
    admitted=pd.Timestamp(read_json(RESULTS/'edge_members.json')['active_from'][pair])
    for kind in KINDS:
        present=[file for month in periods if (file:=obtain((pair,kind,month))) is not None]
        if not present:raise ValueError(f'No official bars for {pair} {kind}')
        frame=pd.concat((read_month(file,kind) for file in present),ignore_index=True)
        frame.date=frame.date.dt.as_unit('ms')
        frame=frame.loc[frame.date.ge(FIRST)&frame.date.lt(END)].reset_index(drop=True)
        if frame.date.duplicated().any() or not frame.date.is_monotonic_increasing or not np.isfinite(frame[OHLCV[1:]].to_numpy()).all():
            raise ValueError(f'Invalid archive content for {pair} {kind}')
        if frame.date.iloc[0]>=admitted or frame.date.iloc[-1]<END-pd.Timedelta(days=1):raise ValueError(f'Missing observable span for {pair} {kind}')
        coverage[kind]=dict(first=frame.date.iloc[0].isoformat(),last=frame.date.iloc[-1].isoformat(),rows=len(frame))
        if kind!='1h-funding_rate':
            step='min' if kind=='1m-futures' else 'h'
            expected=pd.date_range(frame.date.iloc[0],END,freq=step,inclusive='left')
            missing=expected.difference(pd.DatetimeIndex(frame.date))
            if len(missing):
                import fresh_markets
                from unittest.mock import patch
                if len(missing)>1440*2:
                    raise ValueError(f'Extended market interruption requires settlement review for {pair} {kind}')
                with patch.object(fresh_markets,'FRESH',ROOT):
                    repaired=fresh_markets.exchange_repairs(pair.split('/')[0]+'USDT',kind,missing)
                if len(repaired):frame=pd.concat((frame,repaired),ignore_index=True).sort_values('date').reset_index(drop=True)
            coverage[kind]['missing']=len(expected.difference(pd.DatetimeIndex(frame.date)))
        output=folder/(stem(pair)+'-'+kind+'.feather')
        frame.to_feather(output)
        hashes[output.relative_to(ROOT).as_posix()]=digest(output)
        if kind=='1m-futures':
            minute=ROOT/'minutes'/stem(pair)
            minute.mkdir(parents=True,exist_ok=True)
            np.save(minute/'time.npy',pd.DatetimeIndex(frame.date).as_unit('s').asi8)
            np.save(minute/'ohlcv.npy',np.ascontiguousarray(frame[OHLCV[1:]].to_numpy(dtype=float)))
            for f in minute.glob('*.npy'):hashes[f.relative_to(ROOT).as_posix()]=digest(f)
    save_json(receipt,dict(pair=pair,files=hashes,coverage=coverage))


def build():
    spec,markets=specifications()
    for p,m in markets.items():prepare_pair(p,m)
    btc='BTC/USDT:USDT'
    for kind in KINDS[1:]:
        name=stem(btc)+'-'+kind+'.feather'
        source=FRESH/'data/futures'/name
        target=ROOT/'data/futures'/name
        if not target.exists():os.link(source,target)
        if digest(source)!=digest(target):raise ValueError('Reserve BTC benchmark differs')
    markets[btc]=read_json(FRESH/'markets.json')[btc]
    save_json(ROOT/'markets.json',markets)
    days=pd.date_range(FIRST,END,freq='D')
    for p,pairs in spec['pools'].items():
        table=pd.DataFrame({pair:np.where(days>=pd.Timestamp(spec['active_from'][pair]),1.,np.inf) for pair in pairs},index=days)
        table.to_parquet(ROOT/(p+'.parquet'))
    proof={p:read_json(ROOT/'checks'/(stem(p)+'.json')) for p in spec['active_from']}
    save_json(RESULTS/'edge_markets.json',dict(checks=proof,source=digest(RESULTS/'edge_members.json'),
              markets=digest(ROOT/'markets.json'),schedules={k:digest(ROOT/(k+'.parquet')) for k in spec['pools']}))
    print('Independent markets ready',len(proof),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['download','build'])
    (download if parser.parse_args().stage=='download' else build)()
