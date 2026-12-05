"""Test sampled native fills against Binance aggregate trades and pre-order depth snapshots."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import requests

from paths_v3 import CACHE, OUTPUT, PROJECT, digest, read_json, save_json
from wallet_v3 import archived
import archives


DAILY='https://data.binance.vision/data/futures/um/daily'
RAW=CACHE/'public_ticks'
VERSIONS=('quality','v2','v3')


def sample():
    rows=[]
    for v in VERSIONS:
        if v=='v3':
            record=read_json(OUTPUT/'cases/v3_fixed50_0bp.json')
            folder=PROJECT/record['directory']
            if digest(folder/'trades.parquet')!=record['ledger_sha256']:
                raise ValueError('Candidate native ledger changed')
        else:
            folder=archived('fixed50',v)
        trades=pd.read_parquet(folder/'trades.parquet')
        trades['priority']=[hashlib.sha256(f'v3-execution-sample|{p}|{s}'.encode()).hexdigest()
                            for p,s in zip(trades.pair,trades.open_timestamp)]
        for _,g in trades.groupby(trades.open_date.dt.strftime('%Y-%m')):
            t=g.sort_values(['priority','pair']).iloc[0]
            for order in t.orders:
                if t.exit_reason=='force_exit' and not order['ft_is_entry']:
                    continue
                rows.append(dict(version=v,pair=t.pair,t=int(order['order_filled_timestamp']),price=float(order['safe_price']),
                                 qty=float(order['amount']),leg='entry' if order['ft_is_entry'] else 'cover',
                                 signal='entry' if order['ft_is_entry'] else t.exit_reason))
    return rows


def files(task):
    symbol,day=task
    out={}
    for kind in ('aggTrades','bookDepth'):
        key=f'{kind}/{symbol}/{symbol}-{kind}-{day}.zip'
        try:
            archives.fetch(RAW,key)
            out[kind]=RAW/key
        except requests.HTTPError as e:
            if e.response is None or e.response.status_code!=404:
                raise
            out[kind]=None
    return out


def scan(job):
    (symbol,day),legs,start,end=job
    zipped=files((symbol,day))
    tape=[]
    if zipped['aggTrades']:
        windows=sorted(set((d['t'],d['t']+106000) for d in legs))
        with zipfile.ZipFile(zipped['aggTrades']) as zf,zf.open(zf.namelist()[0]) as fp:
            for df in pd.read_csv(fp,usecols=['price','quantity','transact_time','is_buyer_maker'],chunksize=150000):
                t=df.transact_time.to_numpy()
                mask=np.zeros(len(t),dtype=bool)
                for a,b in windows:
                    lo,hi=np.searchsorted(t,[a,b])
                    mask[lo:hi]=True
                if mask.any():
                    tape.append(df.loc[mask])
    tape=pd.concat(tape,ignore_index=True) if tape else pd.DataFrame(columns=['price','quantity','transact_time','is_buyer_maker'])
    depth=pd.DataFrame(columns=['ms','percentage','notional'])
    if zipped['bookDepth']:
        with zipfile.ZipFile(zipped['bookDepth']) as zf,zf.open(zf.namelist()[0]) as fp:
            depth=pd.read_csv(fp,usecols=['timestamp','percentage','notional'])
        depth=depth.loc[depth.percentage.abs().eq(1)].copy()
        depth['ms']=pd.to_datetime(depth.timestamp,utc=True).astype('datetime64[ms, UTC]').astype('int64')
        depth=depth.loc[depth.ms.between(start-120000,end+106000)]
    hashes={k:(p.with_suffix('.zip.CHECKSUM').read_bytes().split()[0].decode() if p else None) for k,p in zipped.items()}
    return (symbol,day),tape,depth,hashes


def analyze(leg,tape,depth):
    t,price,quantity=leg['t'],leg['price'],leg['qty']
    anchor=t
    in_minute=tape[tape.transact_time.between(t,t+59999)]
    if leg['signal'] in ('roi','stop_loss','trailing_stop_loss'):
        cond=in_minute.price.le(price*(1+1e-10)) if leg['signal']=='roi' else in_minute.price.ge(price*(1-1e-10))
        reached=in_minute[cond]
        if reached.empty:
            return {**leg,'status':'trigger_not_observed','latency':[]}
        anchor=int(reached.transact_time.iloc[0])
    side=1 if leg['leg']=='cover' else -1
    # At the entry or detected trigger, use only the last preceding side-specific snapshot.
    side_depth=depth[depth.percentage.eq(side) & depth.ms.lt(anchor) & depth.ms.ge(anchor-120000)]
    fraction=None if side_depth.empty or side_depth.iloc[-1].notional<=0 else 100*price*quantity/side_depth.iloc[-1].notional
    latency=[]
    for delay in (1,5,15):
        start=anchor+delay*1000
        elig=tape[tape.transact_time.between(start,start+29999) & tape.is_buyer_maker.eq(side==-1)]
        allowance=.05*elig.quantity.to_numpy(dtype=float)
        fills=np.minimum(allowance,np.maximum(0.,quantity-allowance.cumsum()+allowance))
        filled=float(fills.sum())
        complete=filled>=quantity*(1-1e-8)
        vwap=float(np.dot(fills,elig.price.to_numpy())/filled) if filled else None
        adverse=10000*side*(vwap/price-1) if complete else None
        latency.append(dict(seconds=delay,complete=bool(complete),fill_ratio=min(1.,filled/quantity),adverse_bps=adverse))
    return {**leg,'status':'observed' if len(in_minute) else 'no_print_in_minute','latency':latency,
            'trigger_ms':anchor,'depth_pct':fraction}


def run():
    archives.BASE=DAILY
    legs=sample()
    tasks=defaultdict(list)
    for leg in legs:
        symbol=leg['pair'].split('/')[0]+'USDT'
        for day in pd.date_range(pd.to_datetime(leg['t']-120000,unit='ms',utc=True).floor('D'),
                                 pd.to_datetime(leg['t']+106000,unit='ms',utc=True).floor('D')):
            tasks[symbol,day.strftime('%Y-%m-%d')].append(leg)
    work=[(key,items,min(i['t'] for i in items),max(i['t'] for i in items)) for key,items in tasks.items()]
    prints=defaultdict(list)
    books=defaultdict(list)
    manifest={}
    with ThreadPoolExecutor(max_workers=5) as pool:
        for n,((symbol,day),tape,depth,hashes) in enumerate(pool.map(scan,work),1):
            prints[symbol].append(tape)
            books[symbol].append(depth)
            manifest[symbol+' '+day]=hashes
            if n%20==0:
                print('verified market samples',n,'/',len(work),flush=True)
    observations=[]
    for symbol in prints:
        ts=pd.concat(prints[symbol]).sort_values('transact_time',kind='stable')
        dep=pd.concat(books[symbol]).sort_values('ms',kind='stable')
        for leg in legs:
            if symbol==leg['pair'].split('/')[0]+'USDT':
                observations.append(analyze(leg,ts,dep))
    stats={}
    for version in (*VERSIONS,'all'):
        blocks=[o for o in observations if version=='all' or o['version']==version]
        depth=[o['depth_pct'] for o in blocks if o.get('depth_pct') is not None]
        result=dict(legs=len(blocks),trigger_not_observed=sum(o['status']=='trigger_not_observed' for o in blocks),
                    depth_n=len(depth),depth_pct_median=float(np.median(depth)) if depth else None,latency={})
        for seconds in (1,5,15):
            matched=[l for o in blocks for l in o['latency'] if l['seconds']==seconds and l['complete']]
            vals=[l['adverse_bps'] for l in matched]
            result['latency'][seconds]=dict(complete=len(matched),legs=len(blocks),p50=float(np.median(vals)) if vals else None,
                            p90=float(np.quantile(vals,.9)) if vals else None,p95=float(np.quantile(vals,.95)) if vals else None,
                            over10=sum(i>10 for i in vals))
        stats[version]=result
    if len(observations)!=len(legs):
        raise ValueError('Lost execution samples')
    save_json(CACHE/'microstructure_legs.json',dict(orders=observations,archive_sha256=manifest))
    save_json(OUTPUT/'tick_check.json',dict(sample='First sha256 by pair/time in each nonempty month, both order sides',
            first_day=min(k[1] for k in tasks),last_day=max(k[1] for k in tasks),symbol_days=len(manifest),stats=stats,
            missing_archives=sum(v is None for d in manifest.values() for v in d.values()),
            detailed_sha256=digest(CACHE/'microstructure_legs.json')))
    print(stats,flush=True)


if __name__=='__main__':
    run()
