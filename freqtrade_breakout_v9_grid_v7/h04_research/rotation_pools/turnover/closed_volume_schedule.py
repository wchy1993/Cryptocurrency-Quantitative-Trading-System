"""Produce fixed and daily turnover ranks inside the user's reserve, without substituting outside contracts."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import zipfile

import pandas as pd

from turnover_inputs import ALL,END,MARKETS,OUT,REFERENCE,ROOT,SIZES,START,digest,read_json,reserve_snapshot,save_json
from archives import fetch


def read_quote(path):
    with zipfile.ZipFile(path) as z,z.open(z.namelist()[0]) as stream:
        frame=pd.read_csv(stream,header=None,usecols=[0,7],dtype=str)
    stamps=pd.to_numeric(frame.iloc[:,0],errors='coerce')
    complete=stamps.notna()
    times=pd.to_datetime(stamps[complete].astype('int64'),unit='ms',utc=True)
    if not times.eq(times.dt.floor('D')).all():raise ValueError('Non-UTC-session candle')
    return pd.Series(pd.to_numeric(frame.loc[complete].iloc[:,1],errors='raise').to_numpy(dtype=float),index=times)


def build():
    snapshot=reserve_snapshot()
    markets=read_json(MARKETS)
    archives=ROOT/'daily_archives'
    tasks={}
    for pair in ALL:
        symbol=markets[pair]['id']
        onboarding=pd.Timestamp(int(markets[pair]['info']['onboardDate']),unit='ms',tz='UTC')
        months=pd.period_range(max(START,onboarding).strftime('%Y-%m'),(END-pd.Timedelta(days=1)).strftime('%Y-%m'),freq='M')
        tasks[pair]=[f'klines/{symbol}/1d/{symbol}-1d-{m}.zip' for m in months]
    keys=[k for group in tasks.values() for k in group]
    with ThreadPoolExecutor(max_workers=12) as executor:
        list(executor.map(partial(fetch,archives),keys))
    series={}
    for pair,files in tasks.items():
        q=pd.concat([read_quote(archives/f) for f in files]).sort_index()
        onboarding=pd.Timestamp(int(markets[pair]['info']['onboardDate']),unit='ms',tz='UTC')
        series[pair]=q[(q.index>=max(START.normalize()-pd.Timedelta(days=1),onboarding.ceil('D'))) & (q>0)]
    amounts=pd.DataFrame(series).sort_index()
    if amounts.index.has_duplicates:raise ValueError('Duplicate UTC date')
    quote_file=ROOT/'reserve_quote_turnover.parquet'
    amounts.to_parquet(quote_file)
    cutpoints={}
    static_sets={}
    raw_order={}
    files={}
    daily_meta={}
    for limit,pool in [(50,REFERENCE),(60,ALL)]:
        ordered=[r['pair'] for r in snapshot['ranked_60'] if r['pair'] in pool]
        ranks=amounts[sorted(pool)].rank(axis=1,method='first',ascending=False)
        ranks.index=ranks.index+pd.Timedelta(days=1)
        ranks=ranks[pool]  # execution order is the original deterministic order, independent of turnover ties
        f=ROOT/f'reserve_{limit}_daily_ranks.parquet'
        ranks.to_parquet(f)
        daily=ranks.loc['2023-12-01':'2026-11-30']
        if not daily.index.equals(pd.date_range('2023-12-01','2026-11-30',tz='UTC',freq='D')):
            raise ValueError('Missing ranking day')
        for n in ((30,40,50) if limit==50 else (60,)):
            key=str(n)
            winners=set(ordered[:n])
            static_sets[key]=[p for p in pool if p in winners]
            raw_order[key]=ordered[:n]
            cutpoints[key]=limit
            files[key]=dict(file=f.name,sha256=digest(f))
            active=daily.le(n)
            if (active.sum(axis=1).min()<10):
                raise ValueError('Inadequate contemporaneous breadth')
            daily_meta[key]=dict(distinct=int(active.any(axis=0).sum()),min_members=int(active.sum(axis=1).min()),
                 days_with_fewer_than_n=int((active.sum(axis=1)<n).sum()),days=len(active),
                 mean_members_replaced_per_day=float((active&~active.shift(fill_value=False)).iloc[1:].sum(axis=1).mean()))
    save_json(OUT/'reserve_fixed_membership.json',dict(kind='static',pairs_by_size=static_sets,rank_order=raw_order,
              pool_size_by_cutoff=cutpoints,source_sha256=snapshot['source_sha256'],retrieved=snapshot['retrieved']))
    save_json(OUT/'reserve_daily_membership.json',dict(kind='daily',files_by_size=files,pool_size_by_cutoff=cutpoints,
              stats=daily_meta,quote_file=quote_file.name,quote_sha256=digest(quote_file),source_archives=len(keys)))
    print(daily_meta,flush=True)


if __name__=='__main__':
    build()
