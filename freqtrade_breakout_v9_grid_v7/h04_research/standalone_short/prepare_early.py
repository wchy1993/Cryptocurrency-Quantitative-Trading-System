"""Prepare the separate 2021–23 regime test using local raw minutes and official quote turnover."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import requests

from common import EARLY, MARKETS, POOL_DATA, REFERENCE, RESULTS, default_source, digest, read_json, save_json, stem, utc
from archives import archive_key, fetch
from closed_volume_schedule import read_quote
from inputs import OHLCV, read_month

FIRST, START, END = map(utc, ('2021-10-01', '2021-12-01', '2023-12-01'))


def exchange_day(symbol, interval, day):
    record=EARLY/'kline_repairs'/symbol/interval/(day.strftime('%Y-%m-%d')+'.json')
    start=int(day.timestamp()*1000)
    if not record.exists():
        response=requests.get('https://fapi.binance.com/fapi/v1/klines',params=dict(
            symbol=symbol,interval=interval,startTime=start,endTime=start+86400000-1,
            limit={'1d':1,'1h':24,'1m':1440}[interval]),timeout=30)
        response.raise_for_status()
        save_json(record,response.json())
    rows=read_json(record)
    stamps=[int(r[0]) for r in rows]
    if any(t<start or t>=start+86400000 for t in stamps) or stamps!=sorted(set(stamps)):
        raise ValueError(f'Unordered or out-of-range exchange response: {symbol} {interval} {day}')
    return rows


def daily_quotes(symbol, archived, after):
    dates=pd.date_range(after,END,freq='D',inclusive='left')
    missing=dates.difference(archived.index)
    def quote(day):
        rows=exchange_day(symbol,'1d',day)
        if rows and (rows[0][0]!=int(day.timestamp()*1000) or rows[0][6]!=int((day+pd.Timedelta(days=1)).timestamp()*1000)-1):
            raise ValueError(f'Partial daily quote for {symbol}')
        return day,float(rows[0][7]) if rows else np.nan
    if len(missing):
        with ThreadPoolExecutor(max_workers=4) as pool:
            archived=pd.concat([archived,pd.Series(dict(pool.map(quote,missing)))])
    return archived[(archived.index>=after)&(archived>0)].sort_index()


def restore_traded_days(path, pair, symbol, kind, active_days):
    times=pd.read_feather(path,columns=['date']).date
    per_day=1440 if kind=='1m-futures' else 24
    counts=times.dt.floor('D').value_counts().reindex(active_days,fill_value=0)
    days=counts[counts<per_day].index
    if days.empty:
        return
    # Confirm every incomplete active day against the exchange, including the
    # partial session on the day a suspended contract resumed trading.
    interval=kind.split('-')[0]
    with ThreadPoolExecutor(max_workers=4) as pool:
        batches=list(pool.map(lambda day: exchange_day(symbol,interval,day),days))
    official=pd.DataFrame([r[:6] for batch in batches for r in batch],columns=OHLCV)
    official['date']=pd.to_datetime(official.date,unit='ms',utc=True)
    official[OHLCV[1:]]=official[OHLCV[1:]].astype(float)
    if not set(days)<=set(official.date.dt.floor('D')) or official.date.duplicated().any():
        raise ValueError(f'Positive daily turnover without matching official {kind}: {pair}')
    existing=pd.read_feather(path)
    joined=existing.merge(official,on='date',suffixes=('_local','_exchange'))
    for col in OHLCV[1:]:
        np.testing.assert_allclose(joined[col+'_local'],joined[col+'_exchange'],rtol=1e-7,atol=1e-10)
    missing=official[~official.date.isin(times)]
    if not missing.empty:
        merged=pd.concat([existing,missing],ignore_index=True).sort_values('date').reset_index(drop=True)
        merged['date']=merged.date.dt.as_unit('ms')
        with TemporaryDirectory(dir=EARLY) as temp:
            tmp=Path(temp)/path.name
            merged.to_feather(tmp)
            tmp.replace(path)
        print('Restored exchange bars',pair,kind,len(missing),flush=True)


def official_funding(symbol):
    path=EARLY/'funding'/f'{symbol}.json'
    if path.is_file():
        rows=read_json(path)
    else:
        cursor, last=int(FIRST.timestamp()*1000), int(END.timestamp()*1000)-1
        rows=[]
        while cursor<=last:
            response=requests.get('https://fapi.binance.com/fapi/v1/fundingRate', params=dict(
                symbol=symbol,startTime=cursor,endTime=last,limit=1000),timeout=30)
            response.raise_for_status()
            batch=response.json()
            if not batch:
                break
            if batch[0]['fundingTime']<cursor or batch[-1]['fundingTime']>last:
                raise ValueError('Unexpected funding pagination')
            rows.extend(batch)
            cursor=batch[-1]['fundingTime']+1
            if len(batch)<1000:
                break
        save_json(path,rows)
    dates=pd.to_datetime([x['fundingTime'] for x in rows],unit='ms',utc=True).floor('h')
    frame=pd.DataFrame({'date':dates,'open':[float(x['fundingRate']) for x in rows]})
    frame[['high','low','close','volume']]=0.
    return frame[OHLCV]


def complete_marks(futures,pair,symbol):
    name=stem(pair)
    prices=pd.DatetimeIndex(pd.read_feather(futures/(name+'-1h-futures.feather'),columns=['date']).date)
    path=futures/(name+'-1h-mark.feather')
    marks=pd.read_feather(path)
    missing=prices.difference(pd.DatetimeIndex(marks.date))
    if not len(missing):
        return
    additions=[]
    for day in missing.floor('D').unique():
        record=EARLY/'mark_repairs'/symbol/(day.strftime('%Y-%m-%d')+'.json')
        if not record.exists():
            begin=int(day.timestamp()*1000)
            response=requests.get('https://fapi.binance.com/fapi/v1/markPriceKlines',params=dict(symbol=symbol,
                interval='1h',startTime=begin,endTime=begin+86400000-1,limit=24),timeout=25)
            response.raise_for_status()
            save_json(record,response.json())
        raw=read_json(record)
        if not raw:
            continue
        df=pd.DataFrame(raw).iloc[:,:6].copy()
        df.columns=OHLCV
        df['date']=pd.to_datetime(df.date,unit='ms',utc=True)
        df[OHLCV[1:]]=df[OHLCV[1:]].astype(float)
        additions.append(df[df.date.isin(missing)])
    combined=pd.concat([marks,*additions],ignore_index=True).sort_values('date').reset_index(drop=True)
    if len(prices.difference(pd.DatetimeIndex(combined.date))) or combined.date.duplicated().any():
        raise ValueError(f'Official mark candles incomplete for {pair}')
    with TemporaryDirectory(dir=EARLY) as temp:
        tmp=Path(temp)/path.name
        combined.to_feather(tmp)
        tmp.replace(path)


def prepare(source):
    futures = EARLY / 'data' / 'futures'
    futures.mkdir(parents=True, exist_ok=True)
    markets = read_json(MARKETS)
    pairs = [p for p in REFERENCE if pd.Timestamp(markets[p]['info']['onboardDate'], unit='ms', tz='UTC') < END]
    if len(pairs) < 20:
        raise ValueError('Insufficient archived reserve')
    archive = EARLY / 'archives'
    inputs, quotes, months_by_pair = {}, {}, {}
    jobs = {}
    for pair in pairs:
        listing = pd.Timestamp(markets[pair]['info']['onboardDate'],unit='ms',tz='UTC')
        months = pd.period_range(max(FIRST, listing).strftime('%Y-%m'), (END-pd.Timedelta(days=1)).strftime('%Y-%m'), freq='M')
        months_by_pair[pair] = months
        for month in months:
            key = f"klines/{markets[pair]['id']}/1d/{markets[pair]['id']}-1d-{month}.zip"
            jobs[key] = archive
        for kind in ('1m-futures','1h-futures','1h-mark','1h-funding_rate'):
            path = source / f'{stem(pair)}-{kind}.feather'
            complete = path.with_name(f'{stem(pair)}-1h-mark-complete.feather')
            if kind == '1h-mark' and complete.exists():
                path = complete
            if not path.exists() and kind!='1h-funding_rate':
                for month in months:
                    jobs[archive_key(pair, kind, str(month))] = archive
            inputs[pair,kind] = path
    def download(item):
        key, directory = item
        fetch(directory, key)
    with ThreadPoolExecutor(max_workers=10) as executor:
        for _ in executor.map(download, jobs.items()):
            pass
    audit = {}
    for pair in pairs:
        months = months_by_pair[pair]
        symbol = markets[pair]['id']
        listing = pd.Timestamp(markets[pair]['info']['onboardDate'], unit='ms', tz='UTC')
        q = pd.concat([read_quote(archive / f'klines/{symbol}/1d/{symbol}-1d-{m}.zip') for m in months])
        quotes[pair] = daily_quotes(symbol,q,max(FIRST,listing.ceil('D')))
        facts = {}
        for kind in ('1m-futures','1h-futures','1h-mark','1h-funding_rate'):
            name = f'{stem(pair)}-{kind}.feather'
            raw = inputs[pair,kind]
            target = futures / name
            if not target.exists() or (kind=='1h-funding_rate' and not (EARLY/'funding'/f'{symbol}.json').exists()):
                if kind=='1h-funding_rate':
                    frame=official_funding(symbol)
                elif raw.is_file():
                    frame = pd.read_feather(raw, columns=OHLCV)
                else:
                    frame = pd.concat([read_month(archive / archive_key(pair,kind,str(m)),kind) for m in months], ignore_index=True)
                frame = frame[frame.date.between(FIRST, END, inclusive='left')].copy()
                frame['date'] = pd.to_datetime(frame.date,utc=True).dt.as_unit('ms')
                # Official older funding timestamps can be a few milliseconds after the hour.
                if kind == '1h-funding_rate':
                    frame['date'] = frame.date.dt.floor('h')
                frame.reset_index(drop=True,inplace=True)
                if frame.empty or frame.date.duplicated().any() or not frame.date.is_monotonic_increasing:
                    raise ValueError(f'Missing, duplicated or unsorted history for {name}')
                with TemporaryDirectory(dir=EARLY) as temp:
                    tmp = Path(temp) / name
                    frame.to_feather(tmp)
                    tmp.replace(target)
            if kind in ('1m-futures','1h-futures'):
                restore_traded_days(target,pair,symbol,kind,quotes[pair].index)
            times = pd.read_feather(target, columns=['date']).date
            facts[kind] = dict(first=str(times.iloc[0]), last=str(times.iloc[-1]), rows=len(times), digest=digest(target))
            if kind == '1m-futures':
                gap = times.diff().dt.total_seconds().dropna()
                facts[kind]['interior_missing_minutes'] = int((gap/60-1).sum())
                dest = EARLY / 'minutes' / stem(pair)
                seconds=pd.DatetimeIndex(times).as_unit('s').asi8
                if not (dest/'time.npy').exists() or not np.array_equal(np.load(dest/'time.npy'),seconds):
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    bars = pd.read_feather(target)
                    with TemporaryDirectory(dir=dest.parent) as tmpdir:
                        bundle=Path(tmpdir)/'bundle'
                        bundle.mkdir()
                        np.save(bundle/'time.npy',seconds)
                        np.save(bundle/'ohlcv.npy',np.ascontiguousarray(bars[OHLCV[1:]].to_numpy(dtype=float)))
                        dest.mkdir(exist_ok=True)
                        (bundle/'ohlcv.npy').replace(dest/'ohlcv.npy')
                        (bundle/'time.npy').replace(dest/'time.npy')
        # Require mark and funding coverage when futures can be traded.
        complete_marks(futures,pair,symbol)
        mark_file=futures/(stem(pair)+'-1h-mark.feather')
        mark_dates=pd.read_feather(mark_file,columns=['date']).date
        facts['1h-mark'].update(first=str(mark_dates.iloc[0]),last=str(mark_dates.iloc[-1]),rows=len(mark_dates),digest=digest(mark_file))
        fut = facts['1h-futures']
        for kind in ('1h-mark','1h-funding_rate'):
            if (pd.Timestamp(facts[kind]['last']) < pd.Timestamp(fut['last'])-pd.Timedelta(days=1)
                or pd.Timestamp(facts[kind]['first']) > max(START,pd.Timestamp(fut['first'])+pd.Timedelta(days=1))):
                raise ValueError(f'{pair} lacks {kind} coverage')
        audit[pair] = facts
        print('Prepared',pair,flush=True)
    amounts = pd.DataFrame(quotes).sort_index()
    calendar = pd.date_range(FIRST,END,freq='D',inclusive='left')
    amounts = amounts.reindex(calendar)
    ranks = amounts[sorted(pairs)].rank(axis=1, method='first', ascending=False).reindex(columns=pairs)
    ranks.index += pd.Timedelta(days=1)
    ranks.to_parquet(EARLY/'ranks.parquet')
    amounts.to_parquet(EARLY/'quote.parquet')
    active = ranks.loc[START:END-pd.Timedelta(days=1)].notna().sum(axis=1)
    save_json(RESULTS/'early_inputs.json',dict(pairs=pairs,start=str(START),end_exclusive=str(END),minimum_daily_contracts=int(active.min()),
              maximum_daily_contracts=int(active.max()),rank_hash=digest(EARLY/'ranks.parquet'),quote_hash=digest(EARLY/'quote.parquet'),data=audit))
    print('Verified early-market data',len(pairs),int(active.min()),int(active.max()),flush=True)


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source',type=Path,default=default_source())
    prepare(cli.parse_args().source)
