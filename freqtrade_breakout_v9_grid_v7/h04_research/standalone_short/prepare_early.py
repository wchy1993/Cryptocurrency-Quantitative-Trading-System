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
        months = pd.period_range(max(FIRST, listing).strftime('%Y-%m'), '2023-11', freq='M')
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
        quotes[pair] = q[(q.index >= max(FIRST, listing.ceil('D'))) & (q > 0)]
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
            times = pd.read_feather(target, columns=['date']).date
            facts[kind] = dict(first=str(times.iloc[0]), last=str(times.iloc[-1]), rows=len(times), digest=digest(target))
            if kind == '1m-futures':
                gap = times.diff().dt.total_seconds().dropna()
                facts[kind]['interior_missing_minutes'] = int((gap/60-1).sum())
                dest = EARLY / 'minutes' / stem(pair)
                if not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    bars = pd.read_feather(target)
                    with TemporaryDirectory(dir=dest.parent) as tmpdir:
                        bundle=Path(tmpdir)/'bundle'
                        bundle.mkdir()
                        np.save(bundle/'time.npy',pd.DatetimeIndex(bars.date).as_unit('s').asi8)
                        np.save(bundle/'ohlcv.npy',np.ascontiguousarray(bars[OHLCV[1:]].to_numpy(dtype=float)))
                        bundle.rename(dest)
        # Require mark and funding coverage when futures can be traded.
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
