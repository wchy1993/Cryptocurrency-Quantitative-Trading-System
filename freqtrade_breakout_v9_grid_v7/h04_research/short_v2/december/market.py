"""Freeze public Binance USD-M minute candles, hourly marks and funding for a dated replay."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import sys
import threading
import time
from unittest.mock import patch
import zipfile

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from paths import WORK, digest, read_json, save_json
from wallet import make_inputs
import archives

START = pd.Timestamp('2026-12-01', tz='Asia/Tokyo').tz_convert('UTC')
PAIRS, _, PREVIOUS = make_inputs('main', 'fixed50')
ROOT = WORK / 'december_2026'
PUBLIC = 'https://fapi.binance.com/fapi/v1'
DAILY = 'https://data.binance.vision/data/futures/um/daily'
COLUMNS = ['date','open','high','low','close','volume']
LOCAL = threading.local()


def directory(end):
    return ROOT / 'tokyo_month' / end.strftime('%Y%m%dT%H%MZ')


def api(endpoint, params):
    if not hasattr(LOCAL, 'session'):
        LOCAL.session = requests.Session()
    for attempt in range(5):
        try:
            response = LOCAL.session.get(f'{PUBLIC}/{endpoint}', params=params, timeout=25)
            if response.status_code in (418,429):
                time.sleep(max(1, int(response.headers.get('Retry-After',30))))
            response.raise_for_status()
            return response.json()
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(1 + attempt)


def ms(when):
    return int(when.timestamp()) * 1000


def klines(rows):
    frame = pd.DataFrame([r[:6] for r in rows], columns=COLUMNS)
    frame['date'] = pd.to_datetime(frame.date, unit='ms', utc=True)
    return frame.astype({column:float for column in COLUMNS[1:]})


def hourly(frame):
    aggregation = dict(open='first', high='max', low='min', close='last', volume='sum')
    indexed = frame.set_index('date')
    all_hours = indexed.resample('h').agg(aggregation)
    # Binance publishes the first actual trade as the hour open. A zero-volume
    # first minute can carry yesterday's or the preceding hour's price.
    traded = indexed[indexed.volume.gt(0)].resample('h').agg(aggregation)
    return traded.combine_first(all_hours)[list(aggregation)].reset_index()


def minute_archive(symbol, day):
    key = archives.archive_key(symbol.removesuffix('USDT')+'/USDT:USDT','1m-futures',day.strftime('%Y-%m-%d'))
    archives.fetch(ROOT/'archives', key)
    with zipfile.ZipFile(ROOT/'archives'/key) as zf, zf.open(zf.namelist()[0]) as stream:
        frame = pd.read_csv(stream, usecols=range(6))
    frame.columns = COLUMNS
    frame.date = pd.to_datetime(frame.date,unit='ms',utc=True)
    return frame.astype({col:float for col in COLUMNS[1:]})


def api_rows(endpoint,symbol,begin,end,interval=None):
    cursor = ms(begin)
    out = []
    while cursor < ms(end):
        params = dict(symbol=symbol,startTime=cursor,endTime=ms(end)-1,limit=1000)
        if interval:
            params['interval'] = interval
        page = api(endpoint,params)
        if not page:
            break
        out.extend(page)
        last = int(page[-1][0] if interval else page[-1]['fundingTime'])
        if last < cursor:
            raise ValueError(f'Repeated API page for {symbol} {endpoint}')
        cursor = last + 1
        if len(page) < params['limit']:
            break
    return out


def check_grid(frame,begin,end,step,what):
    expected = pd.date_range(begin,end,freq=step,inclusive='left').as_unit('ms')
    actual = pd.DatetimeIndex(frame.date).as_unit('ms')
    if not actual.equals(expected):
        raise ValueError(f'{what}: gaps or duplicate timestamps {list(expected.difference(actual)[:5])}')
    if not np.isfinite(frame[COLUMNS[1:]].to_numpy()).all():
        raise ValueError(f'Invalid OHLCV in {what}')
    if (frame.low.gt(frame[['open','close']].min(axis=1)).any() or
            frame.high.lt(frame[['open','close']].max(axis=1)).any() or frame.volume.lt(0).any()):
        raise ValueError(f'Invalid price or volume in {what}')


def prepare_pair(pair,end):
    target = directory(end)
    target_data = target/'data'/'futures'
    target_data.mkdir(parents=True,exist_ok=True)
    sym = pair.split('/')[0]+'USDT'
    stem = pair.replace('/','_').replace(':','_')
    today = end.floor('D')
    pieces = [minute_archive(sym, day) for day in pd.date_range(START.floor('D'),today,freq='D',inclusive='left')]
    if end > today:
        pieces.append(klines(api_rows('klines',sym,today,end,'1m')))
    minutes = pd.concat(pieces,ignore_index=True)
    minutes = minutes.loc[minutes.date.ge(START)].reset_index(drop=True)
    check_grid(minutes,START,end,'min',sym)
    hr = hourly(minutes)
    ref = klines(api_rows('klines',sym,START,end.floor('h'),'1h'))
    done = hr[hr.date < end.floor('h')].reset_index(drop=True)
    pd.testing.assert_series_equal(done.date,ref.date,check_dtype=False)
    np.testing.assert_allclose(done[COLUMNS[1:]],ref[COLUMNS[1:]],rtol=2e-7,atol=1e-7)
    hr = pd.concat([ref,hr[hr.date>=end.floor('h')]],ignore_index=True)
    # Only the first mark price of each funding hour is used by the native engine.
    raw_marks = klines(api_rows('markPriceKlines',sym,START,end,'1h'))
    if len(raw_marks) and raw_marks.date.iloc[-1]+pd.Timedelta(hours=1)>end:
        i=raw_marks.index[-1]
        raw_marks.loc[i,['high','low','close']]=raw_marks.at[i,'open']
    check_grid(raw_marks,START,end,'h',sym+' marks')
    payments = api_rows('fundingRate',sym,START,end)
    funds = pd.DataFrame({'date':pd.to_datetime([r['fundingTime'] for r in payments],unit='ms',utc=True).floor('h'),
                          'open':[float(r['fundingRate']) for r in payments]})
    if (funds.date.duplicated().any() or not funds.date.is_monotonic_increasing or
            len(funds)==0 or not np.isfinite(funds.open).all()):
        raise ValueError('Missing or invalid funding history for '+sym)
    funds[['high','low','close','volume']]=0.
    current = {'1m-futures':minutes,'1h-futures':hr,'1h-mark':raw_marks,'1h-funding_rate':funds}
    hashes={}
    for kind,frame in current.items():
        name = f'{stem}-{kind}.feather'
        if kind!='1m-futures':
            prefix=pd.read_feather(PREVIOUS/'futures'/name)
            prefix=prefix[prefix.date.ge(START-pd.Timedelta(days=33)) & prefix.date.lt(START)]
            frame=pd.concat([prefix,frame],ignore_index=True)
        path=target_data/name
        frame[COLUMNS].to_feather(path)
        hashes[name]=digest(path)
    raw = target/'funding'/f'{stem}.json'
    save_json(raw,payments)
    return dict(pair=pair,files=hashes,funding_file=digest(raw),minutes=len(minutes),funding=len(funds))


def prepare(end):
    if end.tzinfo is None or end != end.floor('min') or end<=START:
        raise ValueError('Use an exact closed UTC minute boundary')
    target=directory(end)
    path=target/'manifest.json'
    if path.exists():
        old=read_json(path)
        if old['start']!=START.isoformat() or old['end']!=end.isoformat() or old['pairs']!=PAIRS:
            raise ValueError('Snapshot identity changed')
        for item in old['records']:
            if any(digest(target/'data'/'futures'/f)!=sha for f,sha in item['files'].items()):
                raise ValueError('Corrupt market snapshot')
            stem=item['pair'].replace('/','_').replace(':','_')
            if digest(target/'funding'/(stem+'.json'))!=item['funding_file']:
                raise ValueError('Corrupt funding snapshot')
        return old
    exchange_time=pd.to_datetime(api('time',{})['serverTime'],unit='ms',utc=True)
    if end > exchange_time.floor('min'):
        raise ValueError('The requested minute has not closed on Binance')
    with patch.object(archives,'BASE',DAILY),ThreadPoolExecutor(max_workers=7) as workers:
        records=[]
        for item in workers.map(partial(prepare_pair,end=end),PAIRS):
            records.append(item)
            if len(records)%10==0:
                print('Verified markets',len(records),flush=True)
    doc=dict(start=START.isoformat(),end=end.isoformat(),exchange_time=exchange_time.isoformat(),
             pairs=PAIRS,records=records,minute_archive=DAILY,rest_api=PUBLIC)
    save_json(path,doc)
    return doc


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('end')
    args=parser.parse_args()
    prepare(pd.Timestamp(args.end))
