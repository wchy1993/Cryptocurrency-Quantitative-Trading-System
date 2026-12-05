"""Pinned original markets and verified Binance USD-M archives for ten additional contracts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
import hashlib
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import zipfile

import ccxt
import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path[:0] = [str(RESEARCH / 'rotation_audit'), str(RESEARCH / 'ranking'), str(RESEARCH)]
from archives import SUFFIXES, archive_key, fetch
from mapped_minutes import MappedMinutes, prepare_cache
from prepare import PACKAGE, STORE, digest, read_json, save_json

WORK = STORE / 'rotation_pools'
DATA = WORK / 'data'
PROTOCOL = read_json(HERE / 'protocol.json')
BASE = read_json(PACKAGE / 'frozen_backtest_reference.json')
REFERENCE = BASE['exchange']['pair_whitelist']
EXTRA = [s + '/USDT:USDT' for s in PROTOCOL['extra_symbols']]
START = pd.Timestamp('2023-10-03', tz='UTC')
END = pd.Timestamp('2026-12-01', tz='UTC')
OHLCV = ['date','open','high','low','close','volume']
SUFFIX = ['1m-futures','1h-futures','1h-mark','1h-funding_rate']
ALL = REFERENCE + EXTRA
POOLS = {f'p{n}': ALL[:n] for n in (30,40,50,60)}
POOLS['mix30'] = sorted(ALL, key=lambda p: hashlib.sha256(('rotation-pools-v1|' + p).encode()).hexdigest())[:30]


def stem(pair):
    return pair.replace('/', '_').replace(':', '_')


class PoolMinutes(MappedMinutes):
    def __init__(self):
        super().__init__(prepare_cache())
        self.extra = MappedMinutes(WORK/'extra_minutes')

    def arrays(self, pair):
        return self.extra.arrays(pair) if pair in EXTRA else super().arrays(pair)


def attach_original():
    target = DATA/'futures'
    target.mkdir(parents=True, exist_ok=True)
    for source in (STORE/'data'/'futures').glob('*.feather'):
        dest = target/source.name
        if not dest.exists():
            os.link(source, dest)
        if not source.samefile(dest):
            raise ValueError(f'Original candle file differs at {dest}')


def contract_snapshot():
    path = WORK/'markets.json'
    if path.exists():
        return read_json(path)
    response = requests.get('https://fapi.binance.com/fapi/v1/exchangeInfo', timeout=25)
    response.raise_for_status()
    client = ccxt.binance()
    markets = read_json(STORE/'binance_contracts.json')
    for raw in response.json()['symbols']:
        if raw['symbol'] in {p.split('/')[0] + 'USDT' for p in EXTRA} and raw['contractType'] == 'PERPETUAL':
            market = client.parse_market(raw)
            markets[market['symbol']] = market
    if set(markets) != set(ALL) or any(not markets[p]['linear'] or markets[p]['contractSize'] != 1 for p in EXTRA):
        raise ValueError('The public metadata does not cover all ten linear contracts')
    save_json(path, markets)
    return markets


def read_month(path, suffix):
    with zipfile.ZipFile(path) as z:
        with z.open(z.namelist()[0]) as stream:
            if suffix == '1h-funding_rate':
                raw = pd.read_csv(stream, usecols=['calc_time','last_funding_rate'])
                data = pd.DataFrame({'date':pd.to_datetime(raw.calc_time, unit='ms', utc=True).dt.floor('h'),
                                     'open':raw.last_funding_rate.astype(float)})
                data[['high','low','close','volume']] = 0.
            else:
                data = pd.read_csv(stream, usecols=range(6))
                data.columns = OHLCV
                data['date'] = pd.to_datetime(data.date, unit='ms', utc=True)
    return data[OHLCV]


def prepare_extra():
    attach_original()
    markets = contract_snapshot()
    archives = WORK/'archives'
    schedule = {}
    for pair in EXTRA:
        onboard = pd.Timestamp(int(markets[pair]['info']['onboardDate']), unit='ms', tz='UTC')
        first = max(START, onboard)
        months = pd.period_range(first.strftime('%Y-%m'), (END-pd.Timedelta(days=1)).strftime('%Y-%m'), freq='M')
        for suffix in SUFFIX:
            schedule[pair,suffix] = [archive_key(pair, suffix, str(m)) for m in months]
    keys = [k for ks in schedule.values() for k in ks]
    with ThreadPoolExecutor(max_workers=12) as pool:
        for n,_ in enumerate(pool.map(partial(fetch,archives),keys),1):
            if n % 160 == 0 or n == len(keys):
                print(f'Verified archives {n}/{len(keys)}',flush=True)
    inventory = {}
    for pair in EXTRA:
        for suffix in SUFFIX:
            name = stem(pair) + '-' + suffix + '.feather'
            dest = DATA/'futures'/name
            if not dest.exists():
                parts = [read_month(archives/k, suffix) for k in schedule[pair,suffix]]
                frame = pd.concat(parts,ignore_index=True)
                frame = frame[frame.date.between(START, END, inclusive='left')].reset_index(drop=True)
                if frame.empty or frame.date.duplicated().any() or not frame.date.is_monotonic_increasing:
                    raise ValueError(f'Empty or disordered archive {name}')
                if frame.date.iloc[-1] < END-pd.Timedelta(hours=12) or not np.isfinite(frame[OHLCV[1:]]).all().all():
                    raise ValueError(f'Incomplete archive {name}')
                with TemporaryDirectory(dir=WORK) as temp:
                    out = Path(temp)/name
                    frame.to_feather(out)
                    out.replace(dest)
            dates = pd.read_feather(dest,columns=['date']).date
            inventory[name] = dict(sha256=digest(dest),rows=len(dates),first=str(dates.iloc[0]),last=str(dates.iloc[-1]))
            if suffix == '1m-futures':
                directory = WORK/'extra_minutes'/stem(pair)
                if not directory.exists():
                    directory.parent.mkdir(parents=True,exist_ok=True)
                    with TemporaryDirectory(dir=directory.parent) as temp:
                        bundle = Path(temp)/'minutes'
                        bundle.mkdir()
                        candles = pd.read_feather(dest)
                        np.save(bundle/'time.npy',pd.DatetimeIndex(candles.date).as_unit('s').asi8)
                        np.save(bundle/'ohlcv.npy',np.ascontiguousarray(candles[OHLCV[1:]].to_numpy(dtype=float)))
                        bundle.rename(directory)
                inventory[name]['missing_minutes_inside_lifetime'] = int((dates.diff()/pd.Timedelta(minutes=1)-1).sum())
        print('Prepared',pair,flush=True)
    save_json(WORK/'manifest.json',dict(original=digest(STORE/'shared_inputs.json'),market_sha256=digest(WORK/'markets.json'),
                                         archives=len(keys),files=inventory))
    save_json(HERE/'results'/'pools.json',POOLS)


if __name__ == '__main__':
    prepare_extra()
