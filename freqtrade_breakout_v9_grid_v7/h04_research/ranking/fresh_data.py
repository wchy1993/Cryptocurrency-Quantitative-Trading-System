"""Prepare genuinely new December USD-M candles outside the three-year store."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
import threading
import time
import zipfile

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mapped_minutes import WORK
from prepare import OHLCV, PACKAGE, STORE, build_batch, digest, filename, read_json, save_json

FRESH = WORK / 'december'
START = pd.Timestamp('2026-12-01', tz='UTC')
END = pd.Timestamp('2026-12-04', tz='UTC')
THREAD = threading.local()
BASE = 'https://data.binance.vision/data/futures/um/daily/'


def get(url, **params):
    if not hasattr(THREAD, 'session'):
        THREAD.session = requests.Session()
    for attempt in range(4):
        try:
            r = THREAD.session.get(url, params=params or None, timeout=25)
            r.raise_for_status()
            return r
        except requests.RequestException as error:
            if attempt == 3 or (error.response is not None and error.response.status_code == 404):
                raise
            time.sleep(1 + attempt)


def archives(pair):
    symbol = pair.split('/')[0] + 'USDT'
    root = FRESH / 'public'
    keys = []
    for day in pd.date_range(START, END, inclusive='left'):
        for kind, tf in [('klines', '1m'), ('markPriceKlines', '1h')]:
            key = f'{kind}/{symbol}/{tf}/{symbol}-{tf}-{day:%Y-%m-%d}.zip'
            dest = root / key
            checksum = dest.with_suffix('.zip.CHECKSUM')
            rest = dest.with_suffix('.rest.json')
            if rest.is_file():
                keys.append(rest)
                continue
            if not (
                dest.is_file() and checksum.is_file() and digest(dest) == checksum.read_text().split()[0]
            ):
                try:
                    raw = get(BASE + key).content
                    expected = get(BASE + key + '.CHECKSUM').text
                except requests.HTTPError as error:
                    if error.response.status_code != 404:
                        raise
                    begin = int(day.timestamp() * 1000)
                    rows = get(
                        'https://fapi.binance.com/fapi/v1/' + kind,
                        symbol=symbol,
                        interval=tf,
                        startTime=begin,
                        endTime=begin + 86400000 - 1,
                        limit=1500,
                    ).json()
                    if not isinstance(rows, list) or len(rows) != (1440 if tf == '1m' else 24):
                        raise ValueError(f'Incomplete official REST fallback for {key}')
                    save_json(rest, rows)
                    keys.append(rest)
                    continue
                if sha256(raw).hexdigest() != expected.split()[0]:
                    raise ValueError(f'Daily checksum mismatch for {key}')
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(raw)
                checksum.write_text(expected, encoding='ascii')
            keys.append(dest)
    funding = root / 'funding' / f'{symbol}.json'
    if not funding.is_file():
        values = get(
            'https://fapi.binance.com/fapi/v1/fundingRate',
            symbol=symbol,
            limit=1000,
            startTime=int((START - pd.Timedelta(days=1)).timestamp() * 1000),
            endTime=int(END.timestamp() * 1000) - 1,
        ).json()
        if not isinstance(values, list) or not values or any(v['symbol'] != symbol for v in values):
            raise ValueError(f'Unexpected funding response for {symbol}')
        save_json(funding, values)
    return keys, funding


def bars(paths, step):
    frames = []
    for path in sorted(paths):
        if path.suffix == '.json':
            f = pd.DataFrame(read_json(path)).iloc[:, :6].astype(float)
        else:
            with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as stream:
                f = pd.read_csv(stream, usecols=range(6))
        f.columns = OHLCV
        f['date'] = pd.to_datetime(f.date.astype('int64'), unit='ms', utc=True)
        frames.append(f)
    result = pd.concat(frames, ignore_index=True)
    want = pd.date_range(START, END, freq=step, inclusive='left').as_unit('ns')
    if not pd.DatetimeIndex(result.date).as_unit('ns').equals(want):
        raise ValueError(f'Incomplete fresh candle series {paths[0]}')
    return result


def aggregate(minute, rule):
    candles = minute.set_index('date')
    quote = dict(open='first', high='max', low='min', close='last')
    all_bars = candles.resample(rule).agg(dict(**quote, volume='sum'))
    # An empty opening minute carries the preceding price. Binance's higher
    # timeframe opens at the first actual trade within a nonempty interval.
    traded = candles[candles.volume > 0].resample(rule).agg(quote)
    all_bars[list(quote)] = traded.reindex(all_bars.index).fillna(all_bars[list(quote)])
    return all_bars.reset_index()


def stage():
    pairs = list(read_json(STORE / 'binance_contracts.json'))
    with ThreadPoolExecutor(max_workers=8) as pool:
        fetched = list(pool.map(archives, pairs))
    signatures = {}
    target = FRESH / 'data' / 'futures'
    target.mkdir(parents=True, exist_ok=True)
    for pair, (paths, funding) in zip(pairs, fetched):
        for path in [*paths, funding]:
            signatures[path.relative_to(FRESH).as_posix()] = digest(path)
        stem = pair.replace('/', '_').replace(':', '_')
        m = bars([p for p in paths if p.parent.name == '1m'], 'min')
        marks = bars([p for p in paths if p.parent.name == '1h'], 'h')
        rates = pd.DataFrame(read_json(funding))
        ff = pd.DataFrame(
            dict(
                date=pd.to_datetime(rates.fundingTime, unit='ms', utc=True).dt.floor('h'),
                open=rates.fundingRate.astype(float),
            )
        )
        ff[['high', 'low', 'close', 'volume']] = 0.0
        if ff.date.duplicated().any() or ff.date.max() < END - pd.Timedelta(hours=12):
            raise ValueError(f'Funding coverage for {pair}')
        for suffix, added in [
            ('1h-futures', aggregate(m, 'h')),
            ('15m-futures', aggregate(m, '15min')),
            ('1h-mark', marks),
            ('1h-funding_rate', ff),
            ('1m-futures', m),
        ]:
            name = f'{stem}-{suffix}.feather'
            old = pd.read_feather(STORE / 'data' / 'futures' / name, columns=OHLCV)
            if suffix == '1h-funding_rate':
                overlap = old.merge(ff[ff.date < START], on='date', suffixes=('_old', '_new'))
                if overlap.empty or not np.allclose(
                    overlap.open_old, overlap.open_new, atol=1e-10, rtol=1e-7
                ):
                    raise ValueError(f'Funding overlap changed for {pair}')
            if suffix == '1m-futures':
                old = old[old.date >= START - pd.Timedelta(days=14)]
            all_rows = pd.concat((old, added[added.date >= START]), ignore_index=True)
            if not all_rows.date.is_monotonic_increasing or all_rows.date.duplicated().any():
                raise ValueError(f'Duplicate or nonmonotone {name}')
            all_rows.to_feather(target / name)
            signatures['data/futures/' + name] = digest(target / name)
            if suffix == '1m-futures':
                cache = FRESH / 'minutes' / stem
                cache.mkdir(parents=True, exist_ok=True)
                np.save(cache / 'time.npy', pd.DatetimeIndex(all_rows.date).as_unit('s').asi8)
                np.save(cache / 'ohlcv.npy', np.ascontiguousarray(all_rows[OHLCV[1:]].to_numpy(dtype=float)))
    zipped = sum(p.suffix == '.zip' for paths, _ in fetched for p in paths)
    save_json(
        FRESH / 'sources.json',
        dict(
            start=str(START),
            end_exclusive=str(END),
            archive_count=zipped,
            rest_candle_responses=6 * len(pairs) - zipped,
            funding_responses=len(pairs),
            minutes_per_contract=4320,
            files=signatures,
        ),
    )
    print('Verified December sources', len(signatures), flush=True)


def features():
    source = read_json(FRESH / 'sources.json')
    hourly, quarters = {}, {}
    for pair in read_json(STORE / 'binance_contracts.json'):
        for tf, frames in [('1h', hourly), ('15m', quarters)]:
            name = filename(pair, tf)
            path = FRESH / 'data' / 'futures' / name
            if digest(path) != source['files']['data/futures/' + name]:
                raise ValueError(f'Changed fresh input {name}')
            frames[pair] = pd.read_feather(path, columns=OHLCV)
    batches = build_batch(
        hourly,
        quarters,
        read_json(PACKAGE / 'continuation' / 'universe.json'),
        read_json(PACKAGE / 'continuation' / 'profile.json'),
        END,
    )
    hashes = {}
    folder = FRESH / 'features'
    folder.mkdir(exist_ok=True)
    for pair, frame in batches.items():
        name = pair.replace('/', '_').replace(':', '_') + '.feather'
        old = pd.read_feather(STORE / 'features' / name).tail(96).set_index('date')
        check = frame.set_index('date').loc[old.index, old.columns]
        pd.testing.assert_frame_equal(old, check, check_exact=False, rtol=1e-8, atol=1e-10)
        frame = frame.tail(24 * 90).reset_index(drop=True)
        frame.attrs.clear()
        frame.to_feather(folder / name)
        hashes[name] = digest(folder / name)
    save_json(
        FRESH / 'manifest.json',
        dict(
            features=hashes,
            sources_sha256=digest(FRESH / 'sources.json'),
            aggregate_check_sha256=digest(FRESH / 'aggregates_check.json'),
            frozen_prefix_sha256=digest(STORE / 'shared_inputs.json'),
            prefix_rows=96 * len(hashes),
        ),
    )
    print('Fresh feature prefix verified', len(hashes), flush=True)


def check_aggregates():
    def check(pair):
        counts = []
        for tf in ('1h', '15m'):
            symbol = pair.split('/')[0] + 'USDT'
            location = FRESH / 'public' / 'intervals' / f'{symbol}_{tf}.json'
            if not location.exists():
                direct = get(
                    'https://fapi.binance.com/fapi/v1/klines',
                    symbol=symbol,
                    interval=tf,
                    limit=1000,
                    startTime=int(START.timestamp() * 1000),
                    endTime=int(END.timestamp() * 1000) - 1,
                ).json()
                save_json(location, direct)
            direct = read_json(location)
            expected = pd.DataFrame(direct).iloc[:, :6].astype(float)
            expected.columns = OHLCV
            local = pd.read_feather(FRESH / 'data' / 'futures' / filename(pair, tf), columns=OHLCV)
            local = local.loc[local.date >= START]
            np.testing.assert_array_equal(
                pd.DatetimeIndex(local.date).as_unit('ms').asi8, expected.date.to_numpy('int64')
            )
            np.testing.assert_allclose(local[OHLCV[1:]], expected[OHLCV[1:]], rtol=1e-7, atol=1e-8)
            counts.append(len(local))
        return counts

    with ThreadPoolExecutor(max_workers=5) as pool:
        counts = np.sum(list(pool.map(check, read_json(STORE / 'binance_contracts.json'))), axis=0)
    result = dict(
        hourly_bars=int(counts[0]),
        quarter_bars=int(counts[1]),
        pairs=50,
        source='Binance USD-M klines',
        raw_hashes={p.name: digest(p) for p in sorted((FRESH / 'public' / 'intervals').glob('*.json'))},
    )
    save_json(FRESH / 'aggregates_check.json', result)
    print('Verified native interval bars', int(counts.sum()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('step', choices=('stage', 'check', 'features'))
    {'stage': stage, 'check': check_aggregates, 'features': features}[cli.parse_args().step]()
