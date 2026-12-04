"""Pin the reconstructed control and verify the causal, shared input book."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prepare import PACKAGE, ROOT, STORE, digest, read_json, save_json
from h04_priority_four.continuation.data import OHLCV, build_batch, filename


def check_prefix(pairs):
    cutoff = pd.Timestamp('2024-02-01', tz='UTC')
    hourly, quarters = {}, {}
    for pair in pairs:
        for frequency, target in [('1h', hourly), ('15m', quarters)]:
            raw = pd.read_feather(STORE/'data'/'futures'/filename(pair, frequency), columns=OHLCV)
            target[pair] = raw[raw.date < cutoff].reset_index(drop=True)
    partial = build_batch(hourly, quarters, read_json(PACKAGE/'continuation'/'universe.json'),
                          read_json(PACKAGE/'continuation'/'profile.json'), cutoff)
    count = 0
    for pair, short in partial.items():
        name = filename(pair, '1h').replace('-1h-futures', '')
        full = pd.read_feather(STORE/'features'/name)
        last = short.tail(48).set_index('date')
        expected = full.set_index('date').loc[last.index, last.columns]
        pd.testing.assert_frame_equal(last, expected, check_exact=False, atol=1e-10, rtol=1e-9)
        count += len(last)
    return dict(asof=str(cutoff), pairs=len(partial), checked_rows=count)


def inputs():
    meta = read_json(STORE/'inputs.json')
    files = sorted((STORE/'data'/'futures').glob('*.feather')) + sorted((STORE/'features').glob('*.feather'))
    if len(files) != 6*meta['pairs']:
        raise ValueError('Incomplete shared input manifest')
    records = {f.relative_to(STORE).as_posix():digest(f) for f in files}
    for pair, stats in meta['coverage'].items():
        for suffix in ('1m-futures','1h-mark','1h-funding_rate'):
            name = pair.replace('/', '_').replace(':', '_') + '-' + suffix + '.feather'
            if records['data/futures/'+name] != stats[suffix][-1]:
                raise ValueError(f'Source changed since preparation: {name}')
    result = dict(files=records, contracts=digest(STORE/'binance_contracts.json'),
                  coverage=digest(STORE/'inputs.json'), prefix_check=check_prefix(list(meta['coverage'])))
    path = STORE/'shared_inputs.json'
    if path.exists() and read_json(path) != result:
        raise ValueError('Shared inputs differ from their existing snapshot')
    save_json(path, result)
    print(f"Pinned {len(records)} files; compared {result['prefix_check']}")


def control():
    root = STORE/'runs'/'baseline'
    native = read_json(root/'summary.json')
    detail = read_json(root/'audit.json')
    if native['timerange'] != '20231201-20261201' or native['model_sha256'] is not None:
        raise ValueError('Expected unassisted continuous three-year control')
    if not np.isclose(detail['full']['end_equity'], native['final']) or native['trades'] != detail['full']['trades']:
        raise ValueError('Native wallet and order audit must agree')
    result = dict(release='a42ce2828c591af5333a871fa4d7e1f44b09d01f', timerange=native['timerange'],
                  shared_inputs=digest(STORE/'shared_inputs.json'),
                  economic_profile=digest(PACKAGE/'frozen_backtest_reference.json'),
                  sealed_package=digest(PACKAGE/'MANIFEST.json'),
                  files={name:digest(root/name) for name in ('summary.json','audit.json','trades.parquet',
                         'wallet.parquet','hourly_equity.parquet','config.json')},
                  code={name:digest(ROOT/'h04_research'/name) for name in
                        ('run.py','replay.py','state_index.py','prepare.py','archives.py','audit.py','H04Rebuilt.py')})
    path = root/'frozen.json'
    if path.is_file():
        if read_json(path) != result:
            raise ValueError('Existing control fingerprint differs')
    else:
        with path.open('x', encoding='utf-8') as stream:
            stream.write(json.dumps(result, indent=2) + '\n')
    published = Path(__file__).resolve().parent/'results'/'baseline.json'
    portable = dict(frozen_sha256=digest(path), snapshot=result, native=native, audit=detail)
    if published.is_file() and read_json(published) != portable:
        raise ValueError('Published baseline differs from this control')
    save_json(published, portable)
    print('Frozen baseline SHA256', digest(path))
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('operation', choices=('inputs','control'))
    if cli.parse_args().operation == 'inputs':
        inputs()
    else:
        control()
