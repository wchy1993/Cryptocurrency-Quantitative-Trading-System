"""Verify the archived raw files and every row of the minute tape used by the matcher."""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc

from funded import HERE, RESULTS, STORE, digest, read_json, save_json


def verify():
    manifest = read_json(STORE/'shared_inputs.json')
    minutes = STORE/'ranking/minutes'/digest(STORE/'shared_inputs.json')
    pair_rows = {}
    for name, expected in manifest['files'].items():
        path = STORE/name
        if digest(path) != expected:
            raise ValueError(f'Source fingerprint changed: {name}')
        if not name.endswith('-1m-futures.feather'):
            continue
        pair = path.name.removesuffix('-1m-futures.feather')
        stamps = np.load(minutes/pair/'time.npy',mmap_mode='r')
        bars = np.load(minutes/pair/'ohlcv.npy',mmap_mode='r')
        current = 0
        with pa.memory_map(str(path),'r') as source:
            arrow = ipc.open_file(source)
            for idx in range(arrow.num_record_batches):
                chunk = arrow.get_batch(idx)
                dates = pd.DatetimeIndex(chunk.column('date').to_pandas()).as_unit('s').asi8
                stop = current+len(dates)
                np.testing.assert_array_equal(dates,stamps[current:stop])
                for column, field in enumerate(('open','high','low','close','volume')):
                    np.testing.assert_array_equal(chunk.column(field).to_numpy(),bars[current:stop,column])
                current = stop
        if len(stamps) != current or len(bars) != current:
            raise ValueError(f'Unexpected extra cached minutes: {pair}')
        pair_rows[pair] = current
    expected_ranks = read_json(HERE.parent/'rotation_pools/turnover/results/reserve_daily_membership.json')['files_by_size']['30']['sha256']
    if digest(STORE/'pullback_long/published50_prior_day_turnover.parquet') != expected_ranks:
        raise ValueError('Daily turnover ranks differ from source receipt')
    output = dict(input_files_checked=len(manifest['files']), pairs=len(pair_rows), minute_rows=sum(pair_rows.values()),
                  per_pair_minute_rows=pair_rows, manifest=digest(STORE/'shared_inputs.json'), turnover_rank_sha256=expected_ranks)
    save_json(RESULTS/'market_data_checks.json',output)
    print({k:v for k,v in output.items() if k!='per_pair_minute_rows'})


if __name__ == '__main__':
    verify()

