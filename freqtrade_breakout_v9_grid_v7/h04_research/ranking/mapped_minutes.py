"""Read identical frozen minutes through shared, read-only memory maps."""
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import numpy as np
import pandas as pd

RESEARCH = Path(__file__).resolve().parents[1]
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))
from prepare import STORE, digest, read_json
from replay import MinuteStore

WORK = STORE/'ranking'


def prepare_cache():
    manifest = STORE/'shared_inputs.json'
    cache = WORK/'minutes'/digest(manifest)
    cache.mkdir(parents=True, exist_ok=True)
    files = read_json(manifest)['files']
    for name, sha in files.items():
        if not name.endswith('-1m-futures.feather'):
            continue
        stem = Path(name).name.removesuffix('-1m-futures.feather')
        folder = cache/stem
        if folder.exists():
            continue
        if digest(STORE/name) != sha:
            raise ValueError(f'Frozen minute candles changed for {stem}')
        frame = pd.read_feather(STORE/name)
        times = pd.DatetimeIndex(frame.date).as_unit('s').asi8
        prices = frame[['open','high','low','close','volume']].to_numpy(dtype=float)
        with TemporaryDirectory(dir=cache) as private:
            bundle = Path(private)/'bundle'
            bundle.mkdir()
            np.save(bundle/'time.npy',times)
            np.save(bundle/'ohlcv.npy',np.ascontiguousarray(prices))
            np.testing.assert_array_equal(np.load(bundle/'time.npy',mmap_mode='r'),times)
            np.testing.assert_array_equal(np.load(bundle/'ohlcv.npy',mmap_mode='r'),prices)
            bundle.rename(folder)
    return cache


class MappedMinutes(MinuteStore):
    @lru_cache(maxsize=None)
    def arrays(self,pair):
        folder = self.directory/pair.replace('/','_').replace(':','_')
        return np.load(folder/'time.npy',mmap_mode='r'), np.load(folder/'ohlcv.npy',mmap_mode='r')


if __name__ == '__main__':
    print(prepare_cache(),flush=True)
