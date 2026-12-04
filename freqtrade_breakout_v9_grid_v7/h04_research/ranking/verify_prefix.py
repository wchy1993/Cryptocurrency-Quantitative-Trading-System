"""Check the historical model inputs against feature books built before each cutoff."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from continuation_rank import feature_matrix
from prepare import OHLCV, PACKAGE, ROOT, STORE, build_batch, digest, filename, read_json, save_json

FLAGS = ['date', 'family', 'age', 'member']
VALUES = ['entry_score', 'entry_stop_distance', 'strength_rank', 'eff12', 'path_efficiency', 'close_position',
          'roc24', 'close', 'atr', 'slope4', 'volume_ratio', 'quote24']


def verify_cutoff(cutoff, pairs, universe, profile):
    hourly, quarters = {}, {}
    for pair in pairs:
        for tf, interval, book in [('1h', '1h', hourly), ('15m', '15min', quarters)]:
            raw = pd.read_feather(STORE / 'data' / 'futures' / filename(pair, tf), columns=OHLCV)
            # Physically exclude every bar that would still be open at the cutoff.
            book[pair] = raw.loc[raw.date + pd.Timedelta(interval) <= cutoff].copy()
    fresh = build_batch(hourly, quarters, universe, profile, cutoff)
    rows, eligible = 0, 0
    for pair in pairs:
        stem = pair.replace('/', '_').replace(':', '_')
        book = pd.read_feather(STORE / 'features' / (stem + '.feather'), columns=FLAGS + VALUES)
        historical = book.loc[book.date + pd.Timedelta(hours=1) <= cutoff].reset_index(drop=True)
        if historical.empty and pair not in fresh:
            continue
        prefix = fresh[pair].reset_index(drop=True)
        pd.testing.assert_frame_equal(prefix[FLAGS], historical[FLAGS], check_exact=True)
        pd.testing.assert_frame_equal(prefix[VALUES], historical[VALUES], check_exact=False, rtol=1e-8, atol=1e-10)
        valid = (prefix.family.abs().eq(2) & prefix.age.ge(1440) & prefix.entry_stop_distance.gt(0)
                 & np.isfinite(prefix.entry_score))
        np.testing.assert_allclose(feature_matrix(prefix.loc[valid]), feature_matrix(historical.loc[valid]),
                                   rtol=1e-6, atol=1e-6, equal_nan=True)
        eligible += int(valid.sum())
        rows += len(prefix)
    print(f'{cutoff:%Y-%m-%d}: {len(fresh)} contracts, {rows:,} hourly rows, {eligible} continuations', flush=True)
    return dict(cutoff=str(cutoff), listed_contracts=len(fresh), hourly_rows=rows, continuation_rows=eligible)


if __name__ == '__main__':
    protocol = read_json(HERE / 'protocol.json')
    universe = read_json(PACKAGE / 'continuation' / 'universe.json')
    profile = read_json(PACKAGE / 'continuation' / 'profile.json')
    pairs = read_json(ROOT / 'config.gui.json')['exchange']['pair_whitelist']
    checks = [verify_cutoff(pd.Timestamp(s, tz='UTC'), pairs, universe, profile) for s in protocol['boundaries']]
    save_json(HERE / 'results' / 'prefix.json',
              dict(checks=checks, flags=FLAGS, raw_inputs=VALUES, source=digest(STORE / 'shared_inputs.json'),
                   note='Each prefix includes earlier prefixes. Counts should not be treated as independent samples.'))
