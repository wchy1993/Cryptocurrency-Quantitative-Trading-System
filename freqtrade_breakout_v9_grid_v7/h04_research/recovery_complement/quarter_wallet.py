"""Fund the registered 15m strategy with the original 1m native order matcher."""
import argparse
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from wallet import HERE, RESULTS, WORK, PROJECT, START, END, native, SharedCapacity, digest, read_json, sleeve


class QuarterMinutes:
    def get_detail_data(self, pair, row):
        times, prices = self.strategy.minutes.arrays(pair)
        first = int(row[0].timestamp())
        i = times.searchsorted(first)
        if not np.array_equal(times[i:i + 15], np.arange(first, first + 900, 60)):
            raise ValueError(f'Incomplete 1m execution interval {pair} {row[0]}')
        return [[row[0] + timedelta(minutes=j), *ohlc, *row[5:]]
                for j, ohlc in enumerate(prices[i:i + 15, :4].tolist())]


class QuarterDetail(QuarterMinutes, native.DetailReplay):
    pass


class QuarterCapacity(QuarterMinutes, SharedCapacity):
    pass


def evaluate(bps, quiet, end):
    a, b = pd.to_datetime([START, end], utc=True)
    cfg, _, _, _ = native.setup('evaluation', 'four', 'quality', bps)
    rule = HERE / 'basis_selection.json'
    assert (read_json(rule)['threshold'], read_json(rule)['hours']) == (.003, 3)
    mark_dir = WORK / 'mark15'
    cfg.update(strategy='QuarterOnly', strategy_path=str(HERE), timeframe='15m',
               basis_selection=str(rule), mark_quarter_path=str(mark_dir))
    files = [rule, mark_dir / 'manifest.json', Path(__file__)] + [
        HERE / f for f in ('quarter.py', 'QuarterOnly.py', 'quarter_plan.json', 'BasisOnly.py', 'basis.py',
                           'quiet.py', 'RecoveryOnly.py')]
    if quiet:
        calendar = WORK / f'quiet_{bps}bp.parquet'
        cfg['recovery_quiet_hours'] = str(calendar)
        files.append(calendar)
    signature = {p.name:digest(p) for p in files}
    key = RESULTS / f"quarter_{bps}bp_{b:%Y%m%d}{'_quiet' if quiet else ''}.json"
    with patch.multiple(native, setup=lambda *args:(cfg, None, a, b), receipt=lambda *args:key, CACHE=WORK,
                        signature=lambda:signature, DetailReplay=QuarterDetail, CapacityReplay=QuarterCapacity, sleeve=sleeve):
        native.run('evaluation', 'four', 'v2', bps)
    rec = read_json(key)
    trades = pd.read_parquet(PROJECT / rec['directory'] / 'trades.parquet')
    if not len(trades) or trades.is_open.any() or not trades.enter_tag.str.startswith('recovery_').all():
        raise ValueError('Missing or foreign trades in the fourth wallet')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bps', type=int, choices=(0, 5))
    p.add_argument('--quiet', action='store_true')
    p.add_argument('--end', choices=('2026-01-01', END), default=END)
    args = p.parse_args()
    evaluate(args.bps, args.quiet, args.end)
