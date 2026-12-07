"""Move the same contingent market entry one minute later in the native matcher."""
import argparse
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from freqtrade.persistence import LocalTrade

from quarter_wallet import QuarterCapacity
from wallet import HERE, RESULTS, WORK, PROJECT, START, END, native, SharedCapacity, digest, read_json, sleeve


class OneMinuteDelay:
    def _time_pair_generator_det(self, current_time, pairs):
        self.waiting = {}
        for now, first, detail, index in self._time_generator_det(current_time, current_time + self.timeframe_td):
            opened = [t.pair for t in LocalTrade.bt_trades_open]
            inspect = pairs if first else list(self.waiting) if index == 1 else []
            if not first and not opened and not inspect:
                break
            for pair in dict.fromkeys(opened + list(inspect)):
                yield now, first, detail, index, pair

    def time_pair_generator(self, start_date, end_date, pairs, data):
        for now, pair, row, last, direction in super().time_pair_generator(start_date, end_date, pairs, data):
            offset = int(now.timestamp()) % self.timeframe_secs
            if offset == 0 and direction:
                self.waiting[pair] = direction
            direction = self.waiting.get(pair) if offset == 60 else None
            yield now, pair, row, last, direction


class DelayHourly(OneMinuteDelay, SharedCapacity):
    pass


class DelayQuarter(OneMinuteDelay, QuarterCapacity):
    pass


def run(quarter):
    cfg, _, _, _ = native.setup('evaluation','four','quality',5)
    a, b = pd.to_datetime([START, '2026-01-01' if quarter else END], utc=True)
    variant = 'quarter' if quarter else 'basis'
    rule = HERE/'basis_selection.json'
    cfg.update(strategy='DelayedQuarter' if quarter else 'DelayedBasis', strategy_path=str(HERE), basis_selection=str(rule))
    files = [Path(__file__), rule, HERE/'DelayedBasis.py', HERE/'BasisOnly.py', HERE/'basis.py', HERE/'RecoveryOnly.py']
    if quarter:
        cfg.update(timeframe='15m', mark_quarter_path=str(WORK/'mark15'))
        files += [HERE/'QuarterOnly.py', HERE/'quarter.py', HERE/'quarter_wallet.py', WORK/'mark15/manifest.json']
    sig = {p.name:digest(p) for p in files}
    key = RESULTS/f'{variant}_5bp_{b:%Y%m%d}_delay60.json'
    with patch.multiple(native, setup=lambda *args:(cfg,None,a,b), receipt=lambda *args:key, CACHE=WORK,
                        signature=lambda:sig, CapacityReplay=DelayQuarter if quarter else DelayHourly, sleeve=sleeve):
        native.run('evaluation', 'four', 'v2', 5)
    rec = read_json(key)
    df = pd.read_parquet(PROJECT / rec['directory'] / 'trades.parquet')
    times = pd.DatetimeIndex(df.open_date).as_unit('s').asi8
    if not len(times) or not ((times % (900 if quarter else 3600)) == 60).all():
        raise ValueError('All delayed fills must be at the first real quote one minute later')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=('basis','quarter'))
    run(parser.parse_args().variant == 'quarter')
