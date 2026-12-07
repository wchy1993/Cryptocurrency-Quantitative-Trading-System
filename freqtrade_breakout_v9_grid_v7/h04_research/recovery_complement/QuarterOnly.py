"""Single-slot mark convergence with synchronized quarter-hour observations."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from BasisOnly import BasisOnly
from quarter import features


class QuarterOnly(BasisOnly):
    timeframe = '15m'

    def __init__(self, config):
        from freqtrade.enums import RunMode
        if config.get('runmode') != RunMode.BACKTEST or config.get('timeframe') != '15m':
            raise ValueError('Quarter-hour historical research configuration required')
        historical = dict(config, timeframe='1h')
        super().__init__(historical)
        self.config['timeframe'] = '15m'

    def _entry_signal_clock(self, current_time):
        now = int(current_time.timestamp())
        return now if now % 900 == 0 else None

    def _recovery_features(self, pair):
        if pair not in self.recovery_frames:
            self.recovery_frames[pair] = features(self.data_root, Path(self.config['mark_quarter_path']),
                                                  pair, self.minutes, self.rule['threshold'])
        return self.recovery_frames[pair]

    @lru_cache(maxsize=256)
    def _closed_quarter(self, pair, epoch):
        frame = self._recovery_features(pair)
        stamp = pd.Timestamp(epoch - 900, unit='s', tz='UTC')
        return frame.loc[stamp] if stamp in frame.index else None

    def _recovery_row(self, pair, current_time):
        return self._closed_quarter(pair, int(current_time.timestamp()) // 900 * 900)

    def populate_entry_trend(self, dataframe, metadata):
        pair = metadata['pair']
        dates = pd.DatetimeIndex(dataframe.date)
        local = self._recovery_features(pair).reindex(dates)
        frame = dataframe.copy()
        frame['enter_tag'] = None
        next_opens = dates.as_unit('s').asi8 + 900
        for side, label in ((1, 'long'), (-1, 'short')):
            active = local['fb_' + label].eq(True).to_numpy()
            if self.quiet_clock is not None:
                active = active & self.quiet_clock.allowed(next_opens)
            frame['enter_' + label] = active.astype(int)
            frame.loc[active, 'enter_tag'] = 'recovery_' + label
            scores = local['fb_score_' + label].to_numpy()
            for i in np.flatnonzero(active):
                self.recovery_candidates.setdefault(int(next_opens[i]), {})[pair] = (float(scores[i]), side)
        return frame

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        reason = super().custom_exit(pair, trade, current_time, current_rate, current_profit, **kwargs)
        if reason or current_time <= trade.open_date_utc:
            return reason
        row = self._recovery_row(pair, current_time)
        if row is not None and row.fb_valid:
            side = -1 if trade.is_short else 1
            if side * (row.mark_close - row.close) / row.close <= .0005:
                return 'mark_convergence'
        return None
