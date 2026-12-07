"""Run the published Recovery sleeve on its own native wallet and order callbacks."""
import numpy as np
import pandas as pd

from H04RankingResearch import H04RankingResearch
from quiet import QuietClock


class RecoveryOnly(H04RankingResearch):
    def bot_start(self, **kwargs):
        super().bot_start(**kwargs)
        path = self.config.get('recovery_quiet_hours')
        self.quiet_clock = QuietClock(pd.read_parquet(path)) if path else None

    def populate_indicators(self, dataframe, metadata):
        # Recovery builds its own causal market panel in _recovery_features.
        return dataframe

    def populate_entry_trend(self, dataframe, metadata):
        pair = metadata['pair']
        dates = pd.DatetimeIndex(dataframe.date)
        local = self._recovery_features(pair).reindex(dates)
        frame = dataframe.copy()
        frame['enter_tag'] = None
        for side, label in ((1, 'long'), (-1, 'short')):
            eligible = local['fb_' + label].eq(True).to_numpy()
            if self.quiet_clock is not None:
                eligible = eligible & self.quiet_clock.allowed(dates.as_unit('s').asi8 + 3600)
            frame['enter_' + label] = eligible.astype(int)
            frame.loc[eligible, 'enter_tag'] = 'recovery_' + label
            for i in np.flatnonzero(eligible):
                stamp = int(dates[i].timestamp()) + 3600
                self.recovery_candidates.setdefault(stamp, {})[pair] = (float(local['fb_score_' + label].iloc[i]), side)
        return frame

    def populate_exit_trend(self, dataframe, metadata):
        dataframe['exit_long'] = 0
        dataframe['exit_short'] = 0
        return dataframe

    def _rotation_watch(self, pair, current_time):
        return False

    def priority_target(self, current_time):
        return None

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        if self.quiet_clock is not None and self.quiet_clock.positions_before(int(current_time.timestamp())):
            return 'yield_to_primary'
        return super().custom_exit(pair, trade, current_time, current_rate, current_profit, **kwargs)
