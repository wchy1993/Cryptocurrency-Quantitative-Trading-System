"""Publish only the released Pullback V2 signals into its own funded native account."""
from functools import lru_cache

import numpy as np
import pandas as pd

from H04RankingResearch import H04RankingResearch


@lru_cache(maxsize=4)
def daily_ranks(path):
    return pd.read_parquet(path)


class LongOnly(H04RankingResearch):
    def populate_indicators(self, dataframe, metadata):
        return dataframe

    def populate_entry_trend(self, dataframe, metadata):
        pair = metadata['pair']
        dates = pd.DatetimeIndex(dataframe.date)
        local = self._box_features(pair).reindex(dates)
        active = local.fb_long.eq(True).to_numpy()
        decisions = dates + pd.Timedelta(hours=1)
        if self.config.get('pullback_top_n'):
            ranks = daily_ranks(self.config['pullback_daily_ranks'])[pair]
            active = active & ranks.reindex(decisions.floor('D')).le(self.config['pullback_top_n']).to_numpy()
        frame = dataframe.copy()
        frame['enter_short'] = 0
        frame['enter_long'] = active.astype(int)
        frame['enter_tag'] = None
        frame.loc[active,'enter_tag'] = 'grid_box_long'
        seconds = decisions.as_unit('s').asi8
        scores = local.fb_score_long.to_numpy()
        for i in np.flatnonzero(active):
            self.box_candidates.setdefault(int(seconds[i]),{})[pair] = (float(scores[i]),1)
        return frame

    def populate_exit_trend(self, dataframe, metadata):
        dataframe['exit_long'] = 0
        dataframe['exit_short'] = 0
        return dataframe

    def _rotation_watch(self, pair, current_time):
        return False

    def priority_target(self, current_time):
        return None
