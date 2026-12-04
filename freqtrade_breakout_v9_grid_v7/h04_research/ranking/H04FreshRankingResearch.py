from pathlib import Path

import pandas as pd

from H04RankingResearch import H04RankingResearch
from replay import HistoricalStructural


class DecemberStructural(HistoricalStructural):
    def populate_indicators(self, dataframe, metadata):
        stem = metadata['pair'].replace('/', '_').replace(':', '_')
        frame = pd.read_feather(Path(self.config['h04_features']) / f'{stem}.feather')
        return frame.set_index('date').reindex(pd.DatetimeIndex(dataframe.date)).reset_index()


class H04FreshRankingResearch(H04RankingResearch):
    """Same callbacks; read the separately pinned, extended feature book."""

    def __init__(self, config):
        super().__init__(config)
        self._cs08 = DecemberStructural(dict(config), self.minutes)
        if self.ranking:
            self.ranking.bind(self._cs08)
