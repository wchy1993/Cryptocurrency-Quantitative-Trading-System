"""Native research strategy. Only the H04 signal frame is eligible for changes."""
from functools import lru_cache
from pathlib import Path

import pandas as pd

from H04RankingResearch import H04RankingResearch
from h04_breakout_structure import BreakoutShapeMixin
from prepare import STORE


@lru_cache(maxsize=1)
def synchronized_hours():
    shared = None
    paths = list((STORE / 'features').glob('*.feather'))
    if len(paths) != 50:
        raise ValueError('Expected the frozen 50 feature histories')
    for path in paths:
        f = pd.read_feather(path, columns=['date', 'q_ready'])
        closed = pd.DatetimeIndex(f.loc[f.q_ready.eq(True), 'date'])
        shared = closed if shared is None else shared.intersection(closed)
    return shared


@lru_cache(maxsize=1)
def turnover():
    return pd.read_parquet(STORE / 'pullback_long/published50_prior_day_turnover.parquet')


class StructureResearch(BreakoutShapeMixin, H04RankingResearch):
    def _eligible_shape_frame(self, pair, frame):
        pool = self.config.get('structure_pool', 'release')
        if pool == 'release':
            return frame
        f = frame.copy()
        dates = pd.DatetimeIndex(f.date)
        if pool == 'strict':
            eligible = dates.isin(synchronized_hours())
        elif pool == 'top30':
            days = (dates + pd.Timedelta(hours=1)).floor('D')
            eligible = turnover()[pair].reindex(days).le(30).to_numpy()
        else:
            raise ValueError(f'Unknown H04 pool {pool}')
        f.loc[~eligible, 'family'] = 0
        return f
