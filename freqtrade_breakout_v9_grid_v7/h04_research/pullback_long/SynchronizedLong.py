"""Match the independent long router's requirement that every fixed pair has a closed bar."""
from functools import lru_cache
import pandas as pd

from LongOnly import LongOnly
from RefinedLong import RefinedLong


@lru_cache(maxsize=1)
def available(path):
    return pd.read_parquet(path).iloc[:,0]


class FullBatch:
    def populate_entry_trend(self,dataframe,metadata):
        frame=super().populate_entry_trend(dataframe,metadata)
        dates=pd.DatetimeIndex(frame.date)
        allowed=available(self.config['closed_batch_schedule']).reindex(dates,fill_value=False)
        rejected=frame.enter_long.eq(1).to_numpy() & ~allowed.to_numpy()
        frame.loc[rejected,'enter_long']=0
        frame.loc[rejected,'enter_tag']=None
        for hour in dates[rejected]:
            self.box_candidates.pop(int(hour.timestamp())+3600,None)
        return frame


class SynchronizedLong(FullBatch,LongOnly):
    pass


class SynchronizedRefinedLong(FullBatch,RefinedLong):
    pass
