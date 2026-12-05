"""A frozen short policy that vetoes one-day turnover spikes using only prior complete UTC days."""
import numpy as np
import pandas as pd
from TurnoverRotationResearch import TurnoverRotationResearch


def stable_turnover(quote):
    typical=quote.shift(1).rolling(7,min_periods=7).median()
    allowed=quote.gt(0)&typical.gt(0)&quote.le(3*typical)
    # Volume for date D is first observed at D+1 00:00 UTC.
    allowed.index=allowed.index+pd.Timedelta(days=1)
    return allowed


class LiquidityTurnoverRotationResearch(TurnoverRotationResearch):
    def _ensure_rotation_history(self):
        if getattr(self,'_applied_turnover_veto',False):
            return
        super()._ensure_rotation_history()
        rt=self.rotation
        quote=pd.read_parquet(self.config['turnover_quote_file'])
        eligible=stable_turnover(quote).reindex(columns=rt.pairs)
        clocks=pd.to_datetime(rt.book['times']+3600,unit='s',utc=True).floor('D')
        rt.signals['entry_short'] &= eligible.reindex(clocks).fillna(False).to_numpy(dtype=bool)
        self._applied_turnover_veto=True
