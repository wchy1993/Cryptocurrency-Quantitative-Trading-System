"""Native short-rotation wallet with quote-volume-ranked tradable markets."""
from pathlib import Path
import numpy as np
import pandas as pd
from freqtrade.data.history import load_pair_history
from freqtrade.enums import CandleType
from turnover_inputs import REFERENCE, TurnoverMinutes
from PoolRotationResearch import PoolRotationResearch
from reference_signals import reference_signals
from h04_priority_four.legacy.QualityRotationRuntime import build_rotation_book
from h04_priority_four.legacy.QualityRotationPolicy import policy


class TurnoverRotationResearch(PoolRotationResearch):
    def __init__(self,config):
        super().__init__(config)
        self.minutes=TurnoverMinutes()

    def _ensure_rotation_history(self):
        schedule=self.config.get('turnover_schedule')
        if not schedule:
            return super()._ensure_rotation_history()
        rt=self.rotation
        if rt.book is not None:
            return
        candidate=self.config['rotation_pool_variant']!='original'
        requested=set(rt.pairs)|set(REFERENCE if candidate else ())
        frames={p:load_pair_history(pair=p,timeframe='1h',datadir=Path(self.config['datadir']),data_format='feather',
                                    candle_type=CandleType.FUTURES) for p in sorted(requested)}
        if candidate:
            book,signals,self._ru_consensus=reference_signals(frames,rt.pairs,REFERENCE,rt.p,
                    self.config['rotation_pool_variant']=='anchor_rebound',start=self.config.get('rotation_history_start'))
        else:
            book=build_rotation_book(frames,rt.pairs,start=self.config.get('rotation_history_start'))
        # A row describes a closed hour and can first trade one hour later.
        available=pd.to_datetime(book['times']+3600,unit='s',utc=True).floor('D')
        ranks=pd.read_parquet(schedule).reindex(index=available,columns=rt.pairs)
        member=ranks.le(self.config['turnover_top_n']).to_numpy()
        if not candidate:
            # Selection changes entries and market breadth. Existing positions
            # retain their published structural exit when the coin leaves top N.
            native_eligible=book['eligible']
            active=native_eligible & member
            count=active.sum(axis=1)
            above=(book['close']>book['ema21']) & active
            book['breadth']=np.where(count>=10,above.sum(axis=1)/np.maximum(count,1),np.nan)
            signals=policy(dict(book,eligible=active),rt.p)
            if rt.p.exit_mode!='structural':
                raise ValueError('Membership handling requires explicit review of rank exits')
            exit_ema=pd.DataFrame(book['close']).ewm(span=rt.p.exit_ema,adjust=False,min_periods=rt.p.exit_ema).mean().to_numpy()
            signals['regime_exit_short']=(~native_eligible)|(book['close']>exit_ema)
        signals['entry_long'][:]=False
        signals['entry_short'] &= member
        rt.book,rt.signals=book,signals
        rt.candidates={}
        rt.ready_at=int(book['times'][-1])+3600
