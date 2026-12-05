"""One research stress case with a declared, disjoint reference market list."""
from pathlib import Path
from freqtrade.data.history import load_pair_history
from freqtrade.enums import CandleType
from PoolRotationResearch import PoolRotationResearch
from reference_signals import reference_signals


class ExternalReferenceResearch(PoolRotationResearch):
    def _ensure_rotation_history(self):
        rt = self.rotation
        if rt.book is not None:
            return
        reference = self.config['rotation_reference_markets']
        if set(reference)&set(rt.pairs):
            raise ValueError('Stress reference and tradable pool must be disjoint')
        frames = {p:load_pair_history(pair=p,timeframe='1h',datadir=Path(self.config['datadir']),data_format='feather',
                                      candle_type=CandleType.FUTURES) for p in sorted(set(reference)|set(rt.pairs))}
        rt.book,rt.signals,self._ru_consensus=reference_signals(frames,rt.pairs,reference,rt.p,
                rebound=self.config['rotation_pool_variant']=='anchor_rebound',start=self.config.get('rotation_history_start'))
        rt.candidates={}
        rt.ready_at=int(rt.book['times'][-1])+3600
