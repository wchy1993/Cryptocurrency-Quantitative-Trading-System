"""Fourth-only admission/exit integration with the retained rotation sleeve.

Legacy BO/rotation/tiered-long cooldown history is preserved. Fourth trades do
not impose an additional rotation cooldown. Optional watchlist admission uses
only the rotation policy's already-completed hourly row, without forecasting
the next six-hour rebalance or inserting synthetic replacement orders.
"""
import json
from freqtrade.strategy import Trade
from .FourthRecoveryResearchFreqtrade import FourthRecoveryResearchFreqtrade


class FourthRotationRespectResearchFreqtrade(FourthRecoveryResearchFreqtrade):
    def bot_start(self,**kwargs):
        super().bot_start(**kwargs)
        self.rotation_respect_mode=self.config['rotation_respect_mode']
        assert self.rotation_respect_mode in {'cooldown','watchlist'}
        self.rotation._ready=self._retained_rotation_ready

    def _retained_rotation_ready(self,pair,current_time):
        return all(t.close_date_utc is None or
                   t.close_date_utc.timestamp()+self.rotation.p.cooldown_hours*3600<=current_time.timestamp()
                   for t in Trade.get_trades_proxy(pair=pair,is_open=False)
                   if not self.is_recovery(t.enter_tag))

    def _rotation_slot_open(self):
        return any(self._component(t.enter_tag)=='rotation' for t in Trade.get_trades_proxy(is_open=True))

    def _rotation_watch(self,pair,current_time):
        runtime=self.rotation
        if runtime.book is None or runtime.signals is None or pair not in runtime.assets:return False
        i=runtime._closed_index(current_time)
        if i is None:return False
        assert int(runtime.book['times'][i])+3600<=current_time.timestamp()
        # This matrix is continuous; the existing rotation adapter alone decides
        # whether the six-hour schedule, risk, capacity, and cooldown permit entry.
        return bool(runtime.signals['entry_short'][i,runtime.assets[pair]])

    def _recovery_ready(self,pair,current_time):
        if not super()._recovery_ready(pair,current_time):return False
        if (self.rotation_respect_mode=='watchlist' and not self._rotation_slot_open()
                and self._rotation_watch(pair,current_time)):
            return False
        return True

    def custom_exit(self,pair,trade,current_time,current_rate,current_profit,**kwargs):
        reason=super().custom_exit(pair,trade,current_time,current_rate,current_profit,**kwargs)
        if reason is not None or not self.is_recovery(trade.enter_tag) or self.rotation_respect_mode!='watchlist':return reason
        if not self._rotation_slot_open() and self._rotation_watch(pair,current_time):
            i=self.rotation._closed_index(current_time)
            with (self.study_output/'rotation_respect_exits.jsonl').open('a') as output:
                output.write(json.dumps(dict(trade_id=trade.id,pair=pair,timestamp=int(current_time.timestamp()),
                    available=int(self.rotation.book['times'][i])+3600,rate=current_rate))+'\n')
            return 'recovery_yield_rotation'
        return None
