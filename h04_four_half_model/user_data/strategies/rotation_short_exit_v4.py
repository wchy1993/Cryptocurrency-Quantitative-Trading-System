"""Causal exit overlay for the release's existing short rotation position."""
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class ExitRule:
    name: str
    minutes: int
    activate: float
    keep: float
    target: float
    fail_hours: int
    fail_atr: float
    step_atr: float
    step_keep: float


def observation_time(now_seconds,minutes):
    # A minute grace after the closing print also applies in live mode.
    span=minutes*60
    return (int(now_seconds)-60)//span*span


def advance(rule,entry,atr,close,peak,age_hours,rebound):
    """Return a new minimum close, a short stop and an optional market exit."""
    peak=min(peak,close)
    excursion=(entry-peak)/atr
    stop=None
    if rule.activate and excursion>=rule.activate:
        keep=rule.step_keep if rule.step_atr and excursion>=rule.step_atr else rule.keep
        protected=keep*(entry-peak)
        proposal=(entry*(1-.0008)-protected)/(1+.0008)
        # A previously missed move cannot establish a retroactive stop.
        if proposal>close:
            stop=proposal
    reason=None
    if rule.target and close<=entry-rule.target*atr:
        reason='rotation_v4_target'
    elif rule.fail_hours and age_hours>=rule.fail_hours and close>=entry+rule.fail_atr*atr and rebound:
        reason='rotation_v4_rebound'
    return peak,stop,reason


class ShortExitV4Mixin:
    """Use the same callback implementation in native replays and the opt-in strategy."""
    def bot_start(self,**kwargs):
        super().bot_start(**kwargs)
        trial=self.config.get('research_rotation_v4')
        if trial and getattr(self.config.get('runmode'),'value',None)!='backtest':
            raise ValueError('Exit research variants require backtest mode')
        if trial is None:
            policy_path=Path(__file__).with_name('rotation_short_v4_rule.json')
            trial=json.loads(policy_path.read_bytes())
        self.v4_rule=ExitRule(**trial)
        self._v4_cache={}
        rt=self.rotation
        old_stop,old_exit=rt._stop,rt.custom_exit

        def stop(trade,current_time):
            base=old_stop(trade,current_time)
            if not trade.is_short or base is None:
                return base
            new=self._v4_state(trade,current_time)
            return min(base,new['stop']) if new and new.get('stop') is not None else base

        def exit_trade(pair,trade,current_time,current_rate,current_profit,**kw):
            original=old_exit(pair,trade,current_time,current_rate,current_profit,**kw)
            if original or not trade.is_short:
                return original
            state=self._v4_state(trade,current_time)
            return state.get('exit') if state else None
        rt._stop,rt.custom_exit=stop,exit_trade

    def _v4_state(self,trade,now):
        rule=self.v4_rule
        start=int(trade.open_date_utc.timestamp())
        cutoff=observation_time(now.timestamp(),rule.minutes)
        if cutoff<=start:
            return None
        key=(trade.id,trade.pair,start)
        state=self._v4_cache.get(key)
        if state is None:
            state=trade.get_custom_data('short_exit_v4',None) or dict(stamp=start,peak=float(trade.open_rate),stop=None,exit=None)
            self._v4_cache[key]=state
        if state['stamp']>=cutoff or state['exit']:
            return state
        unit_state=self.rotation._state(trade)
        if not unit_state or not (unit_state['atr']>0):
            return state
        closed_at=datetime.fromtimestamp(cutoff,timezone.utc)
        candle=self._latest_completed_precision_candle(trade.pair,closed_at)
        if candle is None or int(candle['date'].timestamp())!=cutoff-60 or not math.isfinite(candle['close']):
            return state
        rebound=False
        if rule.fail_hours:
            i=self.rotation._closed_index(closed_at)
            if i is not None:
                j=self.rotation.assets[trade.pair]
                book=self.rotation.book
                rebound=bool(book['close'][i,j]>book['ema21'][i,j] and book['roc6'][i,j]>0)
        peak,stop,reason=advance(rule,trade.open_rate,unit_state['atr'],float(candle['close']),
                                 state['peak'],(cutoff-start)/3600,rebound)
        if stop is not None:
            stop=min(stop,state['stop']) if state['stop'] is not None else stop
        state=dict(stamp=cutoff,peak=peak,stop=state['stop'] if stop is None else stop,exit=reason)
        trade.set_custom_data('short_exit_v4',state)
        self._v4_cache[key]=state
        return state
