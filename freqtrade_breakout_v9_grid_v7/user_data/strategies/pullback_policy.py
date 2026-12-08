"""Causal optional refinements to the published hourly V2 pullback, used by both routers."""
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Profile:
    entry: str = 'original'
    exit: str = 'original'


ENTRIES = ('original','leaders','demand','support','prior_retest','trend_dip','sweep_reclaim','compression',
           'normal_leaders','normal_demand','normal_support')
EXITS = ('original','breakeven','giveback','normal_target','tiered_lock','normal_lock')
PROFILES = {'original':Profile()}
PROFILES.update({e:Profile(entry=e) for e in ENTRIES[1:]})
PROFILES.update({x:Profile(exit=x) for x in EXITS[1:]})
# Mechanistically distinct combinations, all specified before evaluating their returns.
PROFILES.update({e+'_'+x:Profile(e,x) for e in ENTRIES[1:] for x in EXITS[1:]})


def entry_features(f, name, normal_scale=.35, normal_cap=.5):
    if name == 'original' or f.empty:
        return f
    # All rolling data are trailing; a timestamp labels the OPEN of the observed hour.
    out = f.copy()
    old = f.fb_long.eq(True)
    normal_only = name.startswith('normal_')
    name = name.removeprefix('normal_')
    if name == 'leaders':
        mask = f.rs_rank.le(.5) & f.roc24.gt(0)
    elif name == 'demand':
        rising = f.volume.where(f.close > f.open,0.).rolling(6).sum()
        mask = f.clv.ge(.60) & rising.ge(.5*f.volume.rolling(6).sum())
    elif name == 'support':
        vwap = ((f.high+f.low+f.close)/3*f.volume).rolling(8).sum()/f.volume.rolling(8).sum().replace(0,np.nan)
        mask = f.close.ge(vwap) & f.low.ge(f.ema21-.75*f.atr)
    elif name == 'prior_retest':
        # Cooldown in a bar BEFORE the confirmation, followed by a reclaim.
        pull = f.low.shift().lt(f.high.rolling(6).max().shift(2)-.5*f.atr.shift())
        mask = pull & f.close.gt((f.high.shift()+f.close.shift())/2)
    else:
        eligible = (f.healthy & f.trend4.eq(True) & f.eligible_count.ge(15) & f.age.ge(720)
                    & f.quote24.ge(5_000_000) & f.rs_rank.le(.5) & f.btc_roc4.between(-.025,.02)
                    & (f.atr/f.close).between(.003,.06) & f.roc72.gt(0))
        green = f.close.gt(f.open) & f.clv.ge(.65) & f.volume_ratio.ge(1)
        if name == 'trend_dip':
            touched = (f.low.le(f.ema21+.2*f.atr) & f.low.ge(f.ema55-.5*f.atr)
                       & f.volume_ratio.lt(1)).rolling(4).max().shift().eq(1)
            setup = (touched & f.close.gt(f.high.shift()) & f.close.gt(f.ema9)
                     & f.close.shift().le(f.ema9.shift()) & (f.close-f.ema21).le(1.5*f.atr))
        elif name == 'sweep_reclaim':
            floor = f.low.rolling(18).min().shift()
            swept = (f.low.lt(floor) & f.close.ge(floor)).shift().eq(True)
            setup = swept & f.close.gt(f.high.shift()) & f.close.gt(f.ema21)
        elif name == 'compression':
            high = f.high.rolling(6).max().shift()
            low = f.low.rolling(6).min().shift()
            setup = (high-low).le(2*f.atr.shift()) & f.close.gt(high) & f.low.gt(f.ema21-f.atr)
        else:
            raise ValueError('Unknown pullback entry')
        fresh = (~old & eligible & green & setup).fillna(False)
        out.loc[fresh,'fb_tier'] = 'normal'
        out.loc[fresh,'fb_score_long'] = -1. - f.loc[fresh,'rs_rank']
        out.loc[fresh,'fb_risk_scale'] = normal_scale
        out.loc[fresh,'fb_position_gross_cap'] = normal_cap
        out['fb_long'] = old | fresh
        return out
    out['fb_long'] = old & (mask.fillna(False) | (normal_only & f.fb_tier.eq('strong')))
    return out


def protected_price(mode, tier, entry, distance, close, fee):
    """A floor from a fully CLOSED post-entry minute; callers can only tighten a stop."""
    if mode not in ('breakeven','giveback','tiered_lock','normal_lock') or (mode=='normal_lock' and tier!='normal'):
        return None
    r = (close-entry)/distance
    activation = 1. if mode in ('breakeven','normal_lock') else 1.5
    if mode=='tiered_lock':
        activation = .75 if tier=='normal' else 2.
    if r < activation:
        return None
    keep = .30*r if mode=='giveback' else .25*r if mode=='tiered_lock' else .05
    return max(entry*(1+fee)/(1-fee)+.05*distance,entry+keep*distance)


class PullbackPolicyMixin:
    def _pullback_profile(self):
        return PROFILES[getattr(self,'PULLBACK_RULE',None) or self.config['pullback_rule']]

    def _box_features(self, pair):
        frame = super()._box_features(pair)
        name = self._pullback_profile().entry
        if name=='original' or frame.empty:
            return frame
        # The live batch replaces the cache each closed hour. A cached identity is
        # local to this strategy instance; no future batch can inherit its signals.
        if not hasattr(self,'_pullback_filtered'):
            self._pullback_filtered = {}
        if self._pullback_filtered.get(pair) is not frame:
            frame = entry_features(frame,name,self.box_p.normal_risk_scale,self.box_p.normal_gross_cap)
            self.box_frames[pair] = frame
            self._pullback_filtered[pair] = frame
        return frame

    def _managed_box_state(self, pair, trade, current_time):
        state = super()._managed_box_state(pair,trade,current_time)
        mode = self._pullback_profile().exit
        if not state or mode not in ('breakeven','giveback','tiered_lock','normal_lock') or current_time<=trade.open_date_utc:
            return state
        candle = self._latest_completed_precision_candle(pair,current_time)
        if candle is None:
            return state
        stamp = pd.Timestamp(candle['date'])
        if stamp < trade.open_date_utc or not pd.Timedelta(minutes=1)<=pd.Timestamp(current_time)-stamp<pd.Timedelta(minutes=2):
            return state
        distance=state['initial_distance']
        # Use the configured fee budget on both the native wallet and live router.
        fee=float(self.box_p.fee_per_side)
        floor=protected_price(mode,state.get('signal_tier'),state['entry_rate'],distance,float(candle['close']),fee)
        if floor is not None and math.isfinite(floor) and floor>state['stop']:
            state={**state,'stop':floor}
            trade.set_custom_data(self.BOX_STATE_KEY,state)
        return state

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        reason=super().custom_exit(pair,trade,current_time,current_rate,current_profit,**kwargs)
        if reason or self._pullback_profile().exit!='normal_target' or not self.is_box(trade.enter_tag):
            return reason
        state=trade.get_custom_data(self.BOX_STATE_KEY,None)
        if (state and state.get('signal_tier')=='normal'
                and current_rate>=state['entry_rate']+1.5*state['initial_distance']):
            return 'pullback_normal_target'
        return None
