"""Short breakdowns and failed rebounds, screened by a frozen two-hidden-layer return model."""
from datetime import timedelta
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
from freqtrade.enums import CandleType
from freqtrade.strategy import stoploss_from_absolute

from ConfirmedWeaknessShort import BTC, ConfirmedWeaknessShort, entry_signal, fresh_break, plan

ROOT=Path(__file__).resolve().parent
SCOPES=('break','retest','rejection','union')
PROFILES=('rule_quick','model_balanced','model_selective')
PAYOFF={'Q':(.8,36),'W':(1.5,48)}
FEATURES=('break','retest','rejection','atr_fraction','body_atr','range_atr','close_location','upper_wick',
          'volume_surprise','trend_day','trend_week','relative_day','relative_week','btc_day','btc_week',
          'bounce_from_low','drop_from_high','efficiency','distance_fast','distance_slow')


def candidates(frame,benchmark):
    """The index is the OPEN timestamp of a completed hourly candle."""
    breakout,atr,capacity=entry_signal(frame,'impulse_break',benchmark)
    c,h,l,o,v=(frame[k] for k in ('close','high','low','open','volume'))
    dates=pd.DatetimeIndex(frame.date)
    m=benchmark.drop_duplicates('date').set_index('date').close.sort_index()
    def market_ret(n):
        return pd.Series(m.pct_change(n,fill_method=None).reindex(dates).to_numpy(),index=frame.index)
    fast=c.ewm(span=24,adjust=False,min_periods=24).mean()
    medium=c.ewm(span=48,adjust=False,min_periods=48).mean()
    slow=c.rolling(168).mean()
    floor=l.shift().rolling(72).min()
    peak=h.shift().rolling(72).max()
    day=c.pct_change(24,fill_method=None)
    week=c.pct_change(168,fill_method=None)
    btc_day,btc_week=market_ret(24),market_ret(168)
    median_volume=v.shift().rolling(24).median().replace(0,np.nan)
    fraction=atr/c
    spread=(h-l).replace(0,np.nan)
    location=(c-l)/spread
    eligible=(c.notna().rolling(720).sum().eq(720)&((c*v).rolling(24).sum()>=5e6)&(v>0)&(atr>0)&(c>0))
    turn=fresh_break(c,l,3)&(c<o)&(location<=.55)
    touched=(h>=fast).rolling(6).max().eq(1)
    retest=(eligible&turn&(medium<slow)&touched&(c<fast)&(c>=fast-2.5*atr)
            &(v>=.8*median_volume)&(week<btc_week))
    near_high=h.rolling(6).max()>=h.shift(6).rolling(72).max()
    rejection=(eligible&turn&near_high&(h.rolling(6).max()-floor>=4*atr)
               &(v>=median_volume)&(h.rolling(6).max()/floor>=1.05))
    signals=pd.DataFrame({'break':breakout,'retest':retest,'rejection':rejection},index=frame.index).fillna(False)
    efficiency=(c-c.shift(48))/c.diff().abs().rolling(48).sum().replace(0,np.nan)
    x=signals.astype(float).assign(atr_fraction=fraction,body_atr=(c-o)/atr,range_atr=spread/atr,
        close_location=location,upper_wick=(h-np.maximum(c,o))/atr,volume_surprise=np.log((v/median_volume).clip(lower=.01)),
        trend_day=day/fraction,trend_week=week/fraction,relative_day=(day-btc_day)/fraction,
        relative_week=(week-btc_week)/fraction,btc_day=btc_day,btc_week=btc_week,
        bounce_from_low=(c-floor)/atr,drop_from_high=(peak-c)/atr,efficiency=efficiency,
        distance_fast=(c-fast)/atr,distance_slow=(c-slow)/atr)
    valid=np.isfinite(x).all(axis=1)
    return signals.mul(valid,axis=0),x.loc[:,FEATURES],atr,capacity


def predict(x,model):
    a=x.to_numpy(dtype=float) if isinstance(x,pd.DataFrame) else np.asarray(x,dtype=float)
    a=(np.clip(a,model['lower'],model['upper'])-model['center'])/model['scale']
    outputs=[]
    for net in model['networks']:
        y=a
        for layer in net[:-1]:
            y=np.tanh(y@layer['weight']+layer['bias'])
        outputs.append(y@net[-1]['weight']+net[-1]['bias'])
    return np.mean(outputs,axis=0)


def decide(signals,features,scope,profile,model):
    eligible=signals.any(axis=1) if scope=='union' else signals[scope]
    result=pd.Series('',index=signals.index,dtype=object)
    if profile=='rule_quick':
        result.loc[eligible]='Q'
    elif eligible.any():
        scores=predict(features.loc[eligible],model)
        best=np.argmax(scores,axis=1)
        value=np.max(scores,axis=1)
        threshold=max(0.,model['thresholds'][scope][profile])
        result.loc[eligible]=np.where(value>=threshold,np.where(best==0,'Q','W'),'')
    return result


@lru_cache(maxsize=8192)
def read_plan(tag):
    if not isinstance(tag,str) or '|' not in tag:
        return None
    base,_,exit_code=tag.rpartition('|')
    return (base,exit_code) if exit_code in PAYOFF and plan(base) is not None else None


class WeaknessRetestShort(ConfirmedWeaknessShort):
    def __init__(self,config):
        if config.get('short_research_trial'):
            raise ValueError('A V1 research profile cannot change the V2 strategy')
        super().__init__(config)
        trial=config.get('short_v2_research')
        if trial and not self.historical:
            raise ValueError('Candidate profiles require backtest mode')
        policy=trial or json.loads((ROOT/'weakness_short_v2_rule.json').read_bytes())
        self.scope,self.profile=policy['scope'],policy['profile']
        if self.scope not in SCOPES or self.profile not in PROFILES:
            raise ValueError('Invalid V2 policy')
        self.model=None
        if self.profile!='rule_quick':
            self.model=json.loads((ROOT/'weakness_short_model.json').read_bytes())
            if self.model['features']!=list(FEATURES):
                raise ValueError('Incompatible frozen model features')

    def informative_pairs(self):
        return [(BTC,'1h',CandleType.FUTURES)]

    def populate_indicators(self,dataframe,metadata):
        btc=self.dp.get_pair_dataframe(pair=BTC,timeframe='1h',candle_type=CandleType.FUTURES)
        signals,x,atr,cap=candidates(dataframe,btc)
        exits=decide(signals,x,self.scope,self.profile,self.model)
        offer=exits.ne('')
        if self.ranks is not None:
            days=(pd.DatetimeIndex(dataframe.date)+pd.Timedelta(hours=1)).floor('D')
            offer &= self.ranks[metadata['pair']].reindex(days).le(self.top_n).to_numpy()
        dataframe['short_offer']=offer
        dataframe['entry_plan']=None
        for idx in dataframe.index[offer]:
            price,a,capacity=dataframe.at[idx,'close'],atr.at[idx],cap.at[idx]
            distance=np.clip(2.5*a/price,.012,.06)
            dataframe.at[idx,'entry_plan']=f'cs1|{distance:.11g}|{price:.11g}|{a:.11g}|{capacity:.11g}|{exits.at[idx]}'
        return dataframe

    def populate_exit_trend(self,dataframe,metadata):
        dataframe['exit_long']=0
        dataframe['exit_short']=0
        return dataframe

    def custom_stake_amount(self,pair,current_time,current_rate,proposed_stake,min_stake,max_stake,leverage,entry_tag,side,**kwargs):
        parsed=read_plan(entry_tag)
        if parsed is None:
            return 0.
        return super().custom_stake_amount(pair,current_time,current_rate,proposed_stake,min_stake,max_stake,leverage,parsed[0],side,**kwargs)

    def confirm_trade_entry(self,pair,order_type,amount,rate,time_in_force,current_time,entry_tag,side,**kwargs):
        parsed=read_plan(entry_tag)
        return bool(parsed and super().confirm_trade_entry(pair,order_type,amount,rate,time_in_force,current_time,parsed[0],side,**kwargs))

    def custom_stoploss(self,pair,trade,current_time,current_rate,current_profit,after_fill,**kwargs):
        if not after_fill:
            return None
        base,_=read_plan(trade.enter_tag)
        distance=plan(base)[0]
        return stoploss_from_absolute(trade.open_rate*(1+distance),current_rate,is_short=True,leverage=trade.leverage)

    def custom_roi(self,pair,trade,current_time,trade_duration,entry_tag,side,**kwargs):
        base,exit_code=read_plan(entry_tag)
        return trade.calc_profit_ratio(trade.open_rate*(1-PAYOFF[exit_code][0]*plan(base)[0]))

    def custom_exit(self,pair,trade,current_time,current_rate,current_profit,**kwargs):
        _,exit_code=read_plan(trade.enter_tag)
        if current_time-trade.open_date_utc>=timedelta(hours=PAYOFF[exit_code][1]):
            return 'time_exit'
        return None
