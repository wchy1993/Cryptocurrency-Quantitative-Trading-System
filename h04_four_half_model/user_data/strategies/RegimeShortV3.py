"""One short position: frozen V2 failed highs plus an independently fitted bearish continuation."""
from datetime import timedelta
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
from freqtrade.enums import CandleType
from freqtrade.strategy import stoploss_from_absolute

from ConfirmedWeaknessShort import BTC, ConfirmedWeaknessShort, fresh_break, plan
from WeaknessRetestShort import PAYOFF, WeaknessRetestShort, candidates, decide

BRACKETS = {**PAYOFF, 'F':(1.,36), 'T':(3.,96)}
TREND_INPUTS = ('support_break','failed_rebound','atr_fraction','volume_surprise','body_atr','close_location',
                'range_atr','trend_day','trend_week','relative_day','relative_week','btc_day','btc_week',
                'bounce_from_low','drop_from_high','efficiency','distance_fast','distance_slow','btc_six','compression')


def trend_features(frame,benchmark,old_features,atr):
    close,high,low,volume=(frame[c] for c in ('close','high','low','volume'))
    btc=benchmark.set_index('date').close.sort_index()
    aligned=pd.DatetimeIndex(frame.date)
    market_bear=(btc.lt(btc.ewm(span=168,adjust=False,min_periods=168).mean()) &
                 (btc.lt(btc.shift(24)) | btc.lt(btc.shift(6))))
    regime=pd.Series(market_bear.reindex(aligned).eq(True).to_numpy(),index=frame.index)
    fast=close.ewm(span=24,adjust=False,min_periods=24).mean()
    slow=close.ewm(span=72,adjust=False,min_periods=72).mean()
    median=volume.shift().rolling(24).median()
    usable=(regime & fast.lt(slow) & close.lt(fast) & close.rolling(720).count().eq(720)
            & (close*volume).rolling(24).sum().ge(5e6) & volume.gt(0) & atr.gt(0))
    support=fresh_break(close,low,24) & volume.ge(median) & old_features.close_location.le(.45)
    rebound=(high.ge(fast).rolling(6).max().eq(1) & fresh_break(close,low,3) &
             (fast-close).le(2.5*atr) & close.lt(frame.open))
    x=old_features.assign(support_break=support.astype(float),failed_rebound=rebound.astype(float),
                          btc_six=btc.pct_change(6,fill_method=None).reindex(aligned).to_numpy(),
                          compression=atr/atr.rolling(168).median())
    x=x.loc[:,TREND_INPUTS]
    return (usable & (support|rebound) & np.isfinite(x).all(axis=1)).fillna(False),x


def trend_scores(x,weights):
    value=x.to_numpy(dtype=float)
    z=(np.clip(value,weights['low'],weights['high'])-weights['center'])/weights['scale']
    return z@np.asarray(weights['coef'])+weights['intercept']


@lru_cache(maxsize=8192)
def unpack(tag):
    if not isinstance(tag,str):
        return None
    base,_,code=tag.rpartition('|')
    return (base,code) if code in BRACKETS and plan(base) is not None else None


def volume_budget(times,volumes,stamp):
    last=int(stamp)//60*60
    i=int(times.searchsorted(last))
    if i<5 or not np.array_equal(times[i-5:i],np.arange(last-300,last,60)):
        return 0.
    recent=volumes[i-5:i]
    return .05*float(np.median(recent)) if np.isfinite(recent).all() else 0.


class RegimeShortV3(WeaknessRetestShort):
    def __init__(self,config):
        if config.get('short_v2_research'):
            raise ValueError('V3 uses the frozen V2 rejection model')
        super().__init__(config)
        self.trend=json.loads(Path(__file__).with_name('regime_short_v3.json').read_bytes())
        if self.trend['features']!=list(TREND_INPUTS):
            raise ValueError('Incompatible continuation model')

    def informative_pairs(self):
        pairs=[(BTC,'1h',CandleType.FUTURES)]
        if not self.historical:
            pairs += [(pair,'1m',CandleType.FUTURES) for pair in self.dp.current_whitelist()]
        return pairs

    def populate_indicators(self,dataframe,metadata):
        btc=self.dp.get_pair_dataframe(pair=BTC,timeframe='1h',candle_type=CandleType.FUTURES)
        old,x,atr,capacity=candidates(dataframe,btc)
        codes=decide(old,x,self.scope,self.profile,self.model)
        eligible,trend_x=trend_features(dataframe,btc,x,atr)
        extra=eligible & codes.eq('')
        if extra.any():
            scores=trend_scores(trend_x.loc[extra],self.trend)
            codes.loc[extra]=np.where(scores.max(axis=1)>=self.trend['threshold'],
                                      np.where(scores.argmax(axis=1)==0,'F','T'),'')
        offer=codes.ne('')
        if self.ranks is not None:
            days=(pd.DatetimeIndex(dataframe.date)+pd.Timedelta(hours=1)).floor('D')
            offer &= self.ranks[metadata['pair']].reindex(days).le(self.top_n).to_numpy()
        dataframe['short_offer']=offer
        dataframe['entry_plan']=None
        for i in dataframe.index[offer]:
            price,a=dataframe.at[i,'close'],atr.at[i]
            dist=np.clip(2.5*a/price,.012,.06)
            dataframe.at[i,'entry_plan']=f'cs1|{dist:.11g}|{price:.11g}|{a:.11g}|{capacity.at[i]:.11g}|{codes.at[i]}'
        return dataframe

    def leverage(self,pair,current_time,current_rate,proposed_leverage,max_leverage,entry_tag,side,**kwargs):
        return min(3.,max_leverage)

    def _minute_budget(self,pair,now):
        if self.historical and hasattr(self,'minutes'):
            times,bars=self.minutes.arrays(pair)
            return volume_budget(times,bars[:,4],now.timestamp())
        frame=self.dp.get_pair_dataframe(pair=pair,timeframe='1m',candle_type=CandleType.FUTURES)
        if frame is None or frame.empty:
            return 0.
        times=pd.DatetimeIndex(frame.date).as_unit('s').asi8
        return volume_budget(times,frame.volume.to_numpy(),now.timestamp())

    def custom_stake_amount(self,pair,current_time,current_rate,proposed_stake,min_stake,max_stake,leverage,entry_tag,side,**kwargs):
        parsed=unpack(entry_tag)
        if not parsed:
            return 0.
        cap=min(max_stake,self._minute_budget(pair,current_time)*current_rate/leverage)
        return ConfirmedWeaknessShort.custom_stake_amount(self,pair,current_time,current_rate,proposed_stake,
                                                          min_stake,cap,leverage,parsed[0],side,**kwargs)

    def confirm_trade_entry(self,pair,order_type,amount,rate,time_in_force,current_time,entry_tag,side,**kwargs):
        parsed=unpack(entry_tag)
        return bool(parsed and amount<=self._minute_budget(pair,current_time)*(1+1e-9)
                    and ConfirmedWeaknessShort.confirm_trade_entry(self,pair,order_type,amount,rate,time_in_force,
                                                                   current_time,parsed[0],side,**kwargs))

    def custom_stoploss(self,pair,trade,current_time,current_rate,current_profit,after_fill,**kwargs):
        if not after_fill:
            return None
        base,_=unpack(trade.enter_tag)
        return stoploss_from_absolute(trade.open_rate*(1+plan(base)[0]),current_rate,is_short=True,leverage=trade.leverage)

    def custom_roi(self,pair,trade,current_time,trade_duration,entry_tag,side,**kwargs):
        base,code=unpack(entry_tag)
        return trade.calc_profit_ratio(trade.open_rate*(1-BRACKETS[code][0]*plan(base)[0]))

    def custom_exit(self,pair,trade,current_time,current_rate,current_profit,**kwargs):
        _,code=unpack(trade.enter_tag)
        if current_time-trade.open_date_utc>=timedelta(hours=BRACKETS[code][1]):
            return 'time_exit'
        return None
