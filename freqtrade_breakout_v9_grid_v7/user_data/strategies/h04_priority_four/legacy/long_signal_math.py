"""Causal long-only families; each signal uses one completed hourly bar.

No date/asset-specific rules, no fitted labels, no future extrema. Context ranks
use all eligible instruments at the same completed timestamp, including losers.
The fixed universe and current market specifications remain research limitations.
"""
from dataclasses import dataclass, replace
import math
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Parameters:
    family: str = 'reclaim'
    regime: str = 'pair'
    rank_max: float = .4
    stop_atr: float = 2.
    target_r: float = 3.
    exit_style: str = 'trail'
    activation_r: float = 1.5
    trail_atr: float = 2.5
    hold_hours: int = 96
    cooldown_hours: int = 12
    breakout_hours: int = 12
    min_quote_volume_24h: float = 5_000_000.
    fee_per_side: float = .0008
    min_history_hours: int = 720
    impulse_body_atr: float = 1.5
    impulse_volume_ratio: float = 2.5
    btc_return_max: float = 1.
    band_k: float = .5
    range_max_atr: float = 6.
    floor_activation_r: float = 1000.
    floor_keep_fraction: float = .25
    retest_confirm_high: bool = False
    retest_min_hours: int = 1
    channel_bars: int = 6
    setup_max_hours: int = 16
    volume_min: float = 1.3
    squeeze_atr: float = 4.
    pullback_rsi: float = 40.
    max_extension_atr: float = 3.
    stop_timeframe: str = '1h'
    score_style: str = 'strength'
    funding_filter: bool = False
    funding_max_8h: float = 0.
    session_hours: int = 12
    session_lookback: int = 5
    adaptive_days: int = 180
    adaptive_quantile: float = .95
    adaptive_min_score: float = 0.
    panic_rsi: float = 20.
    stretch_atr: float = 2.5
    atr_min_pct: float = .003
    entry_every_hours: int = 24
    leader_rank_max: float = .2
    leader_min_return: float = .03
    exit_rank_max: float = 1.
    strong_risk_scale: float = 1.5
    normal_risk_scale: float = .5
    strong_gross_cap: float = 1.5
    normal_gross_cap: float = .5
    normal_body_atr: float = .8
    normal_volume_ratio: float = 1.
    normal_family: str = 'expansion_retest'
    normal_range_hours: int = 24
    normal_funding_filter: bool = False
    normal_funding_max_8h: float = 0.
    signal_direction: str = 'long'
    normal_exit_style: str | None = None
    normal_activation_r: float | None = None
    normal_trail_atr: float | None = None
    normal_hold_hours: int | None = None
    normal_target_r: float | None = None
    normal_floor_activation_r: float | None = None
    normal_floor_keep_fraction: float | None = None
    break_even_r: float = 1000.
    normal_break_even_r: float | None = None
    shared_risk_fraction: float | None = None
    shared_risk_extra: float = 0.
    failure_hours: int = 1000000
    failure_max_r: float = 0.
    normal_failure_hours: int | None = None
    normal_failure_max_r: float | None = None

    def __post_init__(self):
        assert self.family in {'reclaim','dip','flush','sweep','coil','momentum','impulse','retest','expansion','expansion_retest',
                              'four_launch','four_retest','contraction','trend_correction','relative_recovery',
                              'funding_breakout','funding_reclaim','range_retest','session_retest','adaptive_impulse',
                              'panic_rebound','trend_oversold','leader_rotation','second_leg','funding_carry','tiered_retest'}
        assert self.regime in {'pair','market','both','none'}
        assert self.exit_style in {'target','trail'}
        assert 0 < self.rank_max <= 1 and self.stop_atr > 0 and self.target_r > 0
        assert self.activation_r >= 0 and self.trail_atr > 0 and self.hold_hours > 0
        assert self.channel_bars in {4,6,12} and self.stop_timeframe in {'1h','4h'}
        assert self.score_style in {'strength','compression','recovery','funding','oversold'}
        assert self.session_hours in {4,6,8,12,24} and 2<=self.session_lookback<=10
        assert self.adaptive_days in {90,180} and .5<=self.adaptive_quantile<=1
        assert self.normal_family in {'expansion_retest','range_retest','hybrid_retest'}
        assert 0 < self.strong_risk_scale <= 2 and 0 < self.normal_risk_scale <= 1
        assert 0 < self.strong_gross_cap <= 1.5 and 0 < self.normal_gross_cap <= 1.5
        assert self.signal_direction in {'long','short'}
        assert self.normal_exit_style in {None,'trail','target'}
        assert 0 <= self.shared_risk_extra <= .005
        assert self.shared_risk_fraction is None or 0 < self.shared_risk_fraction <= .0185+self.shared_risk_extra


def attach_funding(hourly, root):
    """Realized funding only, with a full hour of publication delay.

    Normalize using the interval that has already elapsed, never the next
    event's timestamp. Missing or stale funding is not treated as negative.
    """
    result={}
    for pair,raw in hourly.items():
        f=_frame(raw)
        path=Path(root)/(pair.replace('/','_').replace(':','_')+'-1h-funding_rate.feather')
        rates=pd.read_feather(path,columns=['date','open']).sort_values('date')
        dates=pd.to_datetime(rates.date,utc=True).dt.as_unit('ns')
        interval=dates.diff().dt.total_seconds()/3600
        scaled=(rates.open*8/interval).where(interval.between(1,8))
        ready=pd.DataFrame({'available':dates+pd.Timedelta(hours=1),'funding_8h':scaled,
                            'funding_source_time':dates})
        left=pd.DataFrame({'available':f.date+pd.Timedelta(hours=1)})
        known=pd.merge_asof(left,ready,on='available',direction='backward',tolerance=pd.Timedelta(hours=8))
        f['funding_8h']=known.funding_8h.to_numpy()
        f['funding_source_time']=known.funding_source_time.to_numpy()
        result[pair]=f
    return result


def higher_timeframe(f):
    """Only completed four-hour candles are available to an hourly decision.

    A partial last group may exist in the raw file but is discarded; future
    values from a complete later group cannot join to an earlier timestamp.
    """
    bars=f.groupby(f.date.dt.floor('4h')).agg(open=('open','first'),high=('high','max'),
        low=('low','min'),close=('close','last'),volume=('volume','sum'),count=('date','size'))
    bars=bars.loc[bars['count'].eq(4)].copy()
    groups=(bars.index.to_series().diff()!=pd.Timedelta(hours=4)).cumsum()
    prior=bars.close.shift()
    tr=pd.concat([bars.high-bars.low,(bars.high-prior).abs(),(bars.low-prior).abs()],axis=1).max(axis=1)
    bars['atr4']=tr.groupby(groups).transform(lambda s:s.ewm(alpha=1/14,adjust=False,min_periods=14).mean())
    for n in [10,20,50]:
        bars['ema4_'+str(n)]=bars.close.groupby(groups).transform(lambda s:s.ewm(span=n,adjust=False,min_periods=n).mean())
    bars['trend4']=(bars.close>bars.ema4_50)&(bars.ema4_20>bars.ema4_50)&(bars.ema4_50>bars.ema4_50.shift(6))
    bars['volume4_ratio']=bars.volume/bars.volume.rolling(12).median().shift()
    bars['close4']=bars.close;bars['open4']=bars.open
    bars['clv4']=(bars.close-bars.low)/(bars.high-bars.low).replace(0,np.nan)
    for n in [4,6,12]:
        bars['channel4_high_'+str(n)]=bars.high.rolling(n).max().shift()
        bars['channel4_low_'+str(n)]=bars.low.rolling(n).min().shift()
    columns=[c for c in bars if c not in {'open','high','low','close','volume','count'}]
    ready=bars[columns].copy();ready['available']=ready.index+pd.Timedelta(hours=4)
    ready=ready.reset_index(drop=True)
    left=pd.DataFrame({'available':f.date+pd.Timedelta(hours=1)})
    joined=pd.merge_asof(left,ready,on='available',direction='backward',tolerance=pd.Timedelta(hours=3))
    for c in columns:f[c]=joined[c].to_numpy()
    return f


def _frame(raw):
    f = raw.copy().sort_values('date').reset_index(drop=True)
    f['date'] = pd.to_datetime(f.date, utc=True).dt.as_unit('ns')
    assert not f.date.duplicated().any()
    return f


def indicators(raw):
    f = _frame(raw)
    continuous = f.date.diff().eq(pd.Timedelta(hours=1))
    groups = (~continuous).cumsum()
    f['age'] = f.groupby(groups).cumcount()+1
    for span in [9,21,55,200]:
        f['ema'+str(span)] = f.close.groupby(groups).transform(
            lambda s: s.ewm(span=span, adjust=False, min_periods=span).mean())
    prior = f.close.shift().where(continuous)
    tr = pd.concat([f.high-f.low,(f.high-prior).abs(),(f.low-prior).abs()],axis=1).max(axis=1)
    f['atr'] = tr.groupby(groups).transform(lambda s:s.ewm(alpha=1/14,adjust=False,min_periods=14).mean())
    f['tr'] = tr
    delta = f.close.diff().where(continuous)
    gain = delta.clip(lower=0).groupby(groups).transform(lambda s:s.ewm(alpha=1/7,adjust=False,min_periods=7).mean())
    loss = (-delta.clip(upper=0)).groupby(groups).transform(lambda s:s.ewm(alpha=1/7,adjust=False,min_periods=7).mean())
    f['rsi7'] = 100*gain/(gain+loss)
    for n in [3,4,6,24,72,168]:
        f['roc'+str(n)] = f.close/f.close.groupby(groups).shift(n)-1
    f['quote24'] = (f.close*f.volume).rolling(24,min_periods=24).sum()
    f['volume_ratio'] = f.volume/f.volume.rolling(24,min_periods=24).median().shift()
    f['clv'] = (f.close-f.low)/(f.high-f.low).replace(0,np.nan)
    f['rs'] = f.roc72/(f.atr/f.close).replace(0,np.nan)
    f['healthy'] = (f.close>f.ema200)&(f.ema55>f.ema200)&(f.ema200>f.ema200.shift(24))
    day=f.date.dt.floor('D')
    daily=f.assign(day=day).groupby('day').agg(high=('high','max'),low=('low','min'),close=('close','last'))
    prior=daily.shift()
    dr=pd.concat([prior.high.rolling(5).max()-prior.close.rolling(5).min(),
                  prior.close.rolling(5).max()-prior.low.rolling(5).min()],axis=1).max(axis=1)
    f['dual_range']=day.map(dr)
    f['day_open']=f.groupby(day).open.transform('first')
    return higher_timeframe(f)


def build_context(hourly, p=Parameters(), *, adaptive=False, prepared=None):
    frames = ({pair:indicators(raw) for pair,raw in hourly.items()} if prepared is None else prepared)
    scores = {}; healthy = {}; eligible = {}; leaders={}
    for pair, f in frames.items():
        age_ok = f.age >= p.min_history_hours
        ok = age_ok & f.quote24.ge(p.min_quote_volume_24h)
        scores[pair] = pd.Series(f.rs.where(ok).to_numpy(),index=f.date)
        value=(.6*f.roc168+.4*f.roc72)/(f.atr/f.close)
        leaders[pair]=pd.Series(value.where(ok).to_numpy(),index=f.date)
        healthy[pair] = pd.Series(f.healthy.where(ok).to_numpy(),index=f.date)
        eligible[pair] = pd.Series(ok.to_numpy(),index=f.date)
    rank = pd.DataFrame(scores).rank(axis=1,method='min',ascending=False,pct=True)
    leader_rank=pd.DataFrame(leaders).rank(axis=1,method='min',ascending=False,pct=True)
    breadth = pd.DataFrame(healthy).astype(float).mean(axis=1)
    count = pd.DataFrame(eligible).fillna(False).sum(axis=1)
    btc = frames['BTC/USDT:USDT'].set_index('date').roc4
    result={pair:f.assign(rs_rank=rank[pair].reindex(f.date).to_numpy(),
                          leader_rank=leader_rank[pair].reindex(f.date).to_numpy(),
                          breadth=breadth.reindex(f.date).to_numpy(),
                          btc_roc4=btc.reindex(f.date).to_numpy(),
                          eligible_count=count.reindex(f.date).to_numpy()) for pair,f in frames.items()}
    if adaptive:
        from .lc_adaptive_math import add_scores
        result=add_scores(result,p.fee_per_side)
    return result


def prepare_context(root, pairs, p=Parameters()):
    frames = {pair:pd.read_feather(Path(root)/(pair.replace('/','_').replace(':','_')+'-1h-futures.feather')) for pair in pairs}
    frames=attach_funding(frames,root)
    return build_context(frames,p,adaptive=p.family=='adaptive_impulse')


def features(frame, benchmark_frame, p=Parameters(), *, context, pair):
    if p.signal_direction == 'short':
        return short_features(frame, p, context=context, pair=pair)
    if p.family=='tiered_retest':
        normal=features(frame,benchmark_frame,replace(p,family='expansion_retest' if p.normal_family=='hybrid_retest' else p.normal_family,
            impulse_body_atr=p.normal_body_atr,impulse_volume_ratio=p.normal_volume_ratio,
            volume_min=p.normal_volume_ratio,breakout_hours=p.normal_range_hours,
            funding_filter=p.normal_funding_filter,funding_max_8h=p.normal_funding_max_8h),context=context,pair=pair)
        if p.normal_family=='hybrid_retest':
            funded=features(frame,benchmark_frame,replace(p,family='range_retest',
                impulse_body_atr=1.7,volume_min=2.,breakout_hours=24,setup_max_hours=8,
                funding_filter=True,funding_max_8h=0.),context=context,pair=pair)
            only_funded=funded.fb_long & ~normal.fb_long
            normal.loc[only_funded,'fb_score_long']=funded.loc[only_funded,'fb_score_long']
            normal['fb_long'] |= funded.fb_long
        strong=features(frame,benchmark_frame,replace(p,family='expansion_retest',
            impulse_body_atr=1.7,impulse_volume_ratio=2.),context=context,pair=pair)
        high=strong.fb_long
        normal['fb_long'] |= high
        normal['fb_score_long']=np.where(high,100.+strong.fb_score_long,normal.fb_score_long)
        normal['fb_tier']=np.where(high,'strong','normal')
        normal['fb_risk_scale']=np.where(high,p.strong_risk_scale,p.normal_risk_scale)
        normal['fb_position_gross_cap']=np.where(high,p.strong_gross_cap,p.normal_gross_cap)
        return normal
    raw = _frame(frame)
    f = context[pair].set_index('date').reindex(raw.date).reset_index()
    close, atr = f.close, f.atr
    trend = f.healthy
    market = f.breadth >= .45
    regime = trend if p.regime=='pair' else market if p.regime=='market' else trend & market if p.regime=='both' else pd.Series(True,index=f.index)
    common = (f.age.ge(p.min_history_hours)&f.quote24.ge(p.min_quote_volume_24h)
              &f.rs_rank.le(p.rank_max)&f.eligible_count.ge(15)&atr.gt(0)
              &(atr/close).between(p.atr_min_pct,.06)&regime&f.btc_roc4.le(p.btc_return_max))
    if p.funding_filter:
        common &= f.funding_8h.le(p.funding_max_8h)
    if p.family=='funding_carry':
        # Settled funding atT is observed only in the completedT..T+1hour.
        # The next funding rate is never known or used when making this entry.
        setup=(f.funding_source_time.eq(f.date)&f.funding_8h.le(p.funding_max_8h)
               &(close>f.ema21)&f.roc24.gt(0)&(close>f.open)&f.clv.ge(.55))
    elif p.family=='leader_rotation':
        pullback=(f.high.rolling(24).max()-close)/atr
        setup=((f.date.dt.hour+1).mod(p.entry_every_hours).eq(0)
               &f.leader_rank.le(p.leader_rank_max)&f.roc168.ge(p.leader_min_return)
               &f.roc72.gt(0)&pullback.between(.5,3.)&f.rsi7.between(40,75)
               &(close>f.ema9)&(close>f.open)&f.roc3.gt(-.01))
    elif p.family=='adaptive_impulse':
        setup=(f.adaptive_event&f['adaptive_percentile_'+str(p.adaptive_days)].ge(p.adaptive_quantile)
               &f['adaptive_score_'+str(p.adaptive_days)].ge(p.adaptive_min_score))
    elif p.family == 'reclaim':
        setup = (close>f.ema21)&(close.shift()<=f.ema21.shift())&f.rsi7.rolling(8).min().lt(40)&f.roc72.gt(0)
    elif p.family == 'dip':
        setup = ((close>f.ema9)&(close.shift()<=f.ema9.shift())
                 &f.rsi7.rolling(8).min().lt(35)&f.roc168.gt(0)&(close<f.ema21+atr))
    elif p.family == 'flush':
        washed = ((f.tr>1.8*atr.shift())&(f.close<f.open)&f.rsi7.lt(30)).rolling(4).max().shift().eq(1)
        setup = washed & (close>f.high.shift()) & (close>f.open) & (f.clv>.65)
    elif p.family == 'sweep':
        floor = f.low.rolling(24).min().shift()
        setup = (f.low<floor)&(close>floor)&(f.clv>.7)&(close>f.open)
    elif p.family == 'coil':
        high = f.high.rolling(p.breakout_hours).max().shift()
        low = f.low.rolling(p.breakout_hours).min().shift()
        setup = (close>high)&((high-low)<6*atr)&f.roc72.gt(0)&f.roc24.lt(.15)&(f.clv>.65)
    elif p.family == 'momentum':
        high = f.high.rolling(p.breakout_hours).max().shift()
        setup = (close>high)&f.roc72.gt(0)&f.volume_ratio.gt(1.5)&(f.clv>.7)
    elif p.family in {'impulse','retest'}:
        high = f.high.rolling(p.breakout_hours).max().shift()
        impulse = ((close>high)&((close-f.open)>p.impulse_body_atr*atr)
                   &f.volume_ratio.gt(p.impulse_volume_ratio)&(f.clv>.8))
        if p.family == 'impulse':
            setup = impulse
        else:
            # Last completed impulse remains eligible for four subsequent bars.
            # Only its FIRST positive recovery after an actual lower close fires.
            marker = pd.Series(np.arange(len(f)), index=f.index).where(impulse).ffill().shift()
            impulse_high = f.high.where(impulse).ffill().shift()
            impulse_mid = ((f.open+close)/2).where(impulse).ffill().shift()
            age = np.arange(len(f))-marker
            retrace = (f.low<impulse_high-.3*atr)&(f.low>impulse_mid-.3*atr)
            setup = age.between(1,4)&retrace&(close>f.open)&(close>close.shift())&(f.clv>.6)
            # Repeated positive bars of the same impulse cannot emit repeatedly.
            first = setup.groupby(marker).cumsum().eq(1)
            setup &= first
    elif p.family in {'panic_rebound','trend_oversold'}:
        if p.family=='panic_rebound':
            shock=(f.tr>p.impulse_body_atr*atr.shift())&(close<f.open)&f.rsi7.lt(p.panic_rsi)
        else:
            shock=(f.low<f.ema21-p.stretch_atr*atr)&f.rsi7.lt(p.panic_rsi)
        marker=pd.Series(np.arange(len(f)),index=f.index).where(shock).ffill().shift()
        age=np.arange(len(f))-marker
        setup=(age.between(1,6)&(close>close.shift())&(close>f.open)&(f.low>=f.low.shift())&f.clv.ge(.6))
        setup &= setup.groupby(marker).cumsum().eq(1)
    elif p.family in {'funding_breakout','funding_reclaim','range_retest'}:
        high=f.high.rolling(p.breakout_hours).max().shift()
        low=f.low.rolling(p.breakout_hours).min().shift()
        impulse=((close>high)&((close-f.open)>p.impulse_body_atr*atr)
                 &f.volume_ratio.ge(p.volume_min)&f.clv.ge(.75))
        if p.family=='funding_breakout':
            setup=impulse
        elif p.family=='funding_reclaim':
            setup=((close>f.ema21)&(close.shift()<=f.ema21.shift())&f.rsi7.rolling(12).min().lt(p.pullback_rsi)
                   &(close>f.open)&f.volume_ratio.ge(p.volume_min)&f.clv.ge(.7))
        else:
            impulse &= (high-low)/atr<p.range_max_atr
            marker=pd.Series(np.arange(len(f)),index=f.index).where(impulse).ffill().shift()
            anchor=close.where(impulse).ffill().shift()
            peak=f.high.where(impulse).ffill().shift()
            age=np.arange(len(f))-marker
            setup=(age.between(p.retest_min_hours,p.setup_max_hours)&(f.low<peak-.3*atr)
                   &(close>anchor-atr)&(close>f.open)&(close>close.shift())&f.clv.ge(.6))
            setup &= setup.groupby(marker).cumsum().eq(1)
    elif p.family in {'expansion','expansion_retest','session_retest','second_leg'}:
        if p.family=='session_retest':
            period=f.date.dt.floor(str(p.session_hours)+'h')
            bars=f.groupby(period).agg(open=('open','first'),high=('high','max'),low=('low','min'),close=('close','last'))
            prior=bars.shift();n=p.session_lookback
            dual=pd.concat([prior.high.rolling(n).max()-prior.close.rolling(n).min(),
                            prior.close.rolling(n).max()-prior.low.rolling(n).min()],axis=1).max(axis=1)
            f['session_range']=period.map(dual)
            f['session_open']=f.groupby(period).open.transform('first')
            active_range=f.session_range
            band=f.session_open+p.band_k*active_range
        else:
            active_range=f.dual_range
            band=f.day_open+p.band_k*active_range
        expansion=((close>band)&(close.shift()<=band)&((close-f.open)>p.impulse_body_atr*atr)
                   &(active_range/atr<p.range_max_atr)&f.volume_ratio.gt(p.impulse_volume_ratio)
                   &((close-band)/atr>.3)&(f.clv>.75))
        if p.family=='expansion':
            setup=expansion
        else:
            marker=pd.Series(np.arange(len(f)),index=f.index).where(expansion).ffill().shift()
            peak=f.high.where(expansion).ffill().shift()
            anchor=f.close.where(expansion).ffill().shift()
            age=np.arange(len(f))-marker
            reference = f.high.shift() if p.retest_confirm_high else close.shift()
            if p.family=='second_leg':
                recent_high=f.high.rolling(p.breakout_hours).max().shift()
                recent_low=f.low.rolling(p.breakout_hours).min().shift()
                setup=(age.between(p.retest_min_hours,p.setup_max_hours)&(close>peak)&(close>recent_high)
                       &(recent_low>anchor-2*atr)&((recent_high-recent_low)/atr<p.squeeze_atr)
                       &(close>f.open)&f.clv.ge(.65))
            else:
                setup=age.between(p.retest_min_hours,6)&(f.low<peak-.3*atr)&(close>anchor-atr)&(close>f.open)&(close>reference)
            setup &= setup.groupby(marker).cumsum().eq(1)
    else:
        trend4=f.trend4.eq(True)
        high4=f['channel4_high_'+str(p.channel_bars)]
        low4=f['channel4_low_'+str(p.channel_bars)]
        just_closed=f.date.dt.hour.mod(4).eq(3)
        launch=(just_closed&trend4&(f.close4>high4)&(f.close4>f.open4)
                &f.volume4_ratio.ge(p.volume_min)&f.clv4.ge(.65))
        extended=(close-f.ema4_20)/f.atr4
        if p.family=='four_launch':
            setup=launch&extended.lt(p.max_extension_atr)
        elif p.family=='four_retest':
            marker=pd.Series(np.arange(len(f)),index=f.index).where(launch).ffill().shift()
            anchor=high4.where(launch).ffill().shift()
            age=np.arange(len(f))-marker
            setup=(trend4&age.between(p.retest_min_hours,p.setup_max_hours)
                   &(f.low<anchor+.35*f.atr4)&(close>anchor)&(close>f.open)
                   &(close>close.shift())&f.clv.ge(.6)&extended.lt(p.max_extension_atr))
            setup &= setup.groupby(marker).cumsum().eq(1)
        elif p.family=='contraction':
            high=f.high.rolling(p.breakout_hours).max().shift()
            low=f.low.rolling(p.breakout_hours).min().shift()
            setup=(trend4&(close>high)&((high-low)/f.atr4<p.squeeze_atr)
                   &f.volume_ratio.ge(p.volume_min)&f.clv.ge(.7)
                   &extended.lt(p.max_extension_atr))
        elif p.family=='trend_correction':
            reset=f.rsi7.rolling(12).min().lt(p.pullback_rsi)
            touch=f.low.rolling(8).min()<f.ema4_20+.25*f.atr4
            setup=(trend4&reset&touch&(close>f.ema9)&(close.shift()<=f.ema9.shift())
                   &(close>f.open)&f.clv.ge(.6)&extended.lt(p.max_extension_atr))
        else:
            setup=(trend4&f.btc_roc4.between(-.02,0)&f.roc72.gt(0)
                   &f.rsi7.rolling(8).min().lt(p.pullback_rsi)&(close>f.high.shift())
                   &(close>f.ema9)&f.clv.ge(.7)&extended.lt(p.max_extension_atr))
    # A single structural stop can reject an overextended confirmation bar.
    risk_atr=f.atr4 if p.stop_timeframe=='4h' else atr
    structural = f.low-.25*risk_atr
    stop = close-p.stop_atr*risk_atr
    if p.family in {'sweep','flush'}:
        stop = pd.concat([stop,structural],axis=1).max(axis=1)
    f['fb_long'] = (common&setup&((close-stop)/risk_atr).between(.6,3.5)).fillna(False)
    f['fb_short'] = False
    f['fb_valid'] = (f.age>=200)&atr.gt(0)&close.gt(0)
    if p.family=='leader_rotation' and p.exit_rank_max<1:
        f['fb_valid'] &= f.leader_rank.le(p.exit_rank_max)&(f.ema55>f.ema200)
    # Position validity is independent of future signals: new setups cannot
    # reset an existing stop or invalidate an older position retrospectively.
    f['fb_box_id'] = 0
    f['fb_atr'] = risk_atr
    f['fb_fixed_stop'] = stop
    f['fb_signal_close'] = close
    f['fb_score_long'] = (1-f.rs_rank)*10+f.clv.clip(0,1)
    if p.family in {'expansion','expansion_retest','session_retest','second_leg'}:
        f['fb_score_long'] = 20-active_range/atr+f.clv.clip(0,1)*.1
    elif p.score_style=='compression':
        f['fb_score_long']=20-(f['channel4_high_'+str(p.channel_bars)]-f['channel4_low_'+str(p.channel_bars)])/f.atr4+f.clv.clip(0,1)*.1
    elif p.score_style=='recovery':
        f['fb_score_long']=10-(close-f.ema4_20)/f.atr4+(1-f.rs_rank)
    elif p.score_style=='funding':
        f['fb_score_long']=(-f.funding_8h*10000).clip(-5,10)+(1-f.rs_rank)*2+f.clv.clip(0,1)
    elif p.score_style=='oversold':
        f['fb_score_long']=(f.ema21-close)/atr+f.clv.clip(0,1)
    if p.family=='adaptive_impulse':
        f['fb_score_long']=f['adaptive_score_'+str(p.adaptive_days)]
    elif p.family=='leader_rotation':
        f['fb_score_long']=(.6*f.roc168+.4*f.roc72)/(atr/close)
    f['fb_score_short'] = 0.
    return f


def entry_plan(row, rate, side, p=Parameters()):
    if side != (-1 if p.signal_direction=='short' else 1) or row is None:
        return None
    try:
        atr, stop, signal = (float(row[k]) for k in ['fb_atr','fb_fixed_stop','fb_signal_close'])
    except (KeyError,ValueError,TypeError):
        return None
    if not all(math.isfinite(x) and x>0 for x in [rate,atr,stop,signal]):
        return None
    distance = side*(rate-stop)
    if not .5*atr <= distance <= 3.6*atr or abs(rate-signal)> .75*atr:
        return None
    return dict(stop=stop,target=rate+side*p.target_r*distance,atr=atr,box_id=0)


def advance_stop(stop, peak, entry, initial_distance, atr, close, side, p=Parameters()):
    assert side in {-1,1}
    peak = max(peak,side*close)
    signed_entry=side*entry
    signed_stop=side*stop
    if peak-signed_entry >= p.activation_r*initial_distance:
        signed_stop = max(signed_stop,peak-p.trail_atr*atr)
    if peak-signed_entry >= p.floor_activation_r*initial_distance:
        signed_stop = max(signed_stop,signed_entry+(peak-signed_entry)*p.floor_keep_fraction)
    if peak-signed_entry >= p.break_even_r*initial_distance:
        # Covers the modelled entry/exit fees plus a small profit buffer;
        # gaps, funding and real slippage can still turn a stop into a loss.
        fee_price=entry*(1+side*p.fee_per_side)/(1-side*p.fee_per_side)
        signed_stop=max(signed_stop,side*fee_price+.05*initial_distance)
    return float(side*signed_stop),float(peak)


def parameters_for_tier(p, tier):
    """Freeze exit parameters by the ENTRY tier, never by a future signal."""
    if tier != 'normal':
        return p
    fields=['exit_style','activation_r','trail_atr','hold_hours','target_r',
            'floor_activation_r','floor_keep_fraction','break_even_r','failure_hours','failure_max_r']
    changes={name:getattr(p,'normal_'+name) for name in fields if getattr(p,'normal_'+name) is not None}
    return replace(p,**changes)


def short_features(frame, p, *, context, pair):
    """Direct bearish mirror on real prices; no future label or price inversion."""
    raw=_frame(frame)
    f=context[pair].set_index('date').reindex(raw.date).reset_index()
    close,atr=f.close,f.atr
    bearish=(close<f.ema200)&(f.ema55<f.ema200)&(f.ema200<f.ema200.shift(24))
    common=(f.age.ge(p.min_history_hours)&f.quote24.ge(p.min_quote_volume_24h)
            &f.eligible_count.ge(15)&atr.gt(0)&(atr/close).between(p.atr_min_pct,.06)
            &bearish&f.btc_roc4.ge(-p.btc_return_max))
    band=f.day_open-p.band_k*f.dual_range
    def setup(body, volume):
        impulse=((close<band)&(close.shift()>=band)&((f.open-close)>body*atr)
                 &(f.dual_range/atr<p.range_max_atr)&f.volume_ratio.gt(volume)
                 &((band-close)/atr>.3)&(f.clv<.25))
        marker=pd.Series(np.arange(len(f)),index=f.index).where(impulse).ffill().shift()
        trough=f.low.where(impulse).ffill().shift()
        anchor=close.where(impulse).ffill().shift()
        age=np.arange(len(f))-marker
        event=(age.between(p.retest_min_hours,6)&(f.high>trough+.3*atr)
               &(close<anchor+atr)&(close<f.open)&(close<close.shift()))
        return (common&event&event.groupby(marker).cumsum().eq(1)).fillna(False)
    strong=setup(1.7,2.)
    normal=setup(p.normal_body_atr,p.normal_volume_ratio)
    signal=strong|normal if p.family=='tiered_retest' else setup(p.impulse_body_atr,p.impulse_volume_ratio)
    f['fb_long']=False;f['fb_short']=signal
    f['fb_valid']=(f.age>=200)&atr.gt(0)&close.gt(0)
    f['fb_box_id']=0;f['fb_atr']=atr;f['fb_fixed_stop']=close+p.stop_atr*atr;f['fb_signal_close']=close
    f['fb_score_long']=0.
    f['fb_score_short']=20-f.dual_range/atr+(1-f.clv.clip(0,1))*.1+strong.astype(float)*100
    f['fb_tier']=np.where(strong,'strong','normal')
    f['fb_risk_scale']=np.where(strong,p.strong_risk_scale,p.normal_risk_scale)
    f['fb_position_gross_cap']=np.where(strong,p.strong_gross_cap,p.normal_gross_cap)
    return f
