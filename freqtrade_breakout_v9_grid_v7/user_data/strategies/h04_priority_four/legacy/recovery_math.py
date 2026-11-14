"""Causal dual-side recovery hypotheses. All entry features use completed hours."""
from dataclasses import dataclass, replace
import math
from pathlib import Path
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Parameters:
    family: str = 'pullback'
    regime: str = 'trend'
    trend_span: int = 144
    fast_span: int = 24
    depth_atr: float = .8
    min_clv: float = .55
    rsi_level: float = 45.
    stop_atr: float = 3.
    target_atr: float = 1.5
    hold_hours: int = 36
    cooldown_hours: int = 3
    min_atr_fraction: float = .004
    max_atr_fraction: float = .04
    min_volume_ratio: float = .5
    fee_per_side: float = .0008
    exit_style: str = 'target'
    failure_hours: float = 1e9
    failure_max_r: float = 0.
    shared_risk_fraction: float | None = None
    signal_direction: str = 'both'
    sweep_hours: int = 12
    band_deviations: float = 2.
    slope_hours: int = 24
    max_efficiency: float = .35
    require_benchmark: bool = False
    rank_max: float = 1.
    min_quote_volume: float = 0.
    min_history_hours: int = 168
    impulse_atr: float = .8
    score_style: str = 'depth'
    efficiency_min: float = 0.
    persistence_min: float = 0.
    adaptive_days: int = 180
    adaptive_quantile: float = .9
    adaptive_min_score: float = 0.
    fast_rsi_period: int = 3
    entry_offset_atr: float = 0.
    limit_penetration_atr: float = .05
    limit_ttl_minutes: int = 10
    market_breadth_min: float = 0.
    entry_every_hours: int = 6
    guard_activation_atr: float = .8
    guard_keep: float = .25
    direction_overrides: dict | None = None

    def __post_init__(self):
        assert self.family in {'pullback','band_reentry','range_reversion','sweep','rsi_recovery','continuation','impulse_retest','adaptive_continuation','dip_direct','exhaustion','quality_reentry'}
        assert self.regime in {'trend','bounded','range','none'}
        assert 0 < self.target_atr <= self.stop_atr <= 6
        assert self.hold_hours > 0 and self.cooldown_hours >= 0
        assert self.signal_direction in {'both','long','short'}


def rsi(series, period):
    change=series.diff()
    up=change.clip(lower=0).ewm(alpha=1/period,adjust=False,min_periods=period).mean()
    down=(-change.clip(upper=0)).ewm(alpha=1/period,adjust=False,min_periods=period).mean()
    return 100*up/(up+down).replace(0,np.nan)


def build_context(hourly,p=None):
    momentum={};above={};allowed={}
    for pair,frame in hourly.items():
        f=frame.set_index(pd.to_datetime(frame.date,utc=True));c=f.close
        tr=pd.concat([f.high-f.low,(f.high-c.shift()).abs(),(f.low-c.shift()).abs()],axis=1).max(axis=1)
        atr=tr.ewm(alpha=1/14,adjust=False,min_periods=50).mean()
        eligible=(c*f.volume).rolling(24).sum().ge(5_000_000)&c.shift(720).notna()
        momentum[pair]=(c.pct_change(72)/(atr/c)).where(eligible)
        above[pair]=c.gt(c.ewm(span=55,adjust=False,min_periods=55).mean())&eligible
        allowed[pair]=eligible
    rank=pd.DataFrame(momentum).rank(axis=1,pct=True,ascending=False)
    breadth=(pd.DataFrame(above).sum(axis=1)/pd.DataFrame(allowed).sum(axis=1).replace(0,np.nan)).rolling(24,min_periods=24).mean()
    context={pair:pd.DataFrame(dict(rank=rank[pair],breadth=breadth)) for pair in hourly}
    if p is not None and p.family=='adaptive_continuation':
        from .recovery_adaptive import add_scores
        context=add_scores(context,hourly,p,features)
    return context


def prepare_context(root,pairs,p):
    hourly={pair:pd.read_feather(Path(root)/(pair.replace('/','_').replace(':','_')+'-1h-futures.feather')) for pair in pairs}
    return build_context(hourly,p)


def features(hourly, benchmark, p, context=None, pair=None):
    if p.direction_overrides:
        long=features(hourly,benchmark,parameters_for_tier(p,'long'),context,pair)
        short=features(hourly,benchmark,parameters_for_tier(p,'short'),context,pair)
        # ATR has the same fixed causal definition for both entry families.
        pd.testing.assert_series_equal(long.recovery_atr,short.recovery_atr)
        long['fb_short']=short.fb_short
        long['fb_score_short']=short.fb_score_short
        conflict=long.fb_long&long.fb_short
        long.loc[conflict,['fb_long','fb_short']]=False
        long['fb_tier']=np.where(long.fb_short,'short','long')
        long['fb_valid']=long.fb_valid|short.fb_valid
        return long
    f=hourly.copy().reset_index(drop=True)
    f['date']=pd.to_datetime(f.date,utc=True).dt.as_unit('ns')
    assert f.date.is_monotonic_increasing and not f.date.duplicated().any()
    c,o,h,l=f.close,f.open,f.high,f.low
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    atr=tr.ewm(alpha=1/14,adjust=False,min_periods=50).mean()
    fast=c.ewm(span=p.fast_span,adjust=False,min_periods=p.fast_span).mean()
    slow=c.ewm(span=p.trend_span,adjust=False,min_periods=p.trend_span).mean()
    momentum=slow-slow.shift(p.slope_hours)
    efficiency=c.diff(72).abs()/c.diff().abs().rolling(72).sum()
    clv=(c-l)/(h-l).replace(0,np.nan)
    strength=rsi(c,14);fast_rsi=rsi(c,p.fast_rsi_period)
    volume=f.volume/f.volume.rolling(24,min_periods=24).mean().shift()
    continuous=(f.date-f.date.shift(168)).dt.total_seconds()==168*3600
    valid=(continuous & atr.gt(0) & slow.notna() & c.gt(0))
    allowed=valid & (atr/c).between(p.min_atr_fraction,p.max_atr_fraction) & volume.ge(p.min_volume_ratio)
    allowed &= p.target_atr*atr/c >= 4*p.fee_per_side
    allowed &= (c*f.volume).rolling(24).sum().ge(p.min_quote_volume)&c.shift(p.min_history_hours).notna()
    rank_source=context[pair]['rank'] if context is not None and isinstance(context[pair],pd.DataFrame) else context[pair] if context is not None else None
    ranks=f.date.map(rank_source) if rank_source is not None else pd.Series(.5,index=f.index)
    signal={};score={}
    for side,name in [(1,'long'),(-1,'short')]:
        directional_clv=clv if side==1 else 1-clv
        directional_rsi=strength if side==1 else 100-strength
        directional_fast=fast_rsi if side==1 else 100-fast_rsi
        depth=side*(fast-c)/atr
        improvement=(side*(c-c.shift())).gt(0)
        regime=pd.Series(True,index=f.index)
        if p.regime=='trend':regime=(side*(c-slow)>0)&(side*momentum>0)
        elif p.regime=='bounded':regime=(side*(c-slow)>-2*atr)&(side*momentum>-atr)
        elif p.regime=='range':regime=efficiency.le(p.max_efficiency)
        rank=ranks if side==1 else 1-ranks
        if p.rank_max<1:regime &= rank.le(p.rank_max)
        if p.market_breadth_min>0:
            breadth=f.date.map(context[pair]['breadth'])
            regime &= (breadth if side==1 else 1-breadth).ge(p.market_breadth_min)
        regime &= efficiency.ge(p.efficiency_min)
        if p.persistence_min>0:regime &= (side*(c-slow)>0).astype(float).rolling(24).mean().ge(p.persistence_min)
        if p.require_benchmark:
            b=benchmark.copy();bc=b.close
            bm=bc.ewm(span=p.trend_span,adjust=False,min_periods=p.trend_span).mean()
            permitted=side*(bc-bm)>0
            lookup=pd.Series(permitted.to_numpy(),index=pd.to_datetime(b.date,utc=True))
            regime &= f.date.map(lookup).fillna(False)
        confirmation=(directional_clv>=p.min_clv)
        if p.family=='pullback':
            touch=(side*(fast-(l if side==1 else h))/atr>=p.depth_atr)
            setup=touch & directional_rsi.le(p.rsi_level) & improvement
        elif p.family=='range_reversion':
            setup=depth.ge(p.depth_atr) & directional_rsi.le(p.rsi_level) & improvement
        elif p.family=='band_reentry':
            mean=c.rolling(24).mean(); std=c.rolling(24).std(ddof=0)
            band=mean-side*p.band_deviations*std
            setup=(side*(c.shift()-band.shift())<0)&(side*(c-band)>0)
        elif p.family=='sweep':
            boundary=(l.rolling(p.sweep_hours).min() if side==1 else h.rolling(p.sweep_hours).max()).shift()
            extreme=l if side==1 else h
            setup=(side*(extreme-boundary)<0)&(side*(c-boundary)>0)
        elif p.family=='quality_reentry':
            setup=(side*c.pct_change(168)>0)&(side*(c-fast)/atr<=p.depth_atr)&((f.date.dt.hour+1)%p.entry_every_hours==0)
            confirmation=pd.Series(True,index=f.index)
        elif p.family=='dip_direct':
            setup=directional_fast.lt(p.rsi_level)&(side*(c-fast)<0)
            confirmation=directional_clv.le(1-p.min_clv)
        elif p.family=='exhaustion':
            setup=(side*(c-o)/atr<-p.impulse_atr)&depth.ge(p.depth_atr)
            confirmation=directional_clv.le(1-p.min_clv)
        elif p.family=='rsi_recovery':
            setup=directional_fast.shift().lt(p.rsi_level)&directional_fast.gt(directional_fast.shift())&improvement
        elif p.family in {'continuation','adaptive_continuation'}:
            boundary=(h.rolling(6).max() if side==1 else l.rolling(6).min()).shift()
            setup=((side*(c-o)/atr).between(p.impulse_atr,2.5)&(side*(c-boundary)>0))
        else:
            impulse=((side*(c-o)/atr)>=p.impulse_atr)&volume.ge(1.5)
            recent=impulse.shift().rolling(6,min_periods=6).max().eq(1)
            setup=recent & (side*(fast-c)/atr).between(-1.,.5) & improvement
        signal[name]=(allowed&regime&setup&confirmation).fillna(False)
        score[name]=(depth.clip(-5,5)+directional_clv+(.5-directional_rsi/100)).fillna(-100.)
        if p.score_style=='rank':score[name]=((1-rank)*10+directional_clv).fillna(-100.)
        if p.family=='adaptive_continuation':
            predicted=f.date.map(context[pair]['score_'+name]);quantile=f.date.map(context[pair]['percentile_'+name])
            signal[name] &= predicted.gt(p.adaptive_min_score)&quantile.ge(p.adaptive_quantile)
            score[name]=predicted.fillna(-100.)
    if p.signal_direction=='long':signal['short'] &= False
    if p.signal_direction=='short':signal['long'] &= False
    conflict=signal['long']&signal['short']
    signal['long'] &= ~conflict; signal['short'] &= ~conflict
    f['fb_valid']=valid.fillna(False);f['fb_box_id']=0
    f['fb_long']=signal['long'];f['fb_short']=signal['short']
    f['fb_score_long']=score['long'];f['fb_score_short']=score['short']
    f['recovery_atr']=atr;f['recovery_fast']=fast;f['recovery_slow']=slow
    f['recovery_rsi']=strength;f['recovery_efficiency']=efficiency
    f['fb_tier']='standard';f['fb_risk_scale']=1.;f['fb_position_gross_cap']=1.
    return f


def parameters_for_tier(p,tier):
    if p.direction_overrides:
        return replace(p,direction_overrides=None,**p.direction_overrides.get(tier,{}))
    return p


def advance_stop(stop,peak,entry,initial_distance,atr,close,side,p):
    peak=max(peak,side*close)
    excursion=peak-side*entry
    if excursion>=p.guard_activation_atr*atr:
        cost=p.fee_per_side+.0002
        breakeven=(entry*(1+cost)/(1-cost) if side==1 else entry*(1-cost)/(1+cost))
        protected=max(p.guard_keep*excursion,side*(breakeven-entry)+entry*.0001)
        # A cost-covering stop cannot be armed beyond the observed favorable
        # excursion. Wait for enough movement instead of creating such a stop.
        if protected < excursion:
            stop=side*max(side*stop,side*entry+protected)
    return stop,peak


def entry_plan(row, rate, side, p):
    if row is None or not bool(row.get('fb_valid',False)) or side not in {-1,1}:return None
    atr=float(row['recovery_atr']);close=float(row['close'])
    if not all(math.isfinite(x) and x>0 for x in [rate,atr,close]):return None
    if abs(rate-close)>max(.5,p.entry_offset_atr+.05)*atr:return None
    stop=rate-side*p.stop_atr*atr;target=rate+side*p.target_atr*atr
    if stop<=0 or target<=0 or p.stop_atr*atr/rate>=.12:return None
    return dict(stop=stop,target=target,atr=atr,box_id=0)
