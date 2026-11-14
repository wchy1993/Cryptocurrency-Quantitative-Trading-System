"""Entry-state experiments on retained V1; no fitted dates/assets or exit tuning."""
from dataclasses import dataclass,replace
import numpy as np
import pandas as pd
from . import structural_retest_math as retained
from . import long_signal_math as original

@dataclass(frozen=True)
class Parameters(retained.Parameters):
    v2_mode: str = 'v1'
    qualified_scope: str = 'strong'
    pullback_evidence: str = 'same_bar'
    entry_confirmation: str = 'close'
    normal_gate: str = 'none'
    strong_gate: str = 'none'
    late_priority: bool = True
    def __post_init__(self):
        super().__post_init__()
        assert self.v2_mode in {'v1','qualified','gate','strong_only','demote','late_normal'}
        assert self.qualified_scope in {'strong','both'}
        assert self.pullback_evidence in {'same_bar','prior_bar'}
        assert self.entry_confirmation in {'close','high'}
        assert self.normal_gate in {'none','weak_momentum','weak_relative','buying_balance','trend_slope','sellers_dominant','weighted_cost'}
        assert self.strong_gate in {'none','retrace','climax','rejection','weighted_cost'}

attach_funding=retained.attach_funding
build_context=retained.build_context
prepare_context=retained.prepare_context
entry_plan=retained.entry_plan
advance_stop=retained.advance_stop
parameters_for_tier=retained.parameters_for_tier

def launch_mask(f,p,strong):
    band=f.day_open+p.band_k*f.dual_range
    body,volume=(1.7,2.) if strong else (p.normal_body_atr,p.normal_volume_ratio)
    launch=(f.close>band)&(f.close.shift()<=band)&((f.close-f.open)/f.atr>body)&(f.dual_range/f.atr<p.range_max_atr)
    return launch&f.volume_ratio.gt(volume)&((f.close-band)/f.atr>.3)&f.clv.gt(.75)

def setup_cost(f,p,strong):
    launch=launch_mask(f,p,strong)
    marker=pd.Series(np.arange(len(f)),index=f.index).where(launch).ffill().shift()
    value=(f.high+f.low+f.close)/3*f.volume
    cost=value.groupby(marker).cumsum()+value.where(launch).ffill().shift()
    volume=f.volume.groupby(marker).cumsum()+f.volume.where(launch).ffill().shift()
    return cost/volume.replace(0,np.nan)

def normal_quality(f,kind,p=None):
    if kind=='none':return pd.Series(True,index=f.index)
    if kind=='weak_momentum':return f.breadth.ge(.5)|(f.roc24.gt(0)&f.ema21.gt(f.ema21.shift(6)))
    if kind=='weak_relative':return f.breadth.ge(.5)|(f.rs_rank.le(.25)&f.roc24.gt(0))
    if kind=='trend_slope':return f.ema21.gt(f.ema55)&f.ema21.gt(f.ema21.shift(6))
    if kind=='weighted_cost':return f.close.ge(setup_cost(f,p,False))
    bought=f.volume.where(f.close>f.open,0.).rolling(6,min_periods=6).sum()
    total=f.volume.rolling(6,min_periods=6).sum()
    return bought.ge((1/3 if kind=='sellers_dominant' else .5)*total)

def strong_quality(f,p):
    if p.strong_gate=='none':return pd.Series(True,index=f.index)
    if p.strong_gate=='weighted_cost':return f.close.ge(setup_cost(f,p,True))
    if p.strong_gate=='rejection':return ~((f.high-f.close).gt(2*(f.close-f.open))&f.clv.lt(.5))
    launch=launch_mask(f,p,True)
    if p.strong_gate=='climax':
        stretched=((f.close-f.ema21)/f.atr).where(launch).ffill().shift()
        launch_volume=f.volume_ratio.where(launch).ffill().shift()
        return ~(stretched.gt(4)&launch_volume.gt(5)&f.breadth.lt(.5))
    marker=pd.Series(np.arange(len(f)),index=f.index).where(launch).ffill().shift()
    peak=f.high.where(launch).ffill().shift();low=f.low.groupby(marker).cummin()
    width=(f.high-f.low).where(launch).ffill().shift()
    return (peak-low).le(.8*width)

def retest_events(f,p,strong):
    launch=launch_mask(f,p,strong)
    marker=pd.Series(np.arange(len(f)),index=f.index).where(launch).ffill().shift()
    peak=f.high.where(launch).ffill().shift()
    anchor=f.close.where(launch).ffill().shift()
    age=np.arange(len(f))-marker
    low=f.low.groupby(marker).cummin()
    touch=f.low.lt(peak-.3*f.atr)
    if p.pullback_evidence=='prior_bar':
        # Prior lows only; never invent the order of events within an hour.
        touch=low.groupby(marker).shift().lt(peak-.3*f.atr)
    reference=f.high.shift() if p.entry_confirmation=='high' else f.close.shift()
    setup=age.between(p.retest_min_hours,6)&touch&(f.close>anchor-f.atr)&(f.close>f.open)&(f.close>reference)
    common=(f.age.ge(p.min_history_hours)&f.quote24.ge(p.min_quote_volume_24h)&f.rs_rank.le(p.rank_max)
            &f.eligible_count.ge(15)&f.atr.gt(0)&(f.atr/f.close).between(p.atr_min_pct,.06)
            &f.healthy&f.btc_roc4.le(p.btc_return_max))
    if strong:
        setup &= f.volume_ratio.ge(1.)
        setup &= strong_quality(f,p)
    else:setup &= normal_quality(f,p.normal_gate,p)
    # Qualification precedes one-shot consumption. An unqualified rebound does
    # not consume the setup; expiry stays at the original six-hour maximum.
    eligible=(setup&common).fillna(False)
    return eligible&eligible.groupby(marker).cumsum().eq(1)

def assign_tier(f,strong,p):
    f['fb_tier']=np.where(strong,'strong','normal')
    f['fb_risk_scale']=np.where(strong,p.strong_risk_scale,p.normal_risk_scale)
    f['fb_position_gross_cap']=np.where(strong,p.strong_gross_cap,p.normal_gross_cap)
    # The original compression score, with the same strong-tier priority.
    score=20-f.dual_range/f.atr+f.clv.clip(0,1)*.1
    f['fb_score_long']=np.where(strong,100.+score,score)
    return f

def features(frame,benchmark_frame,p=Parameters(),*,context,pair):
    f=retained.features(frame,benchmark_frame,p,context=context,pair=pair)
    if p.v2_mode=='v1':return f
    if p.v2_mode=='strong_only':
        f['fb_long'] &= f.fb_tier.eq('strong');return f
    if p.v2_mode=='demote':
        raw=original.features(frame,benchmark_frame,p,context=context,pair=pair)
        weak=raw.fb_long&raw.fb_tier.eq('strong')&raw.volume_ratio.lt(1.)
        f['fb_long'] |= weak
        return assign_tier(f,f.fb_tier.eq('strong')&~weak,p)
    if p.v2_mode=='gate':
        f['fb_long'] &= (f.fb_tier.eq('strong')|normal_quality(f,p.normal_gate,p))
        f['fb_long'] &= (f.fb_tier.ne('strong')|strong_quality(f,p))
        return f
    if p.v2_mode=='late_normal':
        retained_signal=f.fb_long.copy()
        f['fb_long'] &= (f.fb_tier.eq('strong')|normal_quality(f,p.normal_gate,p))
        f['fb_long'] &= (f.fb_tier.ne('strong')|strong_quality(f,p))
        extra=(retest_events(f,p,True)&~retained_signal&normal_quality(f,p.normal_gate,p)).fillna(False)
        f['fb_long'] |= extra
        f.loc[extra,'fb_tier']='normal'
        f.loc[extra,'fb_risk_scale']=p.normal_risk_scale
        f.loc[extra,'fb_position_gross_cap']=p.normal_gross_cap
        score=20-f.dual_range/f.atr+f.clv.clip(0,1)*.1
        f.loc[extra,'fb_score_long']=score.loc[extra]*(.1 if p.late_priority else 1.)
        f['v2_late_normal']=extra
        return f
    strong=retest_events(f,p,True)
    if p.qualified_scope=='both':normal=retest_events(f,p,False)
    else:normal=f.fb_long&f.fb_tier.eq('normal')&normal_quality(f,p.normal_gate,p)
    f['fb_long']=(strong|normal).fillna(False)
    f['v2_qualified_strong']=strong
    return assign_tier(f,strong,p)
