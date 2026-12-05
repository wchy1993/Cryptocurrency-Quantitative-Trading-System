"""Causal entry redesign; retain the frozen sizing and exit functions unchanged.

Recognize a real prior channel breakout, wait for a pullback that holds its
support, and require renewed buying. A second sleeve can trade trend resets.
Only completed hourly and four-hour observations may affect an entry.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from . import long_signal_math as base


@dataclass(frozen=True)
class Parameters(base.Parameters):
    entry_logic: str = 'legacy'
    structural_breakout_hours: int = 24
    setup_lifetime_hours: int = 12
    entry_rank_max: float = .5
    market_breadth_floor: float = .35
    btc_return_floor: float = -.025
    require_four_hour: bool = True
    support_tolerance_atr: float = .35
    maximum_entry_extension_atr: float = 2.5
    pullback_volume_fraction: float = .9
    confirmation_volume_ratio: float = 1.
    confirmation_close_location: float = .6
    pending_kind: str = 'high'
    pending_scope: str = 'both'
    pending_hours: int = 4
    pending_cancel_atr: float = .25
    contextual_gate: str = 'none'
    entry_close_min: float = .65
    support_anchor: str = 'none'
    require_buying_recovery: bool = False
    quality_scope: str = 'both'
    entry_ranking: str = 'compression'
    quality_activation: str = 'always'
    entry_volume_min: float = 0.
    strong_entry_volume_min: float = 0.
    def __post_init__(self):
        super().__post_init__()
        assert self.entry_logic in {'legacy','context','support','trend_reset','hybrid','pending','relative_context','quality_retest'}
        assert self.structural_breakout_hours in {24,48}
        assert 0<self.entry_rank_max<=1 and 0<=self.market_breadth_floor<1
        assert 2<=self.setup_lifetime_hours<=24
        assert self.pending_kind in {'high','higher_low','retest'}
        assert self.pending_scope in {'both','strong','normal'}
        assert self.contextual_gate in {'none','four_hour','relative','adaptive'}
        assert self.support_anchor in {'none','mid','open'}
        assert self.quality_scope in {'both','strong','normal'}
        assert self.entry_ranking in {'compression','relative'}
        assert self.quality_activation in {'always','low_volume','weak_market','broad_market'}


attach_funding=base.attach_funding
build_context=base.build_context
prepare_context=base.prepare_context
entry_plan=base.entry_plan
advance_stop=base.advance_stop
parameters_for_tier=base.parameters_for_tier


def _support_events(f,p):
    n=len(f);signals=np.zeros(n,dtype=bool);strong=np.zeros(n,dtype=bool)
    channel=f.high.rolling(p.structural_breakout_hours,min_periods=p.structural_breakout_hours).max().shift().to_numpy()
    a={k:f[k].to_numpy(dtype=float) for k in ['open','high','low','close','volume','atr','volume_ratio','clv']}
    times=pd.DatetimeIndex(f.date).asi8//10**9
    marker=-1;level=peak=impulse_volume=impulse_atr=0.;is_strong=False;retraced=False;contracted=False
    for i in range(n):
        atr=a['atr'][i]
        if i and times[i]-times[i-1]!=3600:marker=-1
        if not np.isfinite(atr) or atr<=0:continue
        # Evaluate the existing setup before detecting a new completed impulse.
        if marker>=0:
            age=i-marker
            if age>p.setup_lifetime_hours or a['close'][i]<level-p.support_tolerance_atr*impulse_atr or a['low'][i]<level-impulse_atr:
                marker=-1
            else:
                # The pullback must have occurred before the confirmation bar;
                # no invented within-candle order of low, high and close.
                ready=(age>=p.retest_min_hours and retraced and contracted
                    and a['close'][i]>a['open'][i] and a['close'][i]>a['high'][i-1]
                    and a['close'][i]>level and a['clv'][i]>=p.confirmation_close_location
                    and a['volume_ratio'][i]>=p.confirmation_volume_ratio
                    and a['close'][i]-level<=p.maximum_entry_extension_atr*atr)
                if ready:
                    signals[i]=True;strong[i]=is_strong;marker=-1
                else:
                    touch=(a['low'][i]<=level+.5*impulse_atr and a['low'][i]<peak-.3*impulse_atr)
                    retraced |= touch
                    contracted |= touch and a['volume'][i]<=impulse_volume*p.pullback_volume_fraction
        body=(a['close'][i]-a['open'][i])/atr
        launch=(marker<0 and np.isfinite(channel[i]) and a['close'][i]>channel[i]
                and a['close'][i-1]<=channel[i] and body>=.8
                and a['volume_ratio'][i]>=1.2 and a['clv'][i]>=.7
                and a['close'][i]-channel[i]<=p.maximum_entry_extension_atr*atr)
        if launch and not signals[i]:
            marker=i;level=channel[i];peak=a['high'][i];impulse_volume=a['volume'][i];impulse_atr=atr
            is_strong=body>=1.7 and a['volume_ratio'][i]>=2.
            retraced=False;contracted=False
    return pd.Series(signals,index=f.index),pd.Series(strong,index=f.index)


def _trend_reset_events(f,p):
    # A prior pullback near the trend mean, then a higher close through the
    # preceding high. All reset evidence excludes the confirmation candle.
    touched=(f.low<=f.ema21+.25*f.atr)&(f.low>=f.ema55-.5*f.atr)
    reset=touched.rolling(4,min_periods=4).max().shift().eq(1)
    cooling=f.rsi7.rolling(4,min_periods=4).min().shift().lt(50)
    quiet=(f.volume_ratio<1.).rolling(4,min_periods=4).max().shift().eq(1)
    reclaim=(f.close>f.ema9)&(f.close.shift()<=f.ema9.shift())
    confirmed=((f.close>f.high.shift())&(f.close>f.open)&f.clv.ge(p.confirmation_close_location)
               &f.volume_ratio.ge(p.confirmation_volume_ratio)&f.rsi7.between(45,72))
    return (reset&cooling&quiet&reclaim&confirmed&(f.close>f.ema21)
            &((f.close-f.ema21)/f.atr).le(1.5)).fillna(False)


def _pending_features(original,p):
    f=original.copy();signals=original.fb_long.to_numpy(dtype=bool)
    selected=np.zeros(len(f),dtype=bool);tier=original.fb_tier.to_numpy().copy()
    scores=original.fb_score_long.to_numpy().copy()
    a={k:f[k].to_numpy(dtype=float) for k in ['open','high','low','close','atr','clv','volume_ratio']}
    times=pd.DatetimeIndex(f.date).as_unit('ns').asi8//10**9
    marker=-1;retraced=False
    for i in range(len(f)):
        if i and times[i]-times[i-1]!=3600:marker=-1
        if marker>=0:
            if i-marker>p.pending_hours or a['low'][i]<a['low'][marker]-p.pending_cancel_atr*a['atr'][marker]:
                marker=-1
            else:
                confirmation=(a['close'][i]>a['open'][i] and a['close'][i]>a['high'][i-1]
                    and a['clv'][i]>=p.confirmation_close_location and a['volume_ratio'][i]>=p.confirmation_volume_ratio)
                if p.pending_kind=='high':confirmation &= a['close'][i]>a['high'][marker]
                else:confirmation &= a['low'][i]>=a['low'][i-1]
                if p.pending_kind=='retest':confirmation &= retraced
                if confirmation:
                    selected[i]=True;tier[i]=tier[marker];scores[i]=scores[marker];marker=-1
                else:
                    retraced |= a['low'][i]<=a['close'][marker]-.25*a['atr'][marker]
        if signals[i] and not selected[i]:
            if p.pending_scope!='both' and tier[i]!=p.pending_scope:
                selected[i]=True
            elif marker<0 or (tier[i]=='strong' and tier[marker]!='strong'):
                marker=i;retraced=False
    # Recheck current causal eligibility, but do not require the old trigger
    # to fire a second time. Strong/normal tier remains fixed by its setup.
    eligible=(f.healthy&f.eligible_count.ge(15)&f.quote24.ge(p.min_quote_volume_24h)
        &(f.atr/f.close).between(p.atr_min_pct,.06)&f.btc_roc4.le(p.btc_return_max))
    if p.contextual_gate=='four_hour':eligible &= f.trend4.eq(True)
    elif p.contextual_gate=='relative':eligible &= f.rs_rank.le(.5)&f.roc72.gt(0)
    elif p.contextual_gate=='adaptive':
        eligible &= f.btc_roc4.ge(-.025)&(f.breadth.ge(.4)|(f.rs_rank.le(.2)&f.trend4.eq(True)))
    f['fb_long']=selected&eligible.fillna(False)
    f['fb_tier']=tier;f['fb_score_long']=scores
    f['fb_risk_scale']=np.where(tier=='strong',p.strong_risk_scale,p.normal_risk_scale)
    f['fb_position_gross_cap']=np.where(tier=='strong',p.strong_gross_cap,p.normal_gross_cap)
    return f


def _quality_features(original,p):
    f=original.copy()
    assert p.normal_family=='expansion_retest'
    gate=f.clv.ge(p.entry_close_min)
    if p.support_anchor!='none':
        band=f.day_open+p.band_k*f.dual_range
        anchors={}
        for tier,body,volume in [('strong',1.7,2.),('normal',p.normal_body_atr,p.normal_volume_ratio)]:
            impulse=((f.close>band)&(f.close.shift()<=band)&((f.close-f.open)>body*f.atr)
                &((f.dual_range/f.atr)<p.range_max_atr)&f.volume_ratio.gt(volume)
                &((f.close-band)/f.atr>.3)&f.clv.gt(.75))
            support=(f.open+f.close)/2 if p.support_anchor=='mid' else f.open
            support=support.where(impulse).ffill().shift()
            marker=pd.Series(np.arange(len(f)),index=f.index).where(impulse).ffill().shift()
            low=f.low.groupby(marker).cummin()
            anchors[tier]=(f.close>=support)&(low>=support-.25*f.atr)
        gate &= pd.Series(np.where(f.fb_tier.eq('strong'),anchors['strong'],anchors['normal']),index=f.index)
    if p.require_buying_recovery:
        gate &= f.volume.ge(f.volume.shift()*1.1)&f.volume_ratio.ge(.8)
    gate &= f.volume_ratio.ge(p.entry_volume_min)
    if p.quality_activation=='low_volume':gate |= f.volume_ratio.ge(1.)
    elif p.quality_activation=='weak_market':gate |= f.breadth.ge(.5)
    elif p.quality_activation=='broad_market':gate |= f.breadth.lt(.5)
    if p.quality_scope!='both':gate |= f.fb_tier.ne(p.quality_scope)
    gate &= f.fb_tier.ne('strong')|f.volume_ratio.ge(p.strong_entry_volume_min)
    f['fb_long'] &= gate.fillna(False)
    if p.entry_ranking=='relative':
        f['fb_score_long']=np.where(f.fb_tier.eq('strong'),100.,0.)+(1-f.rs_rank)*10.+f.clv*2.
    return f


def features(frame,benchmark_frame,p=Parameters(),*,context,pair):
    if p.entry_logic=='legacy':
        return base.features(frame,benchmark_frame,p,context=context,pair=pair)
    if p.entry_logic=='quality_retest':
        return _quality_features(base.features(frame,benchmark_frame,p,context=context,pair=pair),p)
    if p.entry_logic in {'pending','relative_context'}:
        original=base.features(frame,benchmark_frame,p,context=context,pair=pair)
        if p.entry_logic=='pending':return _pending_features(original,p)
        if p.contextual_gate=='four_hour':gate=original.trend4.eq(True)
        elif p.contextual_gate=='relative':gate=original.rs_rank.le(p.entry_rank_max)&original.roc72.gt(0)
        else:gate=(original.breadth.ge(.4)|(original.rs_rank.le(.2)&original.trend4.eq(True)))&original.btc_roc4.ge(-.025)
        original['fb_long'] &= gate.fillna(False)
        return original
    raw=base._frame(frame)
    f=context[pair].set_index('date').reindex(raw.date).reset_index()
    common=(f.age.ge(p.min_history_hours)&f.quote24.ge(p.min_quote_volume_24h)
            &f.eligible_count.ge(15)&(f.atr/f.close).between(p.atr_min_pct,.06)
            &f.healthy&f.rs_rank.le(p.entry_rank_max)&f.roc72.gt(0)
            &f.breadth.ge(p.market_breadth_floor)
            &f.btc_roc4.between(p.btc_return_floor,p.btc_return_max))
    if p.require_four_hour:common &= f.trend4.eq(True)
    if p.entry_logic=='context':
        original=base.features(frame,benchmark_frame,p,context=context,pair=pair)
        original['fb_long'] &= common.fillna(False)
        return original
    support,strong=_support_events(f,p)
    reset=_trend_reset_events(f,p)
    if p.entry_logic=='support':signal=support
    elif p.entry_logic=='trend_reset':signal=reset;strong=pd.Series(False,index=f.index)
    else:
        signal=support|reset
        # A confirmed structural breakout gets the priority/risk sleeve;
        # ordinary continuation resets use the existing smaller sleeve.
        strong=support
    f['fb_long']=(common&signal).fillna(False)
    f['fb_short']=False
    f['fb_valid']=(f.age>=200)&f.atr.gt(0)&f.close.gt(0)
    f['fb_box_id']=0
    f['fb_atr']=f.atr
    f['fb_fixed_stop']=f.close-p.stop_atr*f.atr
    f['fb_signal_close']=f.close
    f['fb_tier']=np.where(strong,'strong','normal')
    f['fb_risk_scale']=np.where(strong,p.strong_risk_scale,p.normal_risk_scale)
    f['fb_position_gross_cap']=np.where(strong,p.strong_gross_cap,p.normal_gross_cap)
    f['fb_score_long']=np.where(strong,100.,0.)+(1.-f.rs_rank)*10.+f.clv.clip(0,1)
    f['fb_score_short']=0.
    return f
