"""Causal short-entry hypotheses. Risk, exits, adds and long events are frozen."""
import numpy as np
import pandas as pd


def structure_features(f):
    # The anchor predates the last three completed hours. It cannot follow
    # the breakdown downward while we measure whether this is the first break.
    floor=f.low.shift(4).rolling(24,min_periods=24).min()
    prior_below=sum(f.close.shift(i).lt(floor).astype(int) for i in (1,2,3))
    quarter_below=sum(f[f'qclose{i}'].lt(floor).astype(int) for i in range(4))
    renewed=f.volume.ge(f.volume.shift().rolling(6,min_periods=6).mean())
    fresh=(f.close.lt(floor)&prior_below.le(1)&quarter_below.ge(2)&f.last15_return.le(0))
    # A failed rebound is allowed inside a declining trend. The rebound has
    # to occur AFTER a trough; an old high before the selloff is not a retest.
    lows=f.low.shift().to_numpy(dtype=float)
    highs=f.high.shift().to_numpy(dtype=float)
    trough=np.full(len(f),-1,dtype=np.int64)
    peak=np.full(len(f),-1,dtype=np.int64)
    for size,values,target,fun in [(24,lows,trough,np.argmin),(6,highs,peak,np.argmax)]:
        if len(values)>=size:
            windows=np.lib.stride_tricks.sliding_window_view(values,size)
            offset=fun(windows[:,::-1],axis=1)
            result=np.arange(size-1,len(values))-1-offset
            result[~np.isfinite(windows).all(axis=1)]=-1
            target[size-1:]=result
    chronological=(trough>=0)&(peak>trough)
    low3=f.low.shift().rolling(3,min_periods=3).min()
    rebound=(pd.Series(chronological,index=f.index)&f.high6.ge(f.ema21.shift())&f.high6.le(f.ema55+.5*f.atr)
             &f.slope55.lt(0)&f.close.lt(low3)&f.last30_return.lt(0)&f.last15_return.le(0))
    below=(f.close.lt(f.ema21)).shift().rolling(8,min_periods=8).sum()
    extension=(f.ema21-f.close)/f.atr
    mature=below.ge(6)&extension.ge(2.)&f.eff12.lt(-.5)
    fading=f.last15_return.ge(0)|(f.last15_volume_share.lt(.2)&f.last30_return.gt(f.first30_return))
    invalidation=(np.minimum(f.high6,f.ema21)-f.close)/f.atr
    return pd.DataFrame(dict(anchor_floor=floor,prior_below=prior_below,quarter_below=quarter_below,
                             renewed_volume=renewed,fresh_break=fresh,failed_rebound=rebound,
                             mature_decline=mature,fading=fading,extension=extension,
                             invalidation_distance=invalidation),index=f.index)


def apply_short_admission(frame,parameters):
    f=frame.copy()
    original_family=f.family.copy()
    mode=parameters.get('short_v2_admission')
    if mode:
        x=structure_features(f)
        thin=f.family.eq(-1)&f.volume_ratio.lt(float(parameters.get('short_v2_volume_ceiling',2.)))
        if mode=='phase_union':
            allowed=x.fresh_break|x.failed_rebound
        elif mode=='mature_exhaustion':
            allowed=~(x.mature_decline&x.fading)
        elif mode=='renewed_effort':
            allowed=x.renewed_volume|f.last15_volume_share.ge(.25)
        elif mode=='anchor_acceptance':
            allowed=x.fresh_break|(x.quarter_below.ge(3)&f.last15_return.le(0))
        elif mode in ('breadth_acceptance','rebound_acceptance'):
            adverse=f.breadth_change4.gt(0)
            if mode=='rebound_acceptance':adverse &= f.btc_roc4.gt(0)
            accepted=x.fresh_break|(x.quarter_below.ge(3)&f.last15_return.le(0))
            allowed=~adverse|accepted
        elif mode=='late_geometry':
            allowed=~x.mature_decline|x.invalidation_distance.le(float(parameters.get('short_v2_invalidation_atr',1.5)))
        elif mode=='momentum_divergence':
            delta=f.close.diff()
            up=delta.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
            down=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
            rsi=100*up/(up+down).replace(0,np.nan)
            a=f.low.shift(4).to_numpy(dtype=float)
            old_rsi=np.full(len(f),np.nan)
            if len(f)>=24:
                w=np.lib.stride_tricks.sliding_window_view(a,24)
                offsets=np.argmin(w[:,::-1],axis=1)
                positions=np.arange(23,len(f))-4-offsets
                valid=(positions>=0)&np.isfinite(w).all(axis=1)
                target=np.arange(23,len(f))[valid]
                old_rsi[target]=rsi.to_numpy()[positions[valid]]
            divergence=f.low.lt(x.anchor_floor)&rsi.ge(pd.Series(old_rsi,index=f.index)+float(parameters.get('short_v2_rsi_gap',5.)))
            allowed=~(divergence&f.last15_return.ge(0))
        else:raise ValueError(mode)
        f['short_v2_veto']=thin&~allowed.fillna(False)
        f.loc[f.short_v2_veto,'family']=0
    else:f['short_v2_veto']=False
    ranking=parameters.get('short_v2_rank')
    if ranking:
        x=structure_features(f)
        thin=f.family.eq(-1)&f.volume_ratio.lt(2.)
        if ranking=='phase':poor=~(x.fresh_break|x.failed_rebound)
        elif ranking=='phase_and_effort':poor=~(x.fresh_break|x.failed_rebound|x.renewed_volume)
        else:raise ValueError(ranking)
        # A penalty only: never promote a weak-volume short above the original
        # strong impulses. Even after the penalty, impulses outrank slow entries.
        weight=float(parameters.get('short_v2_rank_weight',.15))
        assert 0<=weight<=.3
        f.loc[thin&poor,'entry_score']-=weight
    if parameters.get('short_v2_continuation'):
        recent_high=f.high.shift().rolling(12,min_periods=12).max()
        prior_low=f.low.shift().rolling(48,min_periods=48).min()
        depth=(recent_high-prior_low)/f.atr4
        extension=(f.ema4_20-f.close)/f.atr4
        ready=f.q_ready&f.member&f.age.ge(1440)&f.quote24.ge(parameters.get('quote_min',5_000_000))
        bearish=f.ema4_20.lt(f.ema4_50)&f.slope4.lt(-.05)&f.slow_slope4.lt(0)&f.persistence4.le(2)
        bearish &= f.close.lt(f.ema480)&f.roc168.lt(0)
        bounce=recent_high.ge(f.ema4_20-.35*f.atr4)&recent_high.le(f.ema4_50+.25*f.atr4)
        bounce &= depth.between(.8,4.)&extension.between(-.25,2.5)
        prior_4h_low=f.low.shift(4).rolling(4,min_periods=4).min()
        confirmation=f.h4_available.eq(f.date+pd.Timedelta(hours=1))&f.close.lt(prior_4h_low)&f.h4_close_position.le(.4)
        confirmation &= f.close.lt(f.low.shift())&f.close.lt(f.ema21)&f.close.lt(f.open)&f.close_position.le(.4)
        participation=f.volume_ratio.ge(.8)&f.last15_volume_share.ge(.15)
        weak=f.strength_rank.le(.6)
        candidate=ready&bearish&bounce&confirmation&participation&weak&f.btc_roc4.ge(-.02)
        candidate &= (f.atr4/f.close).between(.003,.12)&original_family.eq(0)
        model=parameters['short_v2_continuation']
        if model=='market_confirmed':candidate &= f.slow_breadth.le(.5)&f.btc_trend.lt(0)
        elif model=='macro_confirmed':candidate &= f.macro_ready.fillna(False).astype(bool)&f.macro_bear.fillna(False).astype(bool)
        elif model!='symmetric':raise ValueError(model)
        structural=np.maximum(f.high6-f.close+.25*f.atr4,1.25*f.atr4)
        candidate &= structural.le(3*f.atr4)
        added=np.zeros(len(f),dtype=bool);last_short=-10**12;gap=int(parameters.get('signal_gap_hours',6))
        for i in np.flatnonzero(candidate.to_numpy()|original_family.lt(0).to_numpy()):
            if original_family.iat[i]<0:last_short=i
            elif i-last_short>=gap:added[i]=True;last_short=i
        rank=.6*(1-f.strength_rank)+.2*((-f.slope4)/3).clip(0,1)+.2*(1-f.close_position)
        rank-=.1*((f.ema4_20-f.close)/(4*f.atr4)).clip(0,1)
        if parameters.get('short_v2_original_priority'):
            # Every original C signal outranks the supplement; the new family
            # also yields its occupied slot when an original opportunity arrives.
            rank-=1.
        f.loc[added,'family']=-2
        f.loc[added,'entry_score']=rank.loc[added]
        f.loc[added,'entry_stop_distance']=structural.loc[added]
    # Direction isolation is for labelled fixed-budget diagnostics only.
    side=parameters.get('diagnostic_side')
    if side=='short':f.loc[f.family.gt(0),'family']=0
    elif side=='long':f.loc[f.family.lt(0),'family']=0
    elif side is not None:raise ValueError(side)
    return f
