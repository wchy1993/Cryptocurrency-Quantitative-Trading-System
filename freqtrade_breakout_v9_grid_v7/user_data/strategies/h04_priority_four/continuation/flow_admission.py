"""Completed OHLCV supply/demand evidence; no fitted calendar or coin branches."""
import numpy as np
import pandas as pd


def flow_features(frame, hours=24):
    # Close location assigns volume to accumulation vs distribution. Zero
    # range contributes neutral evidence, never infinite directional volume.
    span=(frame.high-frame.low).replace(0,np.nan)
    location=((2*frame.close-frame.high-frame.low)/span).clip(-1,1).fillna(0.)
    weighted=location*frame.volume
    denominator=frame.volume.rolling(hours,min_periods=hours).sum().replace(0,np.nan)
    current=weighted.rolling(hours,min_periods=hours).sum()/denominator
    prior=weighted.shift().rolling(hours,min_periods=hours).sum()/frame.volume.shift().rolling(hours,min_periods=hours).sum().replace(0,np.nan)
    return pd.DataFrame({'flow_current':current,'flow_prior':prior},index=frame.index)


def apply_flow_admission(frame,profile):
    mode=profile.get('flow_admission')
    if not mode:return frame
    f=frame.copy();x=flow_features(f,int(profile.get('flow_hours',24)))
    f[x.columns]=x
    thin=f.family.eq(-1)&f.volume_ratio.lt(2.)
    cont=f.family.eq(2)
    bearish=f.macro_ready.fillna(False).astype(bool)&f.macro_bear.fillna(False).astype(bool)
    veto=pd.Series(False,index=f.index)
    if mode=='thin_distribution':veto=thin&~x.flow_current.le(0)
    elif mode=='thin_reversal':veto=thin&x.flow_current.gt(0)&x.flow_current.ge(x.flow_prior)
    elif mode=='weak_cont_accumulation':veto=cont&bearish&~x.flow_current.gt(0)
    elif mode=='cont_accumulation':veto=cont&~x.flow_current.gt(0)
    elif mode=='impulse_accumulation':veto=f.family.eq(1)&f.bo_score.lt(4)&~x.flow_current.gt(0)
    elif mode=='thin_distribution_rank':
        f.loc[thin&x.flow_current.gt(0),'entry_score']-=.15
    else:raise ValueError(mode)
    # Apply after original family spacing, preserving rejected-event cooldown.
    f['flow_veto']=veto
    f.loc[veto,'family']=0
    return f
