"""Causal structural failure and trend holding, shared by screen/native engines."""
import math
import numpy as np

def short_protection_crossed(profile,family,current_price,stop):
    if family!=-1 or not profile.get('management_short_stop_sync'):return False
    return bool(np.isfinite(current_price) and np.isfinite(stop) and current_price>=stop)

def long_protection_crossed(profile,family,current_price,stop):
    """A crossed long protection cannot be installed retroactively as a stop."""
    if family not in (1,2) or not profile.get('management_long_stop_sync'):return False
    return bool(np.isfinite(current_price) and np.isfinite(stop) and current_price<=stop)

def short_budget_recovery(profile,family,base,cohort):
    mode=profile.get('management_short_cohort_budget')
    if family!=-1 or not mode:return base
    assert mode in ('minimum','separate')
    fraction=min(base['fraction'],cohort['fraction']) if mode=='minimum' else cohort['fraction']
    return dict(base,fraction=fraction,family_fraction=base['fraction'],short_cohort=cohort,mode=mode,
                ids=sorted(set(base['ids']+cohort['ids'])))

def failed_short_level(profile,family,cohort,last,previous,earlier,current,level,age):
    mode=profile.get('management_short_failed_level')
    if family!=-1 or not mode or mode=='thin' and cohort!='breakdown_thin':
        return np.zeros_like(np.asarray(current),dtype=bool)
    assert mode in ('all','thin')
    finite=np.isfinite(last)&np.isfinite(previous)&np.isfinite(earlier)&np.isfinite(current)&np.isfinite(level)
    # The initial breakdown must remain accepted. Three already-completed
    # minute closes reclaiming its original level invalidate an early short.
    return finite&(age>=15)&(age<=120)&(last>level)&(previous>level)&(earlier>level)&(current>level)

def preserve_tail(profile,family,weak):
    original=bool(profile.get('tail_preserve',False) and abs(family)!=2)
    mode=profile.get('management_short_trail')
    if family!=-1 or not mode:return original
    if mode=='normal':return False
    if mode=='weak':return original & ~np.asarray(weak,dtype=bool)
    raise ValueError(mode)

def short_reversal(profile,family,turnup,closed_price,current_price,anchor,fee,age):
    if family!=-1 or not profile.get('management_short_reversal'):return np.zeros_like(np.asarray(current_price),dtype=bool)
    gain_closed=anchor-closed_price-fee*(anchor+closed_price)
    gain_current=anchor-current_price-fee*(anchor+current_price)
    return (age>=60)&(turnup==True)&np.isfinite(gain_closed)&np.isfinite(gain_current)&(gain_closed>0)&(gain_current>0)

def slow_management(profile,family):
    return family==2 or family==-2 and not profile.get('management_short_rejection')

def confirmation_advances(last,previous,earlier,last_open,side):
    """The latest completed minute continues the move, rather than rebounds.

    Same scalar/vector formula in both engines; the current minute's high,
    low and close are never inputs. This gates additions, not initial entries.
    """
    finite=np.isfinite(last)&np.isfinite(previous)&np.isfinite(earlier)&np.isfinite(last_open)
    return finite&(side*last>np.maximum(side*previous,side*earlier))&(side*(last-last_open)>0)

def entry_rearmed(profile,pair,row,records,now):
    """A failed reclaim needs fresh price acceptance, with bounded recovery.

    Only closed same-symbol continuation losses are evidence. A new reclaim
    above that failed entry level is immediately eligible; otherwise the
    restriction expires after three days. No account-wide pause is possible.
    """
    if not profile.get('management_reclaim_rearm') or row.family!=2:return True
    losses=[r for r in records if r.get('pair')==pair and r.get('family')==2
            and r.get('r',0)<0 and 0<=now-r['closed']<72*3600]
    if not losses:return True
    previous=max(losses,key=lambda r:(r['closed'],r['id']))
    return bool(np.isfinite(row.close) and row.close>previous['level'])

def entry_risk_scale(profile,row):
    if row.family==-1 and profile.get('management_short_rebound_risk'):
        if row.last15_return>0 and row.last15_close_position>.6:return .5
    if row.family==-2 and profile.get('management_short_rejection'):return .5
    scope=profile.get('management_weak_long_risk')
    if scope and row.family>0 and getattr(row,'macro_bear',False)==True:
        applies=(scope=='all' or scope=='impulse' and row.family==1
                 or scope=='ordinary' and row.family==1 and row.bo_score<4
                 or scope=='quality' and not (row.family==1 and row.bo_score>=4 and row.slow_slope4>0))
        if applies:return float(profile.get('management_weak_long_fraction',.5))
    return 1.

def failure_masks(profile,family,close,ema21,slope4,slow_slope4,failed_long,failed_short,level,age):
    valid=np.isfinite(close)&np.isfinite(ema21)&np.isfinite(slope4)&np.isfinite(slow_slope4)
    window=(age>=120)&(age<=1440)
    long=np.zeros_like(np.asarray(close),dtype=bool);short=long.copy()
    mode=profile.get('management_reclaim_failure')
    if family==2 and mode:
        long=valid&window&(failed_long==True)&(close<level)
        if mode=='decelerating':long &= slope4<=slow_slope4
    if family==-1 and profile.get('management_short_failure'):
        short=valid&window&(failed_short==True)&(close>level)
    return long,short

def runner_condition(close,ema55,slope55,anchor,level,side,fee):
    valid=np.isfinite(close)&np.isfinite(ema55)&np.isfinite(slope55)
    gain=side*(close-anchor)-fee*(close+anchor)
    return valid&(gain>0)&(side*(close-level)>0)&(side*(close-ema55)>0)&(side*slope55>0)

def valid(row,*names):
    if row is None:return False
    try:return all(math.isfinite(float(getattr(row,name))) for name in names)
    except (TypeError,ValueError,AttributeError):return False

def structural_failure(profile,family,row,plan,age_minutes):
    if not valid(row,'close','ema21','slope4','slow_slope4'):return None
    long,short=failure_masks(profile,family,row.close,row.ema21,row.slope4,row.slow_slope4,
        getattr(row,'management_failed_long',False),getattr(row,'management_failed_short',False),plan['level'],age_minutes)
    if long:return 'rebuild_reclaim_failed'
    if short:return 'rebuild_support_recovered'
    return None

def runner_applies(profile,family):
    scope=profile.get('management_runner')
    return family in (-1,1) and (scope=='both' or scope=='short' and family==-1)

def runner_still_valid(row,plan,side,fee,fast=False,bear_only=False):
    if not valid(row,'close','ema55','slope55'):return False
    # A profitable break must still hold its actual entry structure. No R
    # threshold or calendar-specific exception is used to extend the trade.
    okay=bool(runner_condition(row.close,row.ema55,row.slope55,plan['anchor'],plan['level'],side,fee))
    if bear_only:okay=okay and side<0 and getattr(row,'macro_bear',False)==True
    if fast:okay=okay and getattr(row,'management_failed_long' if side>0 else 'management_failed_short',False)!=True
    return okay
