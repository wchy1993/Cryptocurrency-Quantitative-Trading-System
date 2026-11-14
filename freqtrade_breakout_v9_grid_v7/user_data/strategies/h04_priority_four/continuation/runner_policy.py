"""Independent management hypotheses; no entry, sizing or add changes."""
import numpy as np


def lab_runner_applies(profile,family):
    return bool(profile.get('extended_short_runner',False) and abs(family)==1
        and (not profile.get('lab_runner_side') or profile['lab_runner_side']==('long' if family>0 else 'short')))


def short_runner_market_confirmed(btc_trend,slow_breadth):
    """Market qualification at20h only, never an entry gate or stop change."""
    return bool(np.isfinite(btc_trend) and np.isfinite(slow_breadth)
        and btc_trend<=0 and slow_breadth<=.5)


def floor_from_confirmed_peak(mode, family, capture, long_floor, anchor, unit, fee, peak):
    """Shared scalar/vector primitive for native and screen integration."""
    side=1 if family>0 else -1
    peak=np.asarray(peak,dtype=float)
    locked=np.full(peak.shape,-np.inf)
    if mode=='short_floor' and family==-1 and not capture:
        locked=np.where(peak>=3*unit,-.25*unit,locked)
        locked=np.where(peak>=5*unit,.25*unit,locked)
    elif mode=='long_floor' and family==1:
        if capture:
            locked=np.where(peak>=3*unit,.25*unit,locked)
            locked=np.where(peak>=4*unit,unit,locked)
        elif long_floor:
            locked=np.where(peak>=5*unit,.5*unit,locked)
            locked=np.where(peak>=6.5*unit,unit,locked)
    raw=(side*anchor+fee*anchor+locked)/(side-fee)
    return np.where(np.isfinite(locked),side*raw,-np.inf)


def confirmed_floor(mode, family, capture, long_floor, anchor, unit, fee, closed_price, closed_available, opened):
    """A floor can only be armed by an hourly close available after entry.

    Returns a signed stop bound. Caller takes max with C's existing protection,
    never replaces/widens it. R denotes C's initial risk unit for fair comparison.
    """
    price=np.asarray(closed_price,dtype=float)
    side=1 if family>0 else -1
    net=side*(price-anchor)-fee*(price+anchor)
    confirmed=np.asarray(closed_available)>opened
    peak=np.maximum.accumulate(np.where(confirmed&np.isfinite(net),net,-np.inf))
    return floor_from_confirmed_peak(mode,family,capture,long_floor,anchor,unit,fee,peak)


def legacy_runner_eligible(score,side,anchor,unit,fee,current,close,ema21,ema55,atr,roc4,roc8,breadth,market_efficiency):
    """Old 20h qualification only; C stop remains intact and cap becomes36h.

    Unlike existing retained_tail, does not replace protection or add floors.
    Unlike existing 72h structural runner, requires old strong-entry evidence.
    """
    vals=np.array([anchor,unit,current,close,ema21,ema55,atr,roc4,roc8,breadth,market_efficiency],dtype=float)
    if not np.isfinite(vals).all() or unit<=0 or atr<=0:return False
    net=side*(current-anchor)-fee*(current+anchor)
    broad=side*(breadth-.5)>=0
    momentum=side*roc4>=.02 and market_efficiency>=.40
    return bool(score>=4 and net>=2*unit and side*(close-ema55)/atr>=1.5
        and side*(ema21-ema55)/atr>=.5 and side*roc8>=-.03 and (broad or momentum))
