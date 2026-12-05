"""Small causal candidate primitives; no asset names, dates or fitted labels."""
import math


def retention_parameters(options, is_short):
    direction=options.get('bo_retention_direction','both')
    if direction not in {'both','short','long'}:
        raise ValueError('Invalid profit protection direction')
    if (direction=='short' and not is_short) or (direction=='long' and is_short):
        return None
    result=dict(activation_r=float(options.get('bo_retention_activation_r',0.)),
                keep=float(options.get('bo_retention_keep',.6)),
                gap_r=options.get('bo_retention_gap_r'))
    if is_short and options.get('bo_short_retention') is not None:
        override=options['bo_short_retention']
        if set(override)-set(result):
            raise ValueError('Unknown short profit protection setting')
        result.update(override)
    return result


def retention_floor(*, entry, unit_risk, side, fee, peak_close, activation_r, keep, gap_r=None):
    values=(entry,unit_risk,fee,peak_close,activation_r,keep)
    if not all(math.isfinite(float(x)) for x in values) or min(entry,unit_risk,peak_close)<=0:
        return None
    if side not in (-1,1) or not 0<keep<1 or activation_r<=0 or not 0<=fee<.01:
        raise ValueError('Invalid profit protection parameters')
    # Round-trip cost is included in the same R convention as the native BO.
    peak_r=(side*(peak_close-entry)-2*fee*entry)/unit_risk
    if peak_r<activation_r:
        return None
    if gap_r is not None and (not math.isfinite(gap_r) or not 0<gap_r<activation_r):
        raise ValueError('Fixed R gap must be positive and smaller than activation')
    locked=keep*peak_r if gap_r is None else peak_r-gap_r
    return entry+side*(locked*unit_risk+2*fee*entry)


def eligible_completed_minute(candle_start, entry_time, decision_time):
    return entry_time<=candle_start and candle_start+60<=decision_time
