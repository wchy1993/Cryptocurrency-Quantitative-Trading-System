"""New bounded, recoverable risk policy based only on already closed evidence."""
import math


def fragile_path(row):
    """Large candles need actual late participation, not just a large body."""
    if row.family>0:
        follow=float(row.last30_return)/max(float(row.first30_return)+float(row.last30_return),1e-12)
        return bool(float(row.body_atr)>=2.8 and (follow<.35 or float(row.close_position)<.75))
    return bool(float(row.volume_ratio)<2. and (float(row.breadth)<.14 or float(row.extension_short)>.32))


def signal_cohort(side,body_atr,volume_ratio,family):
    if family==2:return 'continuation'
    if side>0:return 'impulse_expanded' if body_atr>=2.8 else 'impulse_orderly'
    return 'breakdown_thin' if volume_ratio<2. else 'breakdown_participation'


def cohort_confirmation(records,now,side,cohort):
    """Time-decaying, side/shape-specific evidence. No all-time high-water latch.

    A weak posterior calls for confirmation, never disables the entry. The
    modest fixed prior restores full participation as observations become stale.
    Outcomes are normalized by actually filled initial-risk units.
    """
    recent=sorted((r for r in records if r['side']==side and r.get('cohort')==cohort
        and now-180*86400<=r['closed']<=now),key=lambda r:(r['closed'],r['id']))[-18:]
    weights=[math.exp(-(now-r['closed'])/(45*86400)) for r in recent]
    mass=math.fsum(weights)
    value=(.5+math.fsum(w*max(-1.5,min(8.,r['r'])) for w,r in zip(weights,recent)))/(2.+mass)
    fraction=1. if mass<2. or value>=.1 else .5 if value>0 else .25
    return dict(fraction=fraction,posterior_r=value,effective_observations=mass,
                ids=[r['id'] for r in recent],cohort=cohort)


def continuation_share(records,now):
    """Bounded allocation between long entries, using closed evidence only.

    Short outcomes cannot suppress long continuation. Both families receive
    the same modest prior; stale evidence expires and no family is disabled.
    This adjusts risk, never manufactures or delays a signal.
    """
    summary={}
    ids=[]
    for family in (1,2):
        recent=sorted((r for r in records if r.get('family')==family and
            now-90*86400<=r['closed']<=now),key=lambda r:(r['closed'],r['id']))[-20:]
        weights=[math.exp(-(now-r['closed'])/(45*86400)) for r in recent]
        mass=math.fsum(weights)
        value=(.5+math.fsum(w*max(-1.5,min(8.,r['r'])) for w,r in zip(weights,recent)))/(2+mass)
        summary[family]=dict(value=value,mass=mass,count=len(recent))
        ids.extend(r['id'] for r in recent)
    fraction=1.
    if all(summary[f]['mass']>=4 for f in (1,2)):
        fraction=max(.25,min(1.,(max(.05,summary[2]['value'])+.25)/(max(.05,summary[1]['value'])+.25)))
    return dict(fraction=fraction,summary=summary,ids=ids)


def family_risk(records,now,family):
    """Local, expiring risk reduction, applied to the entire trade budget.

    Closed outcomes only; independent long impulse, short impulse and trend
    evidence. The existing cohort evidence prior, clipping and decay are reused
    without fitting a new threshold to any year. A positive prior and expiration
    restore participation; reduction can never become a permanent zero.
    """
    local=[dict(r,side=1,cohort='family') for r in records if r.get('family')==family]
    return cohort_confirmation(local,now,1,'family')


def risk_state(records, now, cash, initial=3000., *, enabled=True, probe=False):
    eligible = sorted((r for r in records if r['closed'] <= now), key=lambda r: (r['closed'], r['id']))
    equity = float(initial)
    observations = [(eligible[0]['closed'] - 1 if eligible else now, equity)]
    for r in eligible:
        equity += r['profit']
        observations.append((r['closed'], equity))
    recent_equity = [v for t, v in observations if now - 30 * 86400 <= t <= now]
    peak = max([cash, *recent_equity])
    drawdown = max(0., 1 - cash / peak) if peak > 0 else 0.
    scale = max(.25, 1 - drawdown / .20) if enabled else 1.
    side = {}
    for direction in (-1, 1):
        recent = [r for r in eligible if r['side'] == direction and r['closed'] >= now - 60 * 86400][-12:]
        total = math.fsum(min(5., r['r']) for r in recent)
        failures = 0
        for r in reversed(recent):
            if r['r'] > .1:
                break
            failures += int(r['r'] < -.1)
        adverse = len(recent) >= 4 and total < 0 and failures >= 3
        # Age out stale adverse evidence; never require recovery to an old all-time peak.
        age = now - recent[-1]['closed'] if recent else math.inf
        fraction = .25 if probe and adverse and age < 14 * 86400 else 1.
        side[direction] = dict(scale=scale, probe_fraction=fraction, count=len(recent), capped_r=total,
                               failures=failures, latest_close=recent[-1]['closed'] if recent else None)
    return dict(drawdown=drawdown, reference_peak=peak, sides=side)


def added_quantity(*, target, held, anchor, rate, stop, side, fee, budget, room):
    existing = held * max(0., side * (anchor - stop) + fee * (anchor + stop))
    incremental = side * (rate - stop) + fee * (rate + stop)
    if incremental <= 0 or side * (rate - stop) <= 0:
        return 0.
    return max(0., min(target - held, room, (budget - existing) / incremental))
