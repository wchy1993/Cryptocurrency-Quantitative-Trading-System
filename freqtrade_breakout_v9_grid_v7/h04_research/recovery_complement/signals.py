"""Closed-hour signals for a single supplementary futures position."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FAMILIES = ('sweep', 'relative_reversal', 'trend_retest', 'range_release', 'crowding_turn',
            'crowding_squeeze', 'spike_fade', 'trend_failure')
EXITS = {'balanced': (2.0, 2.2, 24), 'short_target': (2.4, 1.8, 24)}


def hourly_inputs(directory, pair):
    stem = pair.replace('/', '_').replace(':', '_')
    bars = pd.read_feather(directory / (stem + '-1h-futures.feather')).set_index('date')
    rates = pd.read_feather(directory / (stem + '-1h-funding_rate.feather'), columns=['date', 'open'])
    return bars, rates.set_index('date').open


def build(bars, benchmark, rates, families=FAMILIES):
    bars = bars.asfreq('h')
    o, h, l, c, v = (bars[k] for k in ('open', 'high', 'low', 'close', 'volume'))
    prev = c.shift()
    tr = pd.concat([h-l, (h-prev).abs(), (l-prev).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/24, adjust=False, min_periods=48).mean()
    frac = atr/c
    span = (h-l).replace(0, np.nan)
    clv = (c-l)/span
    vol = v/v.rolling(48).median().shift().replace(0, np.nan)
    btc = benchmark.reindex(c.index)
    rel24 = (c.pct_change(24, fill_method=None) - btc.pct_change(24, fill_method=None))/frac
    rel72 = (c.pct_change(72, fill_method=None) - btc.pct_change(72, fill_method=None))/frac
    fast = c.ewm(span=16, adjust=False).mean()
    slow = c.ewm(span=96, adjust=False).mean()
    prior_high = h.rolling(24).max().shift()
    prior_low = l.rolling(24).min().shift()
    # A decision after this bar closes sees at most the fixing known at its open.
    fund = rates.reindex(c.index, method='ffill', tolerance=pd.Timedelta(hours=12))
    valid = c.notna() & frac.notna() & c.rolling(25).count().eq(25)
    ready = valid & c.expanding().count().ge(720) & (c*v).rolling(24).sum().ge(5_000_000) & frac.between(.006, .05) & v.gt(0)
    out = pd.DataFrame(dict(open=o, high=h, low=l, close=c, volume=v, recovery_atr=atr, fb_valid=valid, fb_box_id=0),index=c.index)
    out['date'] = out.index
    vol_score = np.log1p(vol.clip(0,10))
    for family in families:
        for side, label in ((1,'long'),(-1,'short')):
            position = clv if side == 1 else 1-clv
            turn = (side*(c-prev)>0) & (side*(c-o)>0)
            rs, trend = side*rel24, side*rel72
            wick = (np.minimum(o,c)-l)/span if side == 1 else (h-np.maximum(o,c))/span
            boundary = prior_low if side == 1 else prior_high
            extreme = l if side == 1 else h
            if family == 'sweep':
                excursion = side*(boundary-extreme)/atr
                mask = (excursion>0) & (side*(c-boundary)>0) & (wick>.32) & (position>.64) & (vol>.85)
                score = excursion.clip(0,4) + 2*wick + vol_score
            elif family == 'relative_reversal':
                stretch = -rs.shift()
                mask = (stretch>3.0) & turn & (position>.65) & (vol>.85)
                score = stretch.clip(0,12) + position + vol_score
            elif family == 'trend_retest':
                mask = (trend>2) & (side*(fast-slow)>0) & (side*(extreme-fast)<0) & (side*(c-fast)>0) & turn & (position>.65)
                score = trend.clip(0,12) + position + vol_score
            elif family == 'range_release':
                edge = prior_high if side == 1 else prior_low
                excess = side*(c-edge)/atr
                tight = tr.ewm(span=8,adjust=False).mean().shift()/atr.shift()
                mask = (excess>0) & (tight<1.05) & (rs>0) & (position>.73) & (vol>1.5)
                score = excess.clip(0,5) + vol_score + position
            elif family == 'crowding_turn':
                carry = -side*fund
                mask = (carry>=.00035) & turn & (position>.65) & (vol>.7)
                score = (1000*carry).clip(0,15) + position + vol_score
            elif family == 'crowding_squeeze':
                carry = -side*fund
                mask = (carry>=.00025) & (rs>1.0) & (side*(c-fast)>0) & turn & (position>.6)
                score = (1000*carry).clip(0,15) + rs.clip(0,6) + position
            elif family == 'spike_fade':
                stretch = -side*(prev-c.shift(4))/atr.shift()
                mask = (stretch>2.0) & (vol.shift()>1.5) & turn & (position>.68) & (wick>.15)
                score = stretch.clip(0,10) + vol_score + position
            elif family == 'trend_failure':
                # A countertrend bounce fails back through the fast trend.
                bounce = -side*(prev-c.shift(4))/atr.shift()
                mask = (trend>2) & (side*(c-slow)>0) & (bounce>.8) & turn & (position>.65) & (vol>.8)
                score = trend.clip(0,10) + bounce.clip(0,5) + position
            else:
                raise ValueError(family)
            out[family+'_'+label] = score.where(ready & mask & np.isfinite(score))
    return out
