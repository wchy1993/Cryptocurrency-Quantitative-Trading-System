"""Two-sided dislocations between traded futures prices and public mark prices."""
from pathlib import Path

import numpy as np
import pandas as pd


def frame_for(directory, pair, threshold, until=None):
    stem = pair.replace('/', '_').replace(':', '_')
    bars = pd.read_feather(directory / (stem+'-1h-futures.feather')).set_index('date')
    mark = pd.read_feather(directory / (stem+'-1h-mark.feather'), columns=['date','close']).set_index('date').close
    if until is not None:
        bars = bars[bars.index < until]
        mark = mark[mark.index < until]
    return features(bars, mark, threshold)


def features(bars, mark, threshold):
    f = bars.asfreq('h').copy()
    mark = mark.reindex(f.index)
    c, h, l = f.close, f.high, f.low
    prev = c.shift()
    tr = pd.concat([h-l, (h-prev).abs(), (l-prev).abs()], axis=1).max(axis=1)
    f['recovery_atr'] = tr.ewm(alpha=1/24, adjust=False, min_periods=48).mean()
    gap = c / mark - 1
    f['mark_close'] = mark
    f['fb_box_id'] = 0
    f['fb_valid'] = c.notna() & (mark>0) & c.rolling(25).count().eq(25)
    ready = (f.fb_valid & (c*f.volume).rolling(24).sum().ge(5_000_000) & f.volume.gt(0)
             & c.expanding().count().ge(720) & (f.recovery_atr/c).between(.002,.05))
    f['fb_long'] = ready & gap.le(-threshold)
    f['fb_short'] = ready & gap.ge(threshold)
    f['fb_score_long'] = -gap
    f['fb_score_short'] = gap
    f['date'] = f.index
    return f


def still_dislocated(price, mark, side, threshold):
    return side*(mark-price)/price >= max(.0026, threshold/2)
