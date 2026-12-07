"""Build 15-minute signals using only synchronized closes and finished hourly risk data."""
import numpy as np
import pandas as pd


def features(directory, mark_dir, pair, tape, threshold, until=None):
    stem = pair.replace('/', '_').replace(':', '_')
    quarter = pd.read_feather(directory / f'{stem}-15m-futures.feather').set_index('date')
    hourly = pd.read_feather(directory / f'{stem}-1h-futures.feather').set_index('date').asfreq('h')
    mark = pd.read_parquet(mark_dir / f'{stem}.parquet').mark
    if until is not None:
        quarter = quarter.loc[quarter.index < until]
        hourly = hourly.loc[hourly.index < until]
    quarter = quarter.loc[quarter.index >= mark.index[0]].copy()
    close_time = quarter.index + pd.Timedelta(minutes=15)
    known_hour = close_time.floor('h') - pd.Timedelta(hours=1)
    closes = hourly.close
    previous = closes.shift()
    ranges = pd.concat([hourly.high - hourly.low, (hourly.high - previous).abs(),
                        (hourly.low - previous).abs()], axis=1)
    atr = ranges.max(axis=1).ewm(alpha=1/24, adjust=False, min_periods=48).mean()
    liquid = ((closes * hourly.volume).rolling(24).sum().ge(5_000_000)
              & closes.rolling(25).count().eq(25) & closes.expanding().count().ge(720))
    quarter['recovery_atr'] = atr.reindex(known_hour).to_numpy()
    quarter['mark_close'] = mark.reindex(quarter.index)
    times, raw = tape.arrays(pair)
    final_minute = close_time.as_unit('s').asi8 - 60
    indices = np.minimum(times.searchsorted(final_minute), len(times) - 1)
    aligned = (times[indices] == final_minute) & np.isclose(raw[indices, 3], quarter.close, rtol=1e-7, atol=1e-12)
    quarter['fb_valid'] = aligned & quarter.mark_close.gt(0) & quarter.volume.gt(0)
    ready = (quarter.fb_valid & liquid.reindex(known_hour, fill_value=False).to_numpy()
             & (quarter.recovery_atr / quarter.close).between(.002, .05))
    gap = quarter.close / quarter.mark_close - 1
    quarter['fb_long'] = ready & gap.le(-threshold)
    quarter['fb_short'] = ready & gap.ge(threshold)
    quarter['fb_score_long'] = -gap
    quarter['fb_score_short'] = gap
    quarter['fb_box_id'] = 0
    quarter['date'] = quarter.index
    return quarter
