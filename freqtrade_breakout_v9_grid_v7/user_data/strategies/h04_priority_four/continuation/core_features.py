"""Causal structural features and independent entry hypotheses. No fitted dates/coins."""
from __future__ import annotations

import numpy as np
import pandas as pd


def indicators(raw):
    f = raw[['date', 'open', 'high', 'low', 'close', 'volume']].copy().reset_index(drop=True)
    f['date'] = pd.to_datetime(f.date, utc=True).dt.as_unit('ns')
    assert f.date.is_unique and f.date.is_monotonic_increasing
    previous = f.close.shift().fillna(f.close)
    tr = pd.concat([f.high - f.low, (f.high - previous).abs(), (f.low - previous).abs()], axis=1).max(axis=1)
    f['atr'] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    f['atr_slow'] = tr.ewm(alpha=1 / 96, adjust=False).mean()
    for period in (21, 48, 55, 200, 480):
        f[f'ema{period}'] = f.close.ewm(span=period, adjust=False).mean()
    f['roc4'] = f.close.pct_change(4, fill_method=None)
    f['roc24'] = f.close.pct_change(24, fill_method=None)
    f['slope55'] = (f.ema55 - f.ema55.shift(12)) / f.atr
    f['slope200'] = (f.ema200 - f.ema200.shift(24)) / f.atr
    for n in (4, 12, 24):
        f[f'eff{n}'] = (f.close - f.close.shift(n)) / f.close.diff().abs().rolling(n).sum().replace(0, np.nan)
    for n in (6, 12, 24, 72):
        f[f'high{n}'] = f.high.shift().rolling(n, min_periods=n).max()
        f[f'low{n}'] = f.low.shift().rolling(n, min_periods=n).min()
    f['compression'] = f.atr.shift() / f.atr_slow.shift()
    f['body_atr'] = (f.close - f.open).abs() / f.atr
    f['volume_ratio'] = f.volume / f.volume.shift().rolling(20, min_periods=20).mean().replace(0, np.nan)
    f['quote24'] = (f.close * f.volume).rolling(24).sum()
    f['age'] = np.arange(len(f))
    span = (f.high - f.low).clip(lower=1e-12)
    f['close_position'] = (f.close - f.low) / span
    f['ema_distance'] = (f.close - f.ema55) / f.atr
    day = f.date.dt.floor('D')
    daily = f.groupby(day).agg(high=('high', 'max'), low=('low', 'min'), close=('close', 'last'))
    dual = pd.concat([daily.high.shift().rolling(5).max() - daily.close.shift().rolling(5).min(),
                      daily.close.shift().rolling(5).max() - daily.low.shift().rolling(5).min()], axis=1).max(axis=1)
    f['dual_range'] = day.map(dual)
    opening = f.groupby(day).open.transform('first')
    f['upper_band'] = opening + .70 * f.dual_range
    f['lower_band'] = opening - .60 * f.dual_range
    f['extension_long'] = (f.close - f.upper_band) / f.atr
    f['extension_short'] = (f.lower_band - f.close) / f.atr
    f['range_atr'] = f.dual_range / f.atr
    h = f.set_index('date')[['open','high','low','close','volume']].resample('4h', label='left', closed='left').agg(
        dict(open='first', high='max', low='min', close='last', volume='sum'))
    counts = f.set_index('date').close.resample('4h', label='left', closed='left').count()
    h = h.loc[counts.eq(4)].copy()
    tr4 = pd.concat([h.high-h.low, (h.high-h.close.shift()).abs(), (h.low-h.close.shift()).abs()], axis=1).max(axis=1)
    h['atr4'] = tr4.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    h['ema4_20'] = h.close.ewm(span=20, adjust=False, min_periods=20).mean()
    h['ema4_50'] = h.close.ewm(span=50, adjust=False, min_periods=50).mean()
    h['slope4'] = (h.ema4_20-h.ema4_20.shift(3))/h.atr4
    h['slow_slope4'] = (h.ema4_50-h.ema4_50.shift(3))/h.atr4
    h['persistence4'] = (h.ema4_20>h.ema4_50).rolling(8, min_periods=8).sum()
    h['h4_prior_high']=h.high.shift()
    h['h4_close_position']=(h.close-h.low)/(h.high-h.low).clip(lower=1e-12)
    h.index = h.index + pd.Timedelta(hours=4)
    columns = ['atr4','ema4_20','ema4_50','slope4','slow_slope4','persistence4','h4_prior_high','h4_close_position']
    complete = pd.merge_asof(pd.DataFrame({'available':f.date+pd.Timedelta(hours=1)}),
        h[columns].rename_axis('h4_available').reset_index(), left_on='available', right_on='h4_available', direction='backward')
    for c in columns:
        f[c] = complete[c].to_numpy()
    f['h4_available'] = complete.h4_available
    f['roc168'] = f.close.pct_change(168, fill_method=None)
    f['trend_broken4']=((f.close<f.ema4_50)&(f.close.shift()<f.ema4_50.shift())).astype(int)
    return f


def attach_quarters(frame, quarters):
    q = quarters[['date', 'open', 'high', 'low', 'close', 'volume']].copy()
    q['date'] = pd.to_datetime(q.date, utc=True).dt.as_unit('ns')
    q['hour'] = q.date.dt.floor('h')
    q['part'] = q.date.dt.minute // 15
    q = q.loc[q.date.dt.minute.isin([0, 15, 30, 45]) & q.date.dt.second.eq(0)]
    assert not q.duplicated(['hour', 'part']).any()
    wide = q.pivot(index='hour', columns='part', values=['open', 'high', 'low', 'close', 'volume'])
    required = [(c, n) for c in ['open', 'high', 'low', 'close', 'volume'] for n in range(4)]
    wide = wide.reindex(columns=pd.MultiIndex.from_tuples(required)).dropna()
    result = pd.DataFrame(index=wide.index)
    result['q_ready'] = True
    for part in range(4):result[f'qclose{part}']=wide['close'][part]
    result['last30_return'] = wide['close'][3] / wide['open'][2] - 1
    result['first30_return'] = wide['close'][1] / wide['open'][0] - 1
    result['last15_return'] = wide['close'][3] / wide['open'][3] - 1
    quarter_range = (wide['high'][3] - wide['low'][3]).clip(lower=1e-12)
    result['last15_close_position'] = (wide['close'][3] - wide['low'][3]) / quarter_range
    result['last15_volume_share'] = wide['volume'][3] / wide['volume'].sum(axis=1).replace(0, np.nan)
    result['path_efficiency'] = (wide['close'][3] - wide['open'][0]) / sum(
        (wide['close'][i] - (wide['open'][0] if i == 0 else wide['close'][i - 1])).abs() for i in range(4)
    ).replace(0, np.nan)
    f = frame.merge(result.rename_axis('date').reset_index(), on='date', how='left', validate='one_to_one')
    f['q_ready'] = f.q_ready.fillna(False).astype(bool)
    return f


def membership(dates, pair, universe):
    available = pd.DatetimeIndex(dates).as_unit('s').asi8 + 3600
    boundaries = np.array([int(pd.Timestamp(k).timestamp()) for k in sorted(universe['weeks'])])
    states = [pair in universe['weeks'][k]['members'] for k in sorted(universe['weeks'])]
    idx = np.searchsorted(boundaries, available, side='right') - 1
    return (idx >= 0) & np.array(states, dtype=bool)[np.maximum(idx, 0)]


def market_context(frames, universe):
    above, slow, efficient = {}, {}, {}
    for pair, f in frames.items():
        valid = (f.age >= 480) & membership(f.date, pair, universe)
        index = pd.DatetimeIndex(f.date)
        above[pair] = pd.Series((f.close > f.ema21).astype(float).where(valid).to_numpy(), index=index)
        slow[pair] = pd.Series((f.close > f.ema480).astype(float).where(valid).to_numpy(), index=index)
        efficient[pair] = pd.Series(f.eff12.abs().where(valid).to_numpy(), index=index)
    a, s, e = pd.DataFrame(above), pd.DataFrame(slow), pd.DataFrame(efficient)
    context = pd.DataFrame({'breadth': a.mean(axis=1).where(a.count(axis=1) >= 10),
                            'slow_breadth': s.mean(axis=1).where(s.count(axis=1) >= 10),
                            'market_efficiency': e.mean(axis=1).where(e.count(axis=1) >= 10)})
    context['breadth_change4'] = context.breadth.diff(4)
    for pair, label in [('BTC/USDT:USDT', 'btc'), ('ETH/USDT:USDT', 'eth')]:
        f = frames[pair].set_index('date')
        context[label + '_roc4'] = f.roc4
        context[label + '_trend'] = (f.ema55 - f.ema200) / f.atr
    return context.rename_axis('date').reset_index()


def relative_strength(frames):
    """Cross-sectional rank among contemporaneously tradable members only."""
    strength={}
    for pair,f in frames.items():
        value=f.roc168/(f.atr4/f.close).replace(0,np.nan)
        strength[pair]=pd.Series(value.where(f.member&f.age.ge(600)).to_numpy(),index=f.date)
    return pd.DataFrame(strength).rank(axis=1,pct=True,method='average')


def score(frame):
    """Four different pre-entry dimensions; body/volume are not repeatedly counted."""
    f = frame.copy()
    compression = ((1.35 - f.compression) / .6).clip(0, 1)
    for side, sign in [('long', 1), ('short', -1)]:
        path = ((sign * f.path_efficiency + 1) / 2).clip(0, 1)
        trend = ((sign * f.slope55 + .25) / 1.25).clip(0, 1)
        extension = f['extension_' + side]
        location = ((3.5 - extension) / 3).clip(0, 1)
        f['score_' + side] = .25 * compression + .25 * path + .25 * trend + .25 * location
        close_pos = f.close_position if sign == 1 else 1 - f.close_position
        alignment = sign * (f.close - f.ema48) / f.atr
        f['legacy_quality_' + side] = (.30 * f.volume_ratio.clip(0, 3) + .25 * f.body_atr.clip(0, 2)
            + .20 * close_pos.clip(0, 1) + .15 * (alignment.clip(lower=-1) + 1).clip(0, 2)
            + .10 * extension.clip(0, 1.5))
    return f


def _cq15_signals(frame, parameters, spacing_state=None):
    """All timestamps are signal-hour starts; orders become eligible one hour later."""
    f = frame.copy()
    ready = f.q_ready & f.member & f.age.ge(600) & f.quote24.ge(parameters.get('quote_min', 5_000_000))
    long_market = f.btc_roc4.le(.02) & f.eth_roc4.le(parameters.get('eth_cap', .015))
    long_cross = f.close.shift().le(f.upper_band) & f.close.gt(f.upper_band)
    short_cross = f.close.shift().ge(f.lower_band) & f.close.lt(f.lower_band)
    long = (ready & long_market & long_cross & f.legacy_quality_long.ge(1.8)
        & f.body_atr.ge(1.7) & f.extension_long.ge(.7) & f.range_atr.between(0, 5.5))
    short = (ready & f.btc_roc4.ge(-.02) & short_cross & f.legacy_quality_short.ge(1.)
        & f.extension_short.ge(.25) & f.range_atr.between(0, 7.5) & f.breadth.le(.3))
    long &= (f.last30_return > 0) | (f.close_position >= .7)
    if parameters.get('legacy_signals', False):
        long = f.legacy_long.astype(bool) & f.member & long_market
        short = f.legacy_short.astype(bool) & f.member & f.btc_roc4.ge(-.02)
    long &= f.score_long.ge(parameters.get('quality_min', 0.))
    short &= f.score_short.ge(parameters.get('quality_min', 0.))
    if parameters.get('expanded_long_ceiling') is not None:
        # An oversized impulse is not given the narrow impulse stop. It may
        # still qualify independently for the slower, structurally sized branch.
        long &= f.body_atr.lt(float(parameters['expanded_long_ceiling']))
    if parameters.get('long_trend', False):
        long &= f.slope200.gt(0) & f.close.gt(f.ema480)
    if parameters.get('short_structure', False):
        short &= f.close.lt(f.low24) & f.last15_close_position.le(.55)
        short &= f.slope55.lt(0) & f.ema_distance.ge(-5)
        short &= (f.breadth_change4 <= .05) & (f.last30_return < 0)
    if parameters.get('short_reclaim_guard', False):
        # A short must still be below the actual breached level at hour close;
        # reject an already-rebounding final quarter, without waiting another hour.
        short &= f.last15_return.le(0) & f.last15_close_position.le(.6)
        short &= f.ema_distance.ge(-6.) & f.breadth_change4.le(.1)
    if parameters.get('short_intrahour_hold',False):
        short &= f.volume_ratio.ge(2.) | f.qclose2.lt(f.lower_band)
    if parameters.get('actual_structure',False):
        long &= f.close.gt(f.high24)
        short &= f.close.lt(f.low24)
    if parameters.get('disable_impulse', False):
        long &= False
        short &= False
    if parameters.get('disable_long_impulse',False):long &= False
    continuation = pd.Series(False, index=f.index)
    if parameters.get('continuation', False):
        continuation_market=f.btc_roc4.le(.02)
        if parameters.get('trend_eth_cap',.015) is not None:
            continuation_market &= f.eth_roc4.le(parameters.get('trend_eth_cap',.015))
        n = int(parameters.get('channel_hours', 12))
        level = f['high' + str(n)]
        continuation = (ready & continuation_market & (f.ema55 > f.ema200) & f.slope55.gt(.2)
            & f.slope200.gt(0) & f.close.gt(level) & f.close.shift().le(level.shift())
            & f.compression.le(parameters.get('compression_max', 1.15))
            & f.body_atr.between(.25, 2.5) & f.volume_ratio.ge(1.1)
            & f.ema_distance.le(5) & f.last30_return.gt(0)
            & f.close_position.ge(.65) & f.eff24.ge(.15))
        if parameters.get('continuation_model') == 'reclaim4h':
            atr4 = f.atr4
            recent_low = f.low.shift().rolling(12).min()
            prior_high = f.high.shift().rolling(48).max()
            depth = (prior_high - recent_low) / atr4
            extension = (f.close - f.ema4_20) / atr4
            continuation = (ready & continuation_market & f.ema4_20.gt(f.ema4_50) & f.slope4.gt(.05)
                & f.slow_slope4.gt(0) & f.persistence4.ge(6) & f.close.gt(f.ema480) & f.roc168.gt(0)
                & recent_low.le(f.ema4_20+.35*atr4) & recent_low.ge(f.ema4_50-.25*atr4)
                & depth.between(.8,4.) & extension.between(-.25,2.5)
                & f.close.gt(f.high.shift()) & f.close.gt(f.ema21) & f.close.gt(f.open)
                & f.close_position.ge(.6) & f.volume_ratio.ge(.8))
            if parameters.get('ordered_pullback', False):
                old_low = f.low.shift(13).rolling(36).min()
                continuation &= recent_low.gt(old_low+.1*atr4) & f.close.gt(f.high.shift().rolling(3).max())
        elif parameters.get('continuation_model') == 'slow_channel':
            hours = int(parameters.get('trend_channel_hours', 168))
            level = f.high.shift().rolling(hours, min_periods=hours).max()
            continuation = (ready & continuation_market & f.close.gt(level) & f.close.shift().le(level.shift())
                & f.ema4_20.gt(f.ema4_50) & f.slow_slope4.gt(0)
                & f.close.gt(f.ema480) & f.roc168.gt(0)
                & f.close_position.ge(.6) & f.last30_return.gt(0))
            if parameters.get('require_consolidation', False):
                continuation &= f.compression.le(1.05) & f.eff24.abs().le(.5)
        elif parameters.get('continuation_model')=='pause4h':
            range48=f.high.shift().rolling(48).max()-f.low.shift().rolling(48).min()
            compressed=(f.high12-f.low12).le(2*f.atr4)&(f.high12-f.low12).le(.6*range48)
            quiet=f.volume.shift().rolling(8).mean().lt(f.volume.shift(9).rolling(24).mean())
            extension=(f.close-f.ema4_20)/f.atr4
            continuation=(ready&continuation_market&f.ema4_20.gt(f.ema4_50)&f.slope4.gt(.05)
                &f.slow_slope4.gt(0)&f.persistence4.ge(6)&f.close.gt(f.ema480)&f.roc168.gt(0)
                &compressed&quiet&f.low12.ge(f.ema4_20-.25*f.atr4)
                &f.close.gt(f.high12)&f.close.gt(f.open)&f.close_position.ge(.6)
                &f.volume_ratio.ge(1.2)&extension.between(0.,3.25))
        else:
            # The initial structural invalidation must be executable without a huge risk distance.
            continuation &= ((f.close - f.low6) / f.atr).between(.6, 3.5)
        if parameters.get('leader_entry',False):
            continuation &= f.strength_rank.ge(parameters.get('strength_min',.7)) & f.volume_ratio.ge(parameters.get('leader_volume_min',1.))
            if parameters.get('trend_weekly_max',.5) is not None:continuation &= f.roc168.le(parameters.get('trend_weekly_max',.5))
        if parameters.get('higher_bar_confirmation',False):
            continuation &= f.h4_available.eq(f.date+pd.Timedelta(hours=1)) & f.close.gt(f.h4_prior_high) & f.h4_close_position.ge(.6)
            continuation &= (f.atr4/f.close).between(.003,.12)
        if parameters.get('trend_market',False):
            continuation &= f.btc_trend.gt(0) & f.slow_breadth.ge(.5)
        if parameters.get('trend_extension_guard',False):
            continuation &= ((f.close-f.ema4_20)/f.atr4).between(0.,3.)
        if parameters.get('trend_structural',False):
            hours=int(parameters.get('trend_channel_hours',72))
            level=f.high.shift().rolling(hours,min_periods=hours).max()
            extension=(f.close-level)/f.atr4
            continuation &= f.body_atr.le(1.7) & extension.le(.5) & f.low12.ge(f.ema4_50) & f.compression.le(1.1)
    # C-quality round: completed signal-hour observations only. These gates
    # cannot alter risk budgets, order sizing, stops, additions or exits.
    original_masks = (long.copy(), short.copy(), continuation.copy())
    if parameters.get('entry_long_climax'):
        extreme=f.body_atr.ge(4.)
        if parameters['entry_long_climax']=='conditional':
            sustained=f.last30_return.ge(f.first30_return)&f.last15_volume_share.ge(.25)
            extreme &= ~sustained
        elif parameters['entry_long_climax']=='weak_structure':
            extreme &= f.slow_slope4.le(.1)
        elif parameters['entry_long_climax']=='late_surge':
            # An outsized move concentrated in the final half hour has
            # not yet demonstrated sustained acceptance of the new level.
            extreme=f.body_atr.ge(2.8)&(f.last30_return*f.close/f.atr).gt(2.)
        long &= ~extreme
    if parameters.get('entry_short_reclaim'):
        short &= ~(f.last15_return.gt(0)&f.last15_close_position.gt(.8))
    if parameters.get('entry_short_disorder'):
        short &= ~(f.market_efficiency.lt(.15)&f.volume_ratio.lt(2.))
    if parameters.get('entry_continuation_leader'):
        continuation &= f.strength_rank.ge(.8)
    if parameters.get('entry_continuation_disorder'):
        continuation &= ~(f.market_efficiency.lt(.15)&f.strength_rank.lt(.8))
    if parameters.get('entry_continuation_volume_min') is not None:
        # A reclaim should still attract participation into the completed
        # hour close. 15/20% test meaningful shortfalls from a uniform 25%.
        continuation &= f.last15_volume_share.ge(float(parameters['entry_continuation_volume_min']))
    if parameters.get('entry_continuation_weak_followthrough'):
        continuation &= ~(f.last15_volume_share.lt(.2)&f.path_efficiency.lt(.8))
    if parameters.get('entry_continuation_crowded_reclaim'):
        continuation &= ~(f.breadth_change4.gt(.4)&f.last15_volume_share.lt(.2))
    if parameters.get('entry_short_support_failure'):
        short &= ~(f.close.ge(f.low24)&f.last15_return.gt(0))
    if parameters.get('entry_impulse_recoil'):
        long &= ~(f.last15_return.lt(0)&f.last15_close_position.lt(.2)&f.slope55.lt(.2))
        short &= ~(f.last15_return.gt(0)&f.last15_close_position.gt(.8)&f.slope55.gt(-.2))
    if parameters.get('entry_geometry_quality'):
        for sign,side in [(1,'long'),(-1,'short')]:
            path=((sign*f.path_efficiency+1)/2).clip(0,1)
            compressed=((1.35-f.compression)/.6).clip(0,1)
            location=((3.5-f['extension_'+side])/3).clip(0,1)
            trend=((sign*f.slope55+.25)/1.25).clip(0,1)
            f['entry_quality_'+side]=.10*compressed+.40*path+.30*location+.20*trend
        long &= f.entry_quality_long.ge(.5)
        short &= f.entry_quality_short.ge(.5)
    filtered_masks = (long, short, continuation)
    if parameters.get('entry_filter_after_spacing'):
        # A rejected economic event still consumes its original cooldown.
        # It cannot immediately become a slower continuation of the same
        # impulse or displace the next already-admitted event in the gap.
        long, short, continuation = original_masks
    f['family'] = np.select([long, short, continuation], [1, -1, 2], default=0).astype(np.int8)
    # Causal event spacing. Reset by elapsed time only, never a future outcome.
    gap = int(parameters.get('signal_gap_hours', 6))
    last = ({-1:-10**12,1:-10**12,2:-10**12} if spacing_state is None else
            {int(k):int(v) for k,v in spacing_state['last'].items()})
    processed=-1 if spacing_state is None else int(spacing_state['processed_age'])
    for i in np.flatnonzero(f.family.to_numpy()):
        age=int(f.age.iat[i])
        if age<=processed:
            f.loc[i,'family']=0
            continue
        direction=int(f.family.iat[i]) if parameters.get('revision_family_cooldown') else 1 if f.family.iat[i]>0 else -1
        if age-last[direction]<gap:f.loc[i,'family']=0
        else:last[direction]=age
    f.attrs['spacing_state']=dict(last=last,processed_age=int(f.age.iloc[-1]))
    if parameters.get('entry_filter_after_spacing'):
        for family,allowed in zip((1,-1,2),filtered_masks):
            f.loc[f.family.eq(family)&~allowed,'family']=0
    f['entry_score'] = np.where(f.family < 0, f.score_short, f.score_long)
    if parameters.get('entry_geometry_quality'):
        f['entry_score']=np.where(f.family<0,f.entry_quality_short,f.entry_quality_long)
    if parameters.get('rank_model')=='compression':
        f.loc[f.family.abs().eq(1),'entry_score']=1./(1.+f.loc[f.family.abs().eq(1),'range_atr'])
    if parameters.get('leader_entry',False):
        f.loc[f.family.eq(2),'entry_score']=f.loc[f.family.eq(2),'strength_rank']
    if parameters.get('continuation_rank')=='balanced':
        ranked=.6*f.strength_rank+.2*(f.slope4/3).clip(0,1)+.2*f.close_position-.1*((f.close-f.ema4_20)/(4*f.atr4)).clip(0,1)
        f.loc[f.family.eq(2),'entry_score']=ranked
    model=parameters.get('entry_continuation_rank')
    if model:
        mask=f.family.eq(2)
        score=f.entry_score.copy()
        if model=='participation':
            score-=.2*((.25-f.last15_volume_share)/.25).clip(0,1)
        elif model=='path':
            score+=.2*f.path_efficiency.clip(0,1)
        elif model=='combined':
            score+=.1*f.path_efficiency.clip(0,1)-.1*((.25-f.last15_volume_share)/.25).clip(0,1)
        elif model=='structure':
            distance=np.maximum((f.close-f.low6)/f.atr4+.25,1.25)
            score-=.2*((distance-1.25)/1.75).clip(0,1)
        elif model=='acceleration':
            score+=.2*(f.strength_rank-f.strength_rank.shift(24)).clip(-1,1).fillna(0)
        elif model=='compression':
            score+=.2*((.65-f.atr/f.atr4)/.25).clip(0,1)
        elif model=='slow_trend':
            score+=.2*(f.slow_slope4/.4).clip(0,1)
        elif model=='persistent_path':
            score+=.2*f.eff12.clip(0,1)
        elif model=='fresh_reclaim':
            # Prefer the final half-hour establishing the reclaim, rather
            # than an early spike which only remains above the level.
            score+=.2*((f.last30_return-f.first30_return)/(f.atr/f.close)).clip(-1,1)
        elif model=='relative_reclaim':
            score+=.2*((f.roc4-f.btc_roc4)/(f.atr4/f.close)).clip(-1,1)
        elif model=='ordered_path':
            score+=.1*f.path_efficiency.clip(0,1)+.1*((.65-f.atr/f.atr4)/.25).clip(0,1)
        elif model=='multiscale_path':
            score+=.1*f.path_efficiency.clip(0,1)+.1*f.eff12.clip(0,1)
        elif model=='regime_path':
            weight=f.slow_breadth.clip(0,1)
            score+=.2*((1-weight)*f.path_efficiency.clip(0,1)+weight*f.eff12.clip(0,1))
        elif model=='balanced_quality':
            score=.4*f.strength_rank+.2*f.path_efficiency.clip(0,1)+.2*(f.slow_slope4/.4).clip(0,1)+.2*f.close_position
            score-=.1*((f.close-f.ema4_20)/(4*f.atr4)).clip(0,1)
        else:raise ValueError(model)
        f.loc[mask,'entry_score']=score.loc[mask]
    if parameters.get('entry_impulse_climax_rank'):
        mask=f.family.eq(1)
        f.loc[mask,'entry_score']-=.2*((f.loc[mask,'body_atr']-2.8)/2.8).clip(0,1)
    if parameters.get('entry_impulse_structure_rank'):
        # Breach distance is ranked, without moving the fixed C stop or
        # excluding early reversals with a slow moving-average veto.
        short_mask=f.family.eq(-1)
        f.loc[short_mask,'entry_score']+=.2*((f.low6-f.close)/f.atr).clip(0,1).loc[short_mask]
        long_mask=f.family.eq(1)
        f.loc[long_mask,'entry_score']+=.2*(f.slope55/1.5).clip(0,1).loc[long_mask]
    if parameters.get('preempt_continuation',False):
        f.loc[f.family.abs().eq(1),'entry_score']+=2.
    f['entry_stop_distance'] = np.where(f.family == 2, f.close - f.low6 + .15 * f.atr,
                                       parameters.get('impulse_stop_atr', .85) * f.atr)
    if parameters.get('continuation_model') in ('reclaim4h','pause4h'):
        structural = np.maximum(f.close-f.low6+.25*f.atr4,1.25*f.atr4)
        f.loc[f.family.eq(2), 'entry_stop_distance'] = structural
        f.loc[f.family.eq(2) & (structural > 3*f.atr4), 'family'] = 0
    if parameters.get('continuation_model') == 'slow_channel':
        f.loc[f.family.eq(2), 'entry_stop_distance'] = 2.*f.atr4
    if parameters.get('initial_stop_model')=='structure' or parameters.get('structural_stop_cohort'):
        long_level=np.maximum(f.upper_band,f.high24) if parameters.get('actual_structure',False) else f.upper_band
        short_level=np.minimum(f.lower_band,f.low24) if parameters.get('actual_structure',False) else f.lower_band
        long_distance=np.maximum(.85*f.atr,f.close-long_level+.25*f.atr)
        short_distance=np.maximum(.85*f.atr,short_level-f.close+.25*f.atr)
        cohort=parameters.get('structural_stop_cohort')
        long_mask=f.family.eq(1)&(f.body_atr.ge(2.8) if cohort else True)
        short_mask=f.family.eq(-1)&(f.volume_ratio.lt(2.) if cohort=='fragile' else False if cohort else True)
        f.loc[long_mask,'entry_stop_distance']=long_distance
        f.loc[short_mask,'entry_stop_distance']=short_distance
        f.loc[(long_mask|short_mask)&f.entry_stop_distance.gt(3*f.atr),'family']=0
    if parameters.get('only_side') == 'long':
        f.loc[f.family.lt(0), 'family'] = 0
    elif parameters.get('only_side') == 'short':
        f.loc[f.family.gt(0), 'family'] = 0
    return f



def prior_extreme_position(series,window,maximum):
    """Last occurrence of an extreme in completed bars before the signal bar."""
    a=series.shift().to_numpy(dtype=float)
    result=np.full(len(a),-1,dtype=np.int64)
    if len(a)<window:return result
    blocks=np.lib.stride_tricks.sliding_window_view(a,window)
    offset=(np.argmax if maximum else np.argmin)(blocks[:,::-1],axis=1)
    positions=np.arange(window-1,len(a))-1-offset
    positions[~np.isfinite(blocks).all(axis=1)]=-1
    result[window-1:]=positions
    return result

def _e01_signals(frame, parameters, spacing_state=None):
    f=_cq15_signals(frame,parameters,spacing_state=spacing_state)
    original_family=f.family.copy()
    if parameters.get('entry_priority_eligible'):
        # Native startup trimming happens after populate_entry_trend builds
        # the shared priority queue. Ineligible young symbols must not occupy
        # that queue and veto a mature symbol's confirm_trade_entry callback.
        f.loc[f.age.lt(1440)|f.age.isna(),'family']=0
    if parameters.get('entry_early_reclaim'):
        # A supplemental completed-1h reclaim can use the most recently
        # completed 4h trend context. It need not coincide with a 4h close.
        # Preserve every original impulse/continuation signal and its spacing.
        earlier=_cq15_signals(frame,dict(parameters,higher_bar_confirmation=False))
        high3=f.high.shift().rolling(3,min_periods=3).max()
        candidate=earlier.family.eq(2)&original_family.eq(0)&f.age.ge(1440)
        candidate &= f.close.gt(high3)&f.last30_return.gt(0)&f.close_position.ge(.65)&f.volume_ratio.ge(1.1)
        candidate &= (f.atr4/f.close).between(.003,.12)
        added=np.zeros(len(f),dtype=bool);last_long=-10**12;gap=int(parameters.get('signal_gap_hours',6))
        for i in np.flatnonzero(candidate.to_numpy()|original_family.gt(0).to_numpy()):
            if original_family.iat[i]>0:last_long=i
            elif i-last_long>=gap:added[i]=True;last_long=i
        f.loc[added,'family']=2
        f.loc[added,'entry_score']=earlier.loc[added,'entry_score']
        f.loc[added,'entry_stop_distance']=earlier.loc[added,'entry_stop_distance']
    # Apply after the original event spacing. Rejected impulses cannot be
    # relabelled as a continuation or manufacture a second cooldown event.
    path_min=float(parameters.get('entry_accept_path',.5))
    position_min=float(parameters.get('entry_accept_position',.65))
    bad_acceptance=f.path_efficiency.lt(path_min)&f.last15_close_position.lt(position_min)
    if parameters.get('entry_regime_acceptance'):
        f.loc[f.family.eq(2)&bad_acceptance,'family']=0
    if parameters.get('entry_regime_conditional'):
        weak=f.btc_trend.lt(0)&f.slow_breadth.lt(.5)
        decelerating=f.slope4.lt(f.slow_slope4)&f.slope4.le(f.slope4.shift(4))
        f.loc[f.family.eq(2)&weak&decelerating,'family']=0
    impulse=parameters.get('entry_impulse_admission')
    if impulse:
        mask=f.family.eq(1)
        if impulse!='all_acceptance':mask &= f.bo_score.lt(4)
        accepted=f.last30_return.gt(0)&f.last15_return.ge(0)&f.close_position.ge(.7)
        if impulse=='ordinary_geometry':accepted &= f.extension_long.le(2*float(parameters.get('impulse_stop_atr',.85)))
        f.loc[mask&~accepted,'family']=0
    structure=parameters.get('entry_regime_structure')
    if structure:
        mature=f.ema200.gt(f.ema480)&f.ema480.gt(f.ema480.shift(48))
        applicable=pd.Series(True,index=f.index)
        if structure=='weak_market':
            applicable=f.btc_trend.lt(0)&f.slow_breadth.lt(.5)
        f.loc[f.family.eq(2)&applicable&~mature,'family']=0
    ordered=parameters.get('entry_ordered_reclaim')
    if ordered:
        valid=pd.Series(True,index=f.index)
        if ordered in ('chronology','both'):
            peak=prior_extreme_position(f.high,48,True)
            trough=prior_extreme_position(f.low,12,False)
            valid &= (peak>=0)&(trough>peak)
        if ordered in ('higher_low','both'):
            previous_low=f.low.shift(13).rolling(36,min_periods=36).min()
            valid &= f.low12.gt(previous_low)
        f.loc[f.family.eq(2)&~valid,'family']=0
    macro_gate=parameters.get('entry_macro_admission')
    if macro_gate:
        ready=f.macro_ready.fillna(False).astype(bool)
        bear=f.macro_bear.fillna(False).astype(bool)
        independent=f.ema200.gt(f.ema480)&f.ema480.gt(f.ema480.shift(48))&f.roc168.gt(f.btc_roc168_context)
        if macro_gate in ('avoid_bear','all_long','quality_exception','score_exception','fast_recovery','weekly_recovery'):
            allowed=~bear
        else:allowed=~bear|independent
        mask=f.family.gt(0) if macro_gate in ('all_long','quality_exception','score_exception','fast_recovery','weekly_recovery') else f.family.eq(2)
        if macro_gate in ('quality_exception','fast_recovery','weekly_recovery'):
            allowed |= f.family.eq(1)&f.bo_score.ge(4)&f.slow_slope4.gt(0)
        if macro_gate=='score_exception':allowed |= f.family.eq(1)&f.bo_score.ge(4)
        # Slow averages must not veto a confirmed turn in the faster market
        # context. Test the two causal recovery definitions separately.
        if macro_gate=='fast_recovery':allowed |= f.btc_trend.gt(0)
        if macro_gate=='weekly_recovery':allowed |= f.btc_roc168_context.gt(0)
        f.loc[mask&(~ready|~allowed),'family']=0
    ranking=parameters.get('entry_regime_rank')
    if ranking:
        mask=f.family.eq(2)
        if ranking=='acceptance':
            penalty=bad_acceptance.astype(float)*.2
            f.loc[mask,'entry_score']-=penalty.loc[mask]
        elif ranking=='structure':
            structural=(f.close-f.low6)/f.atr4
            quality=.5*f.path_efficiency.clip(0,1)+.5*((2.5-structural)/2).clip(0,1)
            f.loc[mask,'entry_score']=.7*f.loc[mask,'entry_score']+.3*quality.loc[mask]
        elif ranking=='liquidity':
            typical=f.quote24.shift(24).rolling(168,min_periods=168).median()
            liquidity=(np.log10(typical/5_000_000)/2).clip(0,1).fillna(0)
            f.loc[mask,'entry_score']+=.2*liquidity.loc[mask]
        else:raise ValueError(ranking)
    short_model=parameters.get('entry_short_continuation')
    f['research_short_entry']=False
    if short_model:
        ready=f.q_ready&f.member&f.age.ge(1440)&f.quote24.ge(parameters.get('quote_min',5_000_000))
        trend=f.ema55.lt(f.ema200)&f.slope55.lt(-.2)&f.slope200.lt(0)
        trend &= f.ema4_20.lt(f.ema4_50)&f.slow_slope4.lt(0)
        acceptance=f.close.lt(f.open)&f.close_position.le(.35)&f.last30_return.lt(0)
        acceptance &= f.last15_close_position.le(.5)&f.volume_ratio.ge(1.1)&f.body_atr.between(.25,2.5)
        geometry=f.ema_distance.ge(-3.5)&((f.high6-f.close)/f.atr).between(.6,3.5)
        common=ready&trend&acceptance&geometry&f.btc_roc4.ge(-.02)&f.breadth_change4.le(.1)
        breakdown=f.close.lt(f.low12)&f.close.shift().ge(f.low12.shift())&f.compression.le(1.15)&f.eff24.le(-.15)
        low3=f.low.shift().rolling(3,min_periods=3).min()
        bounce=f.high6.ge(f.ema21)&f.high6.le(f.ema55+.5*f.atr)
        bounce &= f.close.lt(low3)&f.close.shift().ge(low3.shift())&f.last15_return.le(0)
        failed_rally=f.high.gt(f.high12)&f.close.lt(f.high12)&f.close.lt(f.ema55)&f.last15_return.le(0)
        failed_rally &= ((f.high-f.close)/f.atr).le(1.25)
        pattern=breakdown if short_model=='breakdown' else bounce if short_model=='failed_bounce' else failed_rally if short_model=='failed_rally' else (breakdown|bounce)
        admitted=common&pattern
        if short_model=='volatility_breakdown':
            # Keep the original long BTC +2% rule. This separate short
            # hypothesis tests only breaks excluded by the old -2% ceiling.
            # The permitted decline scales with PREVIOUS realized4h volatility.
            cap=(2*f.btc_roc4.shift().rolling(168,min_periods=168).std(ddof=0)).clip(.02,.04)
            crossed=f.close.shift().ge(f.lower_band)&f.close.lt(f.lower_band)
            admitted=ready&crossed&f.legacy_quality_short.ge(1.)&f.score_short.ge(.5)
            admitted &= f.extension_short.ge(.25)&f.range_atr.between(0,7.5)&f.breadth.le(.3)
            admitted &= f.btc_roc4.lt(-.02)&f.btc_roc4.ge(-cap)
            admitted &= f.qclose2.lt(f.lower_band)&f.last15_return.le(0)&f.last15_close_position.le(.5)&f.last30_return.lt(0)
            if parameters.get('entry_short_macro_bear'):admitted &= f.macro_bear.fillna(False).astype(bool)
        if parameters.get('entry_short_participation'):
            admitted &= f.volume_ratio.ge(2.)&f.qclose2.lt(f.open)&f.last15_return.le(0)
        admitted &= original_family.eq(0)
        added=np.zeros(len(f),dtype=bool);last_short=-10**12;gap=int(parameters.get('signal_gap_hours',6))
        for i in np.flatnonzero(admitted.to_numpy()|original_family.eq(-1).to_numpy()):
            if original_family.iat[i]==-1:
                last_short=i
            elif i-last_short>=gap:
                added[i]=True;last_short=i
        f.loc[added,'family']=-1
        f.loc[added,'research_short_entry']=True
        location=((3.5-(f.high6-f.close)/f.atr)/3).clip(0,1)
        quality=.25*((1.35-f.compression)/.6).clip(0,1)+.25*((1-f.path_efficiency)/2).clip(0,1)
        quality+=.25*((-f.slope55+.25)/1.25).clip(0,1)+.25*location
        # Original impulses have score>=2.5 and keep priority over this
        # supplemental branch; the supplement uses free capacity only.
        f.loc[added,'entry_score']=quality.loc[added]+(1. if parameters.get('preempt_continuation',False) else 0.)
        f.loc[added,'entry_stop_distance']=float(parameters.get('impulse_stop_atr',.85))*f.loc[added,'atr']
    return f



def management_columns(f):
    f['management_failed_long']=(f.close<f.ema21)&(f.close.shift()<f.ema21.shift())
    f['management_failed_short']=(f.close>f.ema21)&(f.close.shift()>f.ema21.shift())
    f['management_short_trend_broken']=(f.close>f.ema4_50)&(f.close.shift()>f.ema4_50.shift())
    f['short_turnup']=(f.close>f.ema21)&(f.close>f.close.shift())&(f.close.shift()>f.close.shift(2))
    return f

def signals(frame,parameters,spacing_state=None):
    f=management_columns(_e01_signals(frame,parameters,spacing_state=spacing_state))
    restore=parameters.get('revision_restore_long_impulse')
    if restore:
        # Restore eligible legacy impulses as an admission-only ablation.
        # Completed-hour original signals already contain the original gates.
        # This does not import old sizing or exits, or add future confirmation.
        eligible=f.legacy_long.fillna(False).astype(bool)&f.member&f.q_ready&f.age.ge(1440)
        eligible &= f.btc_roc4.le(.02)&f.eth_roc4.le(parameters.get('eth_cap',.015))
        if restore=='strong':eligible &= f.bo_score.ge(4)
        elif restore!='all':raise ValueError(restore)
        restored=eligible&f.family.ne(1)
        f.loc[restored,'family']=1
        f.loc[restored,'entry_score']=f.loc[restored,'score_long']+2.
        f.loc[restored,'entry_stop_distance']=float(parameters.get('impulse_stop_atr',.85))*f.loc[restored,'atr']
    repair=parameters.get('revision_long_repair')
    if repair:
        # Slow coin structure must actually turn upward, not merely be crossed
        # during a rebound. Recovery can occur from observed prices at any date.
        repaired=f.ema200.gt(f.ema480)&f.ema480.gt(f.ema480.shift(24))
        scope=f.family.eq(2) if repair=='continuation' else f.family.gt(0)
        if repair not in ('continuation','all'):raise ValueError(repair)
        f.loc[scope&~repaired.fillna(False),'family']=0
    if parameters.get('revision_short_countertrend'):
        # Thin breaks against a still rising 4h trend need completed intrahour
        # acceptance below both the breached band and local structural low.
        counter=f.ema4_20.gt(f.ema4_50)&f.slow_slope4.gt(0)&f.breadth_change4.ge(0)
        accepted=f.qclose2.lt(f.lower_band)&f.close.lt(f.low6)&f.last15_return.le(0)
        f.loc[f.family.eq(-1)&f.volume_ratio.lt(2.)&counter&~accepted,'family']=0
    short_path=parameters.get('revision_short_path')
    if short_path:
        # Inspect only quarters already completed inside the signal hour.
        if short_path in ('sustained','countertrend_sustained'):
            accepted=f.qclose3.lt(f.qclose2)&f.qclose2.lt(f.qclose1)
            if short_path=='countertrend_sustained':accepted |= f.slow_slope4.lt(0)
        elif short_path=='breadth':
            accepted=f.breadth_change4.le(0)&f.last30_return.lt(0)
        else:raise ValueError(short_path)
        f.loc[f.family.eq(-1)&f.volume_ratio.lt(2.)&~accepted,'family']=0
    long_path=parameters.get('revision_continuation_path')
    if long_path:
        prior_volume=f.volume.shift().rolling(6,min_periods=6).mean()
        if long_path=='renewed_volume':
            accepted=f.volume.ge(prior_volume)&prior_volume.le(f.volume.shift(7).rolling(24,min_periods=24).mean())
        elif long_path in ('weak_market_leader','unconfirmed_market_leader','macro_market_leader'):
            # In a market where fewer than half the constituents have a slow
            # uptrend, require a top-quintile relative leader. Broad uptrends
            # retain the original admission, including early trend recovery.
            broad=f.slow_breadth.ge(.5)
            if long_path=='unconfirmed_market_leader':broad &= f.btc_trend.gt(0)
            if long_path=='macro_market_leader':broad &= ~f.macro_bear.fillna(True).astype(bool)
            accepted=broad|f.strength_rank.ge(float(parameters.get('revision_leader_min',.8)))
        elif long_path=='fresh_retest':
            trough=prior_extreme_position(f.low,12,False)
            accepted=(np.arange(len(f))-trough).le(8) if isinstance(trough,pd.Series) else (np.arange(len(f))-trough)<=8
        else:raise ValueError(long_path)
        f.loc[f.family.eq(2)&~pd.Series(accepted,index=f.index).fillna(False),'family']=0
    if parameters.get('revision_continuation_rank')=='weak_strength':
        # Preserve every eligible signal. Under weak breadth only, relative
        # strength gets more weight when several continuation entries compete.
        mask=f.family.eq(2)&f.slow_breadth.lt(.5)
        f.loc[mask,'entry_score']+=float(parameters.get('revision_rank_weight',.2))*f.loc[mask,'strength_rank']
    model=parameters.get('management_short_entry')
    admitted=np.ones(len(f),dtype=bool)
    if model=='no_rebound':
        admitted=~(f.last15_return.gt(0)&f.last15_close_position.gt(.6))
    elif model=='acceptance':
        admitted=f.qclose2.lt(f.lower_band)
    elif model=='real_support':
        admitted=f.close.lt(f.low24)
    elif model=='exhaustion':
        admitted=~(f.volume_ratio.lt(2.)&f.ema_distance.lt(-3.5)&f.last15_return.ge(0))
    elif model=='down_structure':
        admitted=~(f.ema4_20.ge(f.ema4_50)&f.slow_slope4.ge(0)&f.btc_trend.ge(0))
    elif model=='thin_hold':
        admitted=f.volume_ratio.ge(2.)|f.qclose2.lt(f.lower_band)
    elif model=='thin_support':
        admitted=f.volume_ratio.ge(2.)|f.close.lt(f.low24)
    elif model=='thin_decisive':
        admitted=f.volume_ratio.ge(2.)|(f.last15_return.le(0)&f.last15_close_position.le(.5))
    elif model:raise ValueError(model)
    # Filtering occurs after original event spacing. A vetoed short cannot
    # become a long continuation or create another short in its cooldown.
    f.loc[f.family.eq(-1)&~admitted,'family']=0
    mode=parameters.get('management_short_rank');mask=f.family.eq(-1)
    if mode=='late_path':
        adjustment=-.2*(f.last15_return/(f.atr/f.close)).clip(0,1)
    elif mode=='support':
        adjustment=.2*((f.low24-f.close)/f.atr).clip(-1,1)
    elif mode=='relative':
        adjustment=.2*((f.btc_roc4-f.roc4)/(f.atr4/f.close)).clip(-1,1)
    elif mode:raise ValueError(mode)
    if mode:f.loc[mask,'entry_score']+=adjustment.loc[mask]
    f['short_structural_stop']=False
    stop_model=parameters.get('management_short_stop')
    if stop_model:
        assert stop_model in ('signal_high','thin_signal_high')
        mask=f.family.eq(-1)
        if stop_model=='thin_signal_high':mask &= f.volume_ratio.lt(2.)
        distance=np.maximum(.85*f.atr,f.high-f.close+.15*f.atr)
        f.loc[mask,'short_structural_stop']=True
        f.loc[mask,'entry_stop_distance']=distance.loc[mask]
        # Avoid buying a wider stop with more risk or entering an extreme
        # impulse whose actual invalidation is too distant to size reasonably.
        f.loc[mask&distance.gt(3*f.atr),'family']=0
    if parameters.get('revision_original_impulse_core'):
        # Original impulses are provided by the frozen native parent, retaining
        # their own sizing, protection and probe rules. This delegate supplies
        # only the supplemental C-S08 continuation family.
        suppressed=f.family.eq(1) if parameters['revision_original_impulse_core']=='long' else f.family.ne(2)
        f.loc[suppressed,'family']=0
    return f
