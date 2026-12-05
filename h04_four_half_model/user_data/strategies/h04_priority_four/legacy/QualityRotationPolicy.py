"""Frozen quality-rotation mathematical policy, promoted 2026-10-18.

Pure trailing indicators; no research datasets or network access.
"""
from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd



def stem(pair):
    return pair.replace('/', '_').replace(':', '_')


def epoch_seconds(dates):
    return dates.dt.as_unit('ns').astype('int64').to_numpy()//1_000_000_000


@dataclass(frozen=True)
class Parameters:
    family: str = 'trend_rotation'
    lookback: int = 72
    slots: int = 2
    breadth: float = .6
    residual_z: float = 1.5
    rebalance_hours: int = 6
    rank_buffer: int = 6
    min_hold_hours: int = 6
    max_hours: int = 168
    stop_atr: float = 3.
    trail_atr: float = 4.
    activation_atr: float = 2.
    extension_limit: float = 5.
    risk_fraction: float = .005
    gross_cap: float = 2.
    governor: str = 'off'
    cooldown_hours: int = 6
    exit_ema: int = 55
    fast_confirm: bool = False
    funding_threshold: float = .001
    efficiency_min: float = 0.
    persistence_min: float = 0.
    trend_span: int = 55
    entry_mode: str = 'leader'
    exit_mode: str = 'rank'
    score_mode: str = 'sharpe'
    atr_ceiling: float = .08
    regime_source: str = 'market'
    regime_efficiency: float = .15
    regime_breadth: float = .65
    profit_atr: float = 0.
    signal_profile: str = 'dip'
    rsi_threshold: float = 20.
    deviation_atr: float = .5
    confirm_recovery: bool = False
    runner_efficiency: float = 0.
    runner_profit_atr: float = 6.
    floor_activation_atr: float = 0.
    floor_buffer_atr: float = .1
    strong_entries_only: bool = False
    rank_after_filters: bool = False
    entry_rank_limit: int = 0
    floor_keep_fraction: float = 0.
    floor_retention_atr: float = 0.
    floor_regime: str = 'fixed'
    floor_efficiency_hours: int = 72
    floor_efficiency_threshold: float = .2
    opportunity_window: int = 12
    reclaim_depth_atr: float = .5
    range_efficiency_max: float = .2
    compression_width_atr: float = 4.
    entry_guard: str = 'none'
    guard_threshold: float = 0.
    sizing_mode: str = 'fixed'
    sizing_window_days: int = 90
    sizing_prior_trades: int = 6
    sizing_edge_gain: float = 2.
    brake_drawdown: float = 0.
    long_guard_hours: float = 0.
    short_guard_hours: float = 0.
    adverse_funding_cap: float = 0.
    long_floor_activation_atr: float = 0.
    short_floor_activation_atr: float = 0.
    long_floor_keep_fraction: float = -1.
    short_floor_keep_fraction: float = -1.
    short_tilt_weight: float = 1.5

    def to_dict(self):
        return asdict(self)

    @property
    def name(self):
        digest = hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:10]
        return f'{self.family}_{digest}'


def policy(book, p):
    """Every row describes a just-CLOSED hour; callers execute at row time+1h."""
    if p.family in ('local_reclaim','range_reject','compression_break'):
        return opportunity_policy(book,p)
    if p.family == 'stable_recovery':
        return recovery_policy(book, p)
    close, atr = book['close'], book['atr']
    eligible = book['eligible'].astype(bool)
    momentum = book[f'roc{p.lookback}'] if p.family!='funding_reversal' else book['roc24']
    volatility = book['sigma48']*np.sqrt(p.lookback)
    strength = momentum/np.maximum(volatility, 1e-8)
    trend_long = (book['ema21'] > book['ema55']) & (close > book['ema55']) & (momentum>0)
    trend_short = (book['ema21'] < book['ema55']) & (close < book['ema55']) & (momentum<0)
    breadth = book['breadth'][:,None]
    exit_average = book['ema55'] if p.exit_ema==55 else pd.DataFrame(close).ewm(span=p.exit_ema,adjust=False,min_periods=p.exit_ema).mean().to_numpy()
    result = {}
    if p.family=='regime_rotation':
        f=pd.DataFrame(close)
        if p.regime_source=='market':
            median_return=f.pct_change(fill_method=None).where(eligible).median(axis=1).fillna(0.)
            log_price=np.log1p(median_return).cumsum().to_frame()
        elif p.regime_source=='asset':
            log_price=np.log(f)
        else:
            raise ValueError(p.regime_source)
        signed_efficiency=log_price.diff(72)/log_price.diff().abs().rolling(72,min_periods=72).sum().clip(lower=1e-10)
        regime_strength=signed_efficiency.to_numpy()
        smooth_breadth=pd.Series(book['breadth']).rolling(24,min_periods=24).mean().to_numpy()[:,None]
    if p.family=='quality_rotation':
        frame=pd.DataFrame(close)
        trend_average=frame.ewm(span=p.trend_span,adjust=False,min_periods=p.trend_span).mean().to_numpy()
        path=frame.diff().abs().rolling(p.lookback,min_periods=p.lookback).sum().to_numpy()
        displacement=(frame-frame.shift(p.lookback)).to_numpy()
        efficiency=np.abs(displacement)/np.maximum(path,1e-8)
        # All three features are trailing, including the currently completed hour.
        above=frame>pd.DataFrame(trend_average)
        persistence=above.astype(float).rolling(24,min_periods=24).mean().to_numpy()
        smooth_breadth=pd.Series(book['breadth']).rolling(24,min_periods=24).mean().to_numpy()[:,None]
        slow_momentum=book['roc168']
        if p.score_mode=='blend':
            strength=(book['roc24']/np.sqrt(24)+book['roc72']/np.sqrt(72)+slow_momentum/np.sqrt(168))/np.maximum(book['sigma48']*3,1e-8)
        elif p.score_mode=='efficient':
            strength=strength*np.sqrt(np.maximum(efficiency,0))
        elif p.score_mode!='sharpe':
            raise ValueError(p.score_mode)
    for side, label in ((1,'long'),(-1,'short')):
        if p.family == 'quality_rotation':
            trend=(side*(close-trend_average)>0) & (side*momentum>0) & (side*slow_momentum>0)
            valid=eligible & trend & (atr/close<=p.atr_ceiling)
            score=np.where(valid,side*strength,-np.inf)
            order=np.argsort(-score,axis=1,kind='stable')
            rank=np.empty_like(order)
            rank[np.arange(len(rank))[:,None],order]=np.arange(rank.shape[1])
            directional_breadth=smooth_breadth if side==1 else 1-smooth_breadth
            directional_persistence=persistence if side==1 else 1-persistence
            rank_allowed=np.ones_like(valid) if p.rank_after_filters else rank<(p.entry_rank_limit or p.slots)
            entry=(valid & rank_allowed & (directional_breadth>=p.breadth)
                   & (efficiency>=p.efficiency_min) & (directional_persistence>=p.persistence_min)
                   & (side*(close-book['ema21'])/atr<=p.extension_limit))
            if p.fast_confirm:
                entry &= side*book['roc24']>0
            if p.entry_mode=='reclaim':
                previous=(frame-pd.DataFrame(book['ema21'])).shift(1).to_numpy()
                entry &= (side*(close-book['ema21'])>0) & (side*previous<=0)
            elif p.entry_mode=='pullback':
                entry &= side*(close-book['ema21'])/atr<=1.
            elif p.entry_mode!='leader':
                raise ValueError(p.entry_mode)
            regime_exit=~eligible | (side*(close-exit_average)<0)
            rank_exit=(rank>=p.rank_buffer) | (side*momentum<=0)
            if p.exit_mode=='weak_rank':
                rank_exit &= side*book['roc24']<=0
            elif p.exit_mode=='structural':
                rank_exit=np.zeros_like(valid)
            elif p.exit_mode!='rank':
                raise ValueError(p.exit_mode)
        elif p.family in ('trend_rotation','regime_rotation'):
            trend = trend_long if side==1 else trend_short
            valid = eligible & trend
            score = np.where(valid, side*strength, -np.inf)
            order = np.argsort(-score, axis=1, kind='stable')
            rank = np.empty_like(order)
            rank[np.arange(len(rank))[:,None],order] = np.arange(rank.shape[1])
            directional_breadth = breadth if side==1 else 1-breadth
            entry = (valid & (rank<p.slots) & (directional_breadth>=p.breadth)
                     & (side*(close-book['ema21'])/atr <= p.extension_limit))
            if p.fast_confirm:
                entry &= side*book['roc24']>0
            regime_exit = ~eligible | (side*(close-exit_average)<0)
            rank_exit = (rank>=p.rank_buffer) | (side*momentum<=0)
            if p.family=='regime_rotation':
                directional_breadth=smooth_breadth if side==1 else 1-smooth_breadth
                strong=(side*regime_strength>=p.regime_efficiency) & (directional_breadth>=p.regime_breadth)
                rank_exit &= ~strong
                result[f'strong_regime_{label}']=np.broadcast_to(strong,close.shape)
        elif p.family == 'residual_reversion':
            centered = momentum-book[f'median{p.lookback}'][:,None]
            residual = centered/np.maximum(book[f'dispersion{p.lookback}'][:,None],1e-8)
            score = np.where(eligible, -side*residual, -np.inf)
            order = np.argsort(-score,axis=1,kind='stable')
            rank = np.empty_like(order)
            rank[np.arange(len(rank))[:,None],order] = np.arange(rank.shape[1])
            entry = (eligible & (rank==0) & (score>=p.residual_z) & (breadth>=.2) & (breadth<=.8))
            regime_exit = ~eligible
            rank_exit = side*residual>=-.1
        elif p.family == 'funding_reversal':
            published = book[f'funding_sum{p.lookback}']
            score = np.where(eligible,-side*published,-np.inf)
            order = np.argsort(-score,axis=1,kind='stable')
            rank = np.empty_like(order)
            rank[np.arange(len(rank))[:,None],order] = np.arange(rank.shape[1])
            entry = eligible & (rank==0) & (score>=p.funding_threshold)
            if p.fast_confirm:
                entry &= side*book['roc24']>0
            regime_exit = ~eligible
            rank_exit = side*published>=0
        else:
            raise ValueError(p.family)
        result[f'entry_{label}'] = entry
        result[f'regime_exit_{label}'] = regime_exit
        result[f'rank_exit_{label}'] = rank_exit
        result[f'rank_{label}'] = rank
        result[f'score_{label}'] = score
    result.update(entry_targets(book,p))
    if p.floor_regime!='fixed':
        log_price=np.log(pd.DataFrame(close))
        displacement=log_price.diff(p.floor_efficiency_hours)
        path=log_price.diff().abs().rolling(p.floor_efficiency_hours,min_periods=p.floor_efficiency_hours).sum()
        result['floor_efficiency']=(displacement/path.clip(lower=1e-10)).to_numpy()
    if p.strong_entries_only:
        for label in ('long','short'):
            result[f'entry_{label}'] &= result[f'target_atr_{label}'] > p.profit_atr
    if p.family=='quality_rotation' and p.rank_after_filters:
        # Rank only candidates that passed ALL entry conditions. The exit rank
        # remains the unfiltered market rank; eligibility never uses future bars.
        for label in ('long','short'):
            entry=result[f'entry_{label}']
            scores=np.where(entry,result[f'score_{label}'],-np.inf)
            order=np.argsort(-scores,axis=1,kind='stable')
            filtered_rank=np.empty_like(order)
            filtered_rank[np.arange(len(order))[:,None],order]=np.arange(order.shape[1])
            result[f'entry_{label}'] &= filtered_rank<(p.entry_rank_limit or p.slots)
    if p.entry_guard!='none':
        guards=entry_guard_features(book,p)
        for side,label in ((1,'long'),(-1,'short')):
            if p.entry_guard=='acceleration':
                permitted=side*guards['acceleration']>=p.guard_threshold
            elif p.entry_guard=='fresh_trend':
                limit=(p.long_guard_hours if side==1 else p.short_guard_hours) or p.guard_threshold
                permitted=guards[f'trend_age_{label}']<=limit
            elif p.entry_guard=='shock':
                permitted=guards['shock']<=p.guard_threshold
            else:
                raise ValueError(p.entry_guard)
            result[f'entry_{label}'] &= permitted
    if p.adverse_funding_cap>0:
        # Sum of funding rates already published in the last eight hours.
        # Positive rates cost longs; negative rates cost shorts. No future rate.
        published=book['funding_sum8']
        for side,label in ((1,'long'),(-1,'short')):
            result[f'entry_{label}'] &= np.isfinite(published) & (side*published<=p.adverse_funding_cap)
    return result


def entry_guard_features(book,p):
    """Trailing entry context. Trend age resets when the directional condition fails."""
    f=pd.DataFrame(book['close'])
    log_price=np.log(f)
    day=log_price.diff(24)
    acceleration=((day-log_price.diff(72)/3)/pd.DataFrame(book['sigma48']).mul(np.sqrt(24)).clip(lower=1e-10)).to_numpy()
    slow=f.ewm(span=p.trend_span,adjust=False,min_periods=p.trend_span).mean().to_numpy()
    index=np.arange(len(f))[:,None]
    out={'acceleration':acceleration,
         'shock':((pd.DataFrame(book['high']-book['low'])/pd.DataFrame(book['atr'])).rolling(6,min_periods=6).max()).to_numpy()}
    for side,label in ((1,'long'),(-1,'short')):
        active=(side*(book['close']-slow)>0) & (side*book['roc168']>0)
        reset=np.maximum.accumulate(np.where(active,-1,index),axis=0)
        out[f'trend_age_{label}']=np.where(active,index-reset,0)
    return out


def entry_targets(book,p):
    """Freeze a larger target only when the already observed entry trend persists."""
    shape=book['close'].shape
    result={f'target_atr_{label}':np.full(shape,p.profit_atr) for label in ('long','short')}
    if p.runner_efficiency<=0:
        return result
    f=np.log(pd.DataFrame(book['close']))
    efficiency=(f.diff(72)/f.diff().abs().rolling(72,min_periods=72).sum().clip(lower=1e-10)).to_numpy()
    breadth=pd.Series(book['breadth']).rolling(24,min_periods=24).mean().to_numpy()[:,None]
    for side,label in ((1,'long'),(-1,'short')):
        directional_breadth=breadth if side==1 else 1-breadth
        strong=(side*efficiency>=p.runner_efficiency) & (directional_breadth>=.65)
        result[f'target_atr_{label}']=np.where(strong,p.runner_profit_atr,p.profit_atr)
    return result


def opportunity_policy(book,p):
    """Asset-local opportunities, without a global breadth or weekly top-rank gate.

    Channel boundaries exclude the signal candle. Reclaim history excludes the
    signal candle too; all tests are evaluated at a completed hourly close.
    """
    f=pd.DataFrame(book['close']);close=f.to_numpy();atr=book['atr']
    slow=f.ewm(span=p.trend_span,adjust=False,min_periods=p.trend_span).mean()
    slow_slope=slow.diff(24).to_numpy()
    fast=f.ewm(span=8,adjust=False,min_periods=8).mean()
    previous_fast_distance=(f-fast).shift(1).to_numpy()
    efficiency=(f.diff(72).abs()/f.diff().abs().rolling(72,min_periods=72).sum().clip(lower=1e-10)).to_numpy()
    upper=pd.DataFrame(book['high']).rolling(p.opportunity_window,min_periods=p.opportunity_window).max().shift(1).to_numpy()
    lower=pd.DataFrame(book['low']).rolling(p.opportunity_window,min_periods=p.opportunity_window).min().shift(1).to_numpy()
    candle_width=np.maximum(book['high']-book['low'],1e-10)
    location=(close-book['low'])/candle_width
    liquid=book['eligible'].astype(bool) & (atr/close<=p.atr_ceiling) & (p.profit_atr*atr/close>=.006)
    output={}
    for side,label in ((1,'long'),(-1,'short')):
        trend=(side*(close-slow.to_numpy())>0) & (side*slow_slope>0) & (side*book['roc168']>0)
        directed_location=location if side==1 else 1-location
        if p.family=='local_reclaim':
            distance=side*(f-pd.DataFrame(book['ema21']))/pd.DataFrame(atr)
            old_dip=distance.rolling(p.opportunity_window,min_periods=p.opportunity_window).min().shift(1).to_numpy()
            trigger=(side*(close-fast.to_numpy())>0) & (side*previous_fast_distance<=0)
            entry=liquid & trend & trigger & (old_dip<=-p.reclaim_depth_atr) & (side*(close-book['ema21'])/atr<=1.5)
            raw_score=side*book['roc168']/np.maximum(book['sigma48']*np.sqrt(168),1e-10)+np.minimum(-old_dip,3.)
            structural=side*(close-slow.to_numpy())<0
        elif p.family=='range_reject':
            boundary=lower if side==1 else upper
            wick=book['low'] if side==1 else book['high']
            trigger=(side*(wick-boundary)<0) & (side*(close-boundary)>0) & (directed_location>=.65)
            quiet=(efficiency<=p.range_efficiency_max) & (np.abs(close-slow.to_numpy())/atr<=4.)
            entry=liquid & quiet & trigger
            raw_score=-side*(wick-boundary)/atr+directed_location
            structural=side*(close-slow.to_numpy())/atr < -6.
        else:
            boundary=upper if side==1 else lower
            previous_atr=pd.DataFrame(atr).shift(1).to_numpy()
            narrow=(upper-lower)/previous_atr<=p.compression_width_atr
            trigger=(side*(close-boundary)>0) & (directed_location>=.65)
            entry=liquid & trend & narrow & trigger & (side*(close-book['ema21'])/atr<=3.)
            raw_score=side*(close-boundary)/atr+side*book['roc168']/np.maximum(book['sigma48']*np.sqrt(168),1e-10)
            structural=side*(close-slow.to_numpy())<0
        score=np.where(entry & np.isfinite(raw_score),raw_score,-np.inf)
        entry &= np.isfinite(score)
        order=np.argsort(-score,axis=1,kind='stable');rank=np.empty_like(order)
        rank[np.arange(len(rank))[:,None],order]=np.arange(rank.shape[1])
        output.update({f'entry_{label}':entry,f'score_{label}':score,f'rank_{label}':rank,
                       f'regime_exit_{label}':~book['eligible'].astype(bool)|structural,
                       f'rank_exit_{label}':np.zeros_like(entry),f'target_atr_{label}':np.full(close.shape,p.profit_atr)})
    return output


def recovery_policy(book, p):
    """Hourly dip/range recovery. All trend and RSI inputs are trailing."""
    close, atr = book['close'], book['atr']
    f = pd.DataFrame(close)
    delta = f.diff()
    up = delta.clip(lower=0).ewm(alpha=1/3, adjust=False, min_periods=3).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1/3, adjust=False, min_periods=3).mean()
    rsi = (100 * up / (up + down).replace(0, np.nan)).to_numpy()
    slow = f.ewm(span=144, adjust=False, min_periods=144).mean()
    slope = slow.diff(24).to_numpy()
    efficiency = (f.diff(72).abs() / delta.abs().rolling(72).sum().clip(lower=1e-10)).to_numpy()
    liquid = book['eligible'].astype(bool) & (atr/close <= p.atr_ceiling)
    # Small targets must clear the round-trip cost allowance by a useful margin.
    liquid &= p.profit_atr * atr/close >= .004
    breadth = pd.Series(book['breadth']).rolling(6, min_periods=6).mean().to_numpy()[:, None]
    result = {}
    for side, label in ((1, 'long'), (-1, 'short')):
        directional_rsi = rsi if side == 1 else 100-rsi
        directional_breadth = breadth if side == 1 else 1-breadth
        deviation = side*(close-book['ema21'])/atr
        if p.signal_profile == 'dip':
            regime = (side*(close-slow.to_numpy())>0) & (side*slope>0) & (side*book['roc168']>0)
            regime &= directional_breadth >= p.breadth
            exit_regime = side*(close-slow.to_numpy()) < 0
        elif p.signal_profile == 'range':
            regime = (efficiency <= .2) & (np.abs(close-slow.to_numpy())/atr <= 3.)
            regime &= (breadth >= .25) & (breadth <= .75)
            exit_regime = side*(close-slow.to_numpy())/atr < -4.
        else:
            raise ValueError(p.signal_profile)
        entry = liquid & regime & (directional_rsi <= p.rsi_threshold) & (deviation <= -p.deviation_atr)
        if p.confirm_recovery:
            # Prior oversold reading followed by an observed recovery candle.
            old = pd.DataFrame((directional_rsi <= p.rsi_threshold) & (deviation <= -p.deviation_atr)).shift(1, fill_value=False).to_numpy()
            entry = liquid & regime & old & (side*(close-book['open'])>0)
        score = np.where(entry, (100-directional_rsi)/100 + np.maximum(-deviation,0)/5, -np.inf)
        order = np.argsort(-score, axis=1, kind='stable')
        rank = np.empty_like(order)
        rank[np.arange(len(rank))[:,None],order] = np.arange(rank.shape[1])
        result.update({f'entry_{label}':entry, f'score_{label}':score, f'rank_{label}':rank,
                       f'regime_exit_{label}':~book['eligible'].astype(bool) | exit_regime,
                       f'rank_exit_{label}':np.zeros_like(entry)})
    result.update(entry_targets(book,p))
    return result


def risk_multiplier(drawdown, governor):
    if governor == 'off':
        return 1.
    if governor == 'soft':
        return .25 if drawdown >= .10 else (.5 if drawdown >= .06 else 1.)
    raise ValueError(governor)


def profit_floor(entry, side, atr_entry, peak_close, current_close, funding_per_unit, fee, p, directional_efficiency=None):
    """Propose a net-profit stop using only a completed hour and already-paid funding.

    Quantity cancels. Exact entry/exit fee algebra supports both directions.
    Stops cannot be placed beyond the observed current close. Future funding,
    gaps and precision can still change the finally realized net profit.
    """
    activation=(p.long_floor_activation_atr if side==1 else p.short_floor_activation_atr) or p.floor_activation_atr
    if activation<=0 or peak_close < side*entry+activation*atr_entry:
        return None
    excursion=peak_close-side*entry
    keep=p.floor_keep_fraction
    directional_keep=p.long_floor_keep_fraction if side==1 else p.short_floor_keep_fraction
    if directional_keep>=0:
        keep=directional_keep
    if excursion<p.floor_retention_atr*atr_entry:
        keep=0.
    if p.floor_regime!='fixed':
        if directional_efficiency is None:
            raise ValueError('Adaptive floor requires a completed-hour directional efficiency')
        strong=np.isfinite(directional_efficiency) and directional_efficiency>=p.floor_efficiency_threshold
        if p.floor_regime=='weak':
            keep=keep if np.isfinite(directional_efficiency) and not strong else 0.
        elif p.floor_regime=='strong':
            keep=keep if strong else 0.
        else:
            raise ValueError(p.floor_regime)
    target_net=max(p.floor_buffer_atr*atr_entry,keep*excursion)
    proposal=((side+fee)*entry+target_net-funding_per_unit)/(side-fee)
    return float(proposal) if side*(current_close-proposal)>0 else None
