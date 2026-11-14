"""Causal market-data adapter and durable position state for quality rotation."""
from datetime import timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
from freqtrade.strategy import Trade, stoploss_from_absolute

from .QualityRotationPolicy import Parameters, policy, profit_floor


def build_rotation_book(frames, pairs, *, start=None, end=None):
    """Same trailing feature algebra as the frozen study, from supplied OHLCV.

    The caller supplies closed candles in LIVE. Backtests may supply all history;
    every output row is causal and callbacks explicitly select a closed row.
    """
    prepared = {}
    for pair in pairs:
        h = frames[pair].copy().sort_values('date').drop_duplicates('date')
        h['date'] = pd.to_datetime(h.date, utc=True)
        if end is not None:
            h = h.loc[h.date <= pd.Timestamp(end)]
        previous = h.close.shift(1)
        tr = pd.concat([h.high-h.low, (h.high-previous).abs(), (h.low-previous).abs()], axis=1).max(axis=1)
        h['atr'] = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
        for n in (21, 55):
            h[f'ema{n}'] = h.close.ewm(span=n, adjust=False, min_periods=n).mean()
        h['sigma48'] = h.close.pct_change(fill_method=None).rolling(48).std()
        h['eligible'] = ((h.close*h.volume).rolling(24).sum() >= 5e6) & (np.arange(len(h)) >= 720) & (h.atr/h.close).between(.001, .08)
        for n in (6, 24, 72, 168):
            h[f'roc{n}'] = h.close.pct_change(n, fill_method=None)
        prepared[pair] = h.set_index('date')
    first = pd.Timestamp(start) if start is not None else min(h.index.min() for h in prepared.values())
    last = pd.Timestamp(end) if end is not None else max(h.index.max() for h in prepared.values())
    index = pd.date_range(first, last, freq='h')
    keys = ['open', 'high', 'low', 'close', 'atr', 'ema21', 'ema55', 'sigma48', 'eligible', 'roc6', 'roc24', 'roc72', 'roc168']
    aligned={p:prepared[p].reindex(index) for p in pairs}
    book = {k: np.column_stack([aligned[p][k].fillna(False).astype(bool).to_numpy()
                               if k == 'eligible' else aligned[p][k].to_numpy()
                               for p in pairs]) for k in keys}
    book['times'] = index.as_unit('ns').astype('int64').to_numpy() // 10**9
    count = book['eligible'].sum(axis=1)
    book['breadth'] = np.where(count >= 10, ((book['close'] > book['ema21']) & book['eligible']).sum(axis=1)/np.maximum(count, 1), np.nan)
    return book


class QualityRotationRuntime:
    STATE_KEY = 'quality_rotation_state_v1'

    def __init__(self, owner):
        self.owner = owner
        parameters = json.loads(Path(__file__).with_name('quality_rotation_p2_extension25.json').read_text())
        self.p = Parameters(**parameters)
        self.pairs = sorted(owner.config['exchange']['pair_whitelist'])
        self.assets = {p: i for i, p in enumerate(self.pairs)}
        self.book = None
        self.signals = None
        self.candidates = {}
        self.plans = {}
        self.hour_plan = {}
        self.ready_at = None

    def refresh(self, frames, *, end=None, start=None):
        self.book = build_rotation_book(frames, self.pairs, start=start, end=end)
        self.signals = policy(self.book, self.p)
        self.candidates = {}
        self.ready_at = int(self.book['times'][-1]) + 3600

    def populate_entry_trend(self, dataframe, metadata):
        dataframe = dataframe.copy()
        dataframe['enter_long'] = 0
        dataframe['enter_short'] = 0
        dataframe['enter_tag'] = None
        if self.book is None:
            return dataframe
        stamps = pd.to_datetime(dataframe.date, utc=True).astype('int64').to_numpy()
        # Pandas may use microseconds; normalize explicitly.
        stamps = pd.DatetimeIndex(dataframe.date).as_unit('ns').asi8 // 10**9
        ix = np.searchsorted(self.book['times'], stamps)
        safe = np.minimum(ix, len(self.book['times'])-1)
        valid = (ix < len(self.book['times'])) & (self.book['times'][safe] == stamps)
        asset = self.assets[metadata['pair']]
        available = stamps + 3600
        for side, label in ((1, 'long'), (-1, 'short')):
            allowed = valid & self.signals[f'entry_{label}'][safe, asset] & ((available//3600) % self.p.rebalance_hours == 0)
            dataframe.loc[allowed, f'enter_{label}'] = 1
            for j in np.flatnonzero(allowed):
                score = float(self.signals[f'score_{label}'][safe[j], asset])
                self.candidates.setdefault(int(available[j]), {})[metadata['pair']] = (score, side)
                dataframe.loc[dataframe.index[j], 'enter_tag'] = f'quality_rotation_q{score:.8f}'
        return dataframe

    def _closed_index(self, current_time):
        if self.book is None:
            return None
        hour = int(current_time.timestamp())//3600*3600
        i = int(np.searchsorted(self.book['times'], hour))-1
        return i if i >= 0 and self.book['times'][i] == hour-3600 else None

    def _ready(self, pair, current_time):
        return all(t.close_date_utc is None or t.close_date_utc.timestamp()+self.p.cooldown_hours*3600 <= current_time.timestamp()
                   for t in Trade.get_trades_proxy(pair=pair, is_open=False))

    def _plan(self, pair, current_time, rate, side):
        i = self._closed_index(current_time)
        if i is None or not np.isfinite(rate) or rate <= 0:
            return None
        asset = self.assets[pair]
        atr, previous = float(self.book['atr'][i, asset]), float(self.book['close'][i, asset])
        stop = previous-side*self.p.stop_atr*atr
        distance = side*(rate-stop)/rate
        if not .004 <= distance <= .08 or abs(rate-previous) > .5*atr:
            return None
        return stop, atr, distance

    def _state(self, trade):
        return trade.get_custom_data(self.STATE_KEY, None)

    def order_filled(self, pair, trade, order, current_time, **kwargs):
        if order.ft_order_side != trade.entry_side or self._state(trade) is not None:
            return
        selected = self.plans.get(pair)
        if selected is None:
            # Recover an exchange fill acknowledged after a process restart.
            selected = self._plan(pair, trade.open_date_utc, trade.open_rate, -1 if trade.is_short else 1)
        if selected is None:
            return  # custom_exit fails closed for a position without its plan.
        stop, atr, _ = selected
        side = -1 if trade.is_short else 1
        i = self._closed_index(trade.open_date_utc)
        if i is None:
            return
        label = 'short' if trade.is_short else 'long'
        factor = float(self.signals[f'target_atr_{label}'][i, self.assets[pair]])
        state = {'stop': stop, 'atr': atr, 'peak': side*trade.open_rate, 'block': None,
                 'target': trade.open_rate+side*factor*atr if factor > 0 else None}
        trade.set_custom_data(self.STATE_KEY, state)
        trade.set_custom_data('rotation_initial_stop', stop)
        trade.set_custom_data('rotation_entry_score', float(self.signals[f'score_{label}'][i, self.assets[pair]]))
        plan = self.hour_plan.get(pair)
        if plan:
            trade.set_custom_data('rotation_risk_multiplier', plan['risk_multiplier'])
        self.owner._arm_absolute_stop_on_filled_trade(trade, stop)

    def _stop(self, trade, current_time):
        state = self._state(trade)
        if state is None:
            return None
        i = self._closed_index(current_time)
        if i is None:
            return state['stop']
        stamp = int(self.book['times'][i])
        if state['block'] == stamp:
            return state['stop']
        side = -1 if trade.is_short else 1
        if stamp >= trade.open_date_utc.timestamp():
            asset = self.assets[trade.pair]
            close = float(self.book['close'][i, asset])
            if not np.isfinite(close):
                return state['stop']
            state['peak'] = max(state['peak'], side*close)
            funding = float(trade.funding_fees or 0.)/trade.amount if trade.amount > 0 else 0.
            proposal = profit_floor(trade.open_rate, side, state['atr'], state['peak'], close,
                                    funding, trade.fee_close, self.p)
            if proposal is not None:
                state['stop'] = side*max(side*state['stop'], side*proposal)
        state['block'] = stamp
        trade.set_custom_data(self.STATE_KEY, state)
        return state['stop']

    def custom_stoploss(self, pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs):
        stop = self._stop(trade, current_time)
        return None if stop is None else stoploss_from_absolute(stop, current_rate=current_rate,
                                                               is_short=trade.is_short, leverage=trade.leverage)

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        state = self._state(trade)
        if state is None:
            return 'rotation_missing_entry_state'
        stop = self._stop(trade, current_time)
        side = -1 if trade.is_short else 1
        if stop is not None and side*(current_rate-stop) <= 0:
            return 'rotation_gap_stop'
        target = state.get('target')
        if target is not None and side*(current_rate-target) >= 0:
            return 'target_open'
        age = (current_time-trade.open_date_utc).total_seconds()/3600
        i = self._closed_index(current_time)
        label = 'short' if trade.is_short else 'long'
        if i is not None and self.signals[f'regime_exit_{label}'][i, self.assets[pair]]:
            return 'rotation_regime_exit'
        if age >= self.p.max_hours:
            return 'rotation_time'
        if i is not None and age >= self.p.min_hold_hours and (int(current_time.timestamp())//3600) % self.p.rebalance_hours == 0 and self.signals[f'rank_exit_{label}'][i, self.assets[pair]]:
            return 'rotation_rank_exit'
        return None
