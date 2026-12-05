"""Three shared slots: frozen Breakout, deep_hour50 Grid, quality rotation.

No research-only strategy is unlocked or imported. LIVE indicators are built
from the same synchronized closed-candle batch as the primary strategies.
"""
import logging
import math

import numpy as np
import pandas as pd
from freqtrade.strategy import Trade

from .BreakoutV17GridV16Score3LongOverextensionProfitFloorLiveFreqtrade import (
    BreakoutV17GridV16Score3LongOverextensionProfitFloorLiveFreqtrade as Frozen,
)
from .GridThreeLayerProtection import GridThreeLayerProtectionMixin
from .QualityRotationRuntime import QualityRotationRuntime

logger = logging.getLogger(__name__)


class BreakoutGridRotationLiveFreqtrade(GridThreeLayerProtectionMixin, Frozen):
    MAX_OPEN_TRADES = 3
    startup_candle_count = Frozen.startup_candle_count
    STRATEGY_VERSION = 'breakout_grid_deep_hour50_rotation_p2_extension25_live_20261018'
    PROFILE = {'breakout_scale': 1., 'grid_scale': 1., 'rotation_scale': 1.,
               'margin_caps': {'breakout': 1., 'grid': 1., 'rotation': 1/3},
               'total_margin_cap': .99, 'gross_cap': 1000000.}

    def __init__(self, config):
        super().__init__(config)
        mode = str(getattr(config.get('runmode'), 'value', config.get('runmode', '')))
        if mode in {'live', 'dry_run'}:
            self.startup_candle_count = 1440

    @staticmethod
    def _component(tag):
        return 'rotation' if str(tag or '').startswith('quality_rotation') else Frozen._component(tag)

    def bot_start(self, **kwargs):
        super().bot_start(**kwargs)
        if int(self.config.get('max_open_trades', 3)) not in {3,4}:
            raise ValueError('Three-strategy release requires max_open_trades=3')
        self.profile = self.PROFILE
        self.rotation = QualityRotationRuntime(self)
        self._rotation_frames = {}
        self._rotation_choices = {}
        self._entry_leverages = {}

    def informative_pairs(self):
        pairs = list(super().informative_pairs())
        if self._live_context_mode():
            pairs.extend((t.pair, '1m') for t in Trade.get_trades_proxy(is_open=True)
                         if self._component(t.enter_tag) in {'grid', 'rotation'})
        return list(dict.fromkeys(pairs))

    def _capture_live_snapshot(self, dataframe, metadata):
        super()._capture_live_snapshot(dataframe, metadata)
        if self._live_context_mode() and not dataframe.empty:
            self._rotation_frames[metadata['pair']] = dataframe[['date', 'open', 'high', 'low', 'close', 'volume']].copy()

    def _prepare_live_context(self):
        target = super()._prepare_live_context()
        if target is None:
            return None
        expected = int(target.timestamp())+3600
        if self.rotation.ready_at != expected:
            frames = self._rotation_frames
            if any(p not in frames or frames[p].empty or pd.Timestamp(frames[p].date.iloc[-1]) != target
                   for p in self.rotation.pairs):
                return None
            self.rotation.refresh(frames, end=target)
            self._rotation_choices = {}
        return target

    def _ensure_rotation_history(self):
        if self._live_context_mode() or self.rotation.book is not None:
            return
        # Rotation needs its own 720h listing-age warm-up. Load raw historical
        # OHLCV without shifting the primary strategies' 600h backtest start.
        from freqtrade.data.history import load_pair_history
        from freqtrade.enums import CandleType
        from pathlib import Path
        frames = {p: load_pair_history(pair=p, timeframe='1h', datadir=Path(self.config['datadir']),
                  data_format=self.config.get('dataformat_ohlcv', 'feather'), candle_type=CandleType.FUTURES)
                  for p in self.rotation.pairs}
        # Fixed historical index used by the selected study. It affects only
        # warm-up, never permits a callback to read an unfinished candle.
        start = self.config.get('rotation_history_start')
        self.rotation.refresh(frames, start=start)

    def populate_entry_trend(self, dataframe, metadata):
        frame = super().populate_entry_trend(dataframe, metadata)
        self._ensure_rotation_history()
        third = self.rotation.populate_entry_trend(dataframe[['date']].copy(), metadata)
        primary = (frame.enter_long.fillna(0) > 0) | (frame.enter_short.fillna(0) > 0)
        for side in ('long', 'short'):
            allowed = (~primary) & third[f'enter_{side}'].eq(1)
            frame.loc[allowed, f'enter_{side}'] = 1
            frame.loc[allowed, 'enter_tag'] = third.loc[allowed, 'enter_tag']
        for stamp in frame.loc[primary, 'date']:
            self.rotation.candidates.get(int(stamp.timestamp())+3600, {}).pop(metadata['pair'], None)
        return frame

    @staticmethod
    def _remaining_profit(trade, mark):
        accrued = consumed = 0.
        for order in trade.orders:
            if order.ft_is_open or not order.filled:
                continue
            accrued += float(order.funding_fee or 0.)
            if order.ft_order_side == trade.exit_side:
                consumed = accrued
        funding = float(trade.funding_fees or 0.)-consumed
        side = -1 if trade.is_short else 1
        return side*trade.amount*(mark-trade.open_rate)-trade.amount*(trade.open_rate*trade.fee_open+mark*trade.fee_close)+funding

    def _account(self, current_time, pair=None, rate=None):
        opened = Trade.get_trades_proxy(is_open=True)
        self.wallets.update()
        cash = float(self.wallets.get_total('USDT'))
        equity = cash
        mode = getattr(self.dp, 'runmode', None)
        real_live = str(getattr(mode, 'value', mode)) == 'live'
        margins = {'breakout': 0., 'grid': 0., 'rotation': 0., 'recovery': 0.}
        gross = 0.
        for t in opened:
            if t.pair == pair and rate is not None:
                mark = rate
            else:
                candle = self._latest_completed_precision_candle(t.pair, current_time)
                if candle is None:
                    return 0., 0., margins, 0.
                mark = float(candle['close'])
            if real_live:
                # Binance/CCXT total is marginBalance: it already includes
                # unrealized PnL and settled entry fees/funding. Only reserve
                # the future exit fee; adding campaign PnL would count twice.
                equity -= t.amount*mark*t.fee_close
            else:
                equity += self._remaining_profit(t, mark)
            component = self._component(t.enter_tag)
            if component not in margins:
                return 0., 0., margins, 0.
            margins[component] += t.stake_amount
            gross += t.amount*mark
        if real_live:
            # Available margin is authoritative, including other account
            # positions/orders. _capacity subtracts our occupied margin once.
            cash = max(0., float(self.wallets.get_free('USDT')))+sum(margins.values())
        return max(0., equity), cash, margins, gross

    def _capacity(self, component, current_time, leverage, pair=None, rate=None, initial=False):
        equity, cash, margins, gross = self._account(current_time, pair, rate)
        cap = max(0., equity*self.profile['margin_caps'][component]-margins[component])
        if initial and component == 'grid':
            cap /= float(self.GRID_LEVELS+1)*1.05
        total = max(0., min(cash*.99, equity*self.profile['total_margin_cap'])-sum(margins.values()))
        gross_left = max(0., equity*self.profile['gross_cap']-gross)/leverage
        return min(cap, total, gross_left)

    def _rotation_rate(self, pair, current_time, requested_pair, current_rate):
        if pair == requested_pair:
            return current_rate
        if self._live_context_mode():
            ticker = self.dp.ticker(pair)
            return float(ticker.get('last') or 0.)
        i = int(np.searchsorted(self.rotation.book['times'], int(current_time.timestamp())//3600*3600))
        if i >= len(self.rotation.book['times']):
            return 0.
        return float(self.rotation.book['open'][i, self.rotation.assets[pair]])

    def _rotation_choice(self, current_time, requested_pair, current_rate):
        stamp = int(current_time.timestamp())//3600*3600
        if self._live_context_mode():
            if not self._live_entry_batch_gate(current_time)[0] or self.rotation.ready_at != stamp:
                return None
        elif int(current_time.timestamp()) % 3600:
            return None
        opened = Trade.get_trades_proxy(is_open=True)
        if len(opened) >= self.MAX_OPEN_TRADES or any(self._component(t.enter_tag) == 'rotation' for t in opened):
            return None
        occupied = {t.pair for t in opened}
        key = (stamp, tuple(sorted(occupied)))
        if key in self._rotation_choices and not self._live_context_mode():
            return self._rotation_choices[key]
        third = self.rotation
        chosen = None
        for pair, (score, side) in sorted(third.candidates.get(stamp, {}).items(), key=lambda x: (-x[1][0], x[0])):
            if pair in occupied or not third._ready(pair, current_time):
                continue
            rate = self._rotation_rate(pair, current_time, requested_pair, current_rate)
            plan = third._plan(pair, current_time, rate, side)
            if plan is None:
                continue
            equity, _, _, _ = self._account(current_time, pair, rate)
            factor = third.p.short_tilt_weight if side < 0 else 2.-third.p.short_tilt_weight
            risk = equity*.99*third.p.risk_fraction*factor
            budget = min(risk/(plan[2]+2*.0008), equity*.99*third.p.gross_cap/third.p.slots,
                         self._capacity('rotation', current_time, 3., pair, rate, initial=True)*3.)
            market = self.dp.market(pair)
            if not market or not market.get('active', True):
                continue
            limits = market.get('limits', {})
            max_qty = limits.get('amount', {}).get('max')
            raw_amount = max(0., budget)/rate
            if max_qty is not None:
                raw_amount = min(raw_amount, float(max_qty))
            # Binance exposes separate ordinary and market-order lot caps.
            # CCXT's generic amount maximum may contain only LOT_SIZE.
            # Apply both before selecting a candidate so a large account does
            # not reject the best candidate instead of taking its valid lot.
            for rule in market.get('info', {}).get('filters', []):
                if rule.get('filterType') in {'LOT_SIZE', 'MARKET_LOT_SIZE'}:
                    cap = float(rule.get('maxQty') or 0.)
                    if cap > 0:
                        raw_amount = min(raw_amount, cap)
            amount = float(self.dp._exchange.amount_to_contract_precision(pair, raw_amount))
            minimum_qty = float(limits.get('amount', {}).get('min') or 0.)
            minimum_cost = float(limits.get('cost', {}).get('min') or 0.)
            if amount <= 0 or amount < minimum_qty or amount*rate < minimum_cost:
                continue
            chosen = {'pair': pair, 'amount': amount, 'side': side, 'plan': plan,
                      'risk_multiplier': factor, 'score': score}
            break
        self._rotation_choices = {key: chosen}
        return chosen

    def leverage(self, pair, current_time, current_rate, proposed_leverage, max_leverage, entry_tag, side, **kwargs):
        if self._component(entry_tag) == 'rotation':
            value = min(3., max_leverage)
        else:
            reference = self.wallets.get_trade_stake_amount(pair, 2, update=False)
            cap = self.dp._exchange.get_max_leverage(pair, reference)
            value = super().leverage(pair, current_time, current_rate, proposed_leverage,
                                     min(max_leverage, cap), entry_tag, side, **kwargs)
        self._entry_leverages[(pair, int(current_time.timestamp()))] = value
        return value

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, min_stake, max_stake, leverage, entry_tag, side, **kwargs):
        if self._component(entry_tag) != 'rotation':
            return super().custom_stake_amount(pair, current_time, current_rate, proposed_stake,
                                               min_stake, max_stake, leverage, entry_tag, side, **kwargs)
        try:
            return self._rotation_stake_amount(pair, current_time, current_rate, min_stake, max_stake, leverage)
        except Exception:
            # Freqtrade's callback default is the proposed stake. A failed
            # rotation calculation must instead deny the new position.
            logger.exception('Quality rotation stake calculation failed; entry denied for %s', pair)
            return 0.

    def _rotation_stake_amount(self, pair, current_time, current_rate, min_stake, max_stake, leverage):
        selected = self._rotation_choice(current_time, pair, current_rate)
        if selected is None or selected['pair'] != pair:
            return 0.
        original_amount = selected['amount']
        nominal = original_amount*current_rate/leverage
        if nominal > max_stake or max_stake < (min_stake or 0.):
            return 0.
        stake = max(nominal*(1+1e-12), min_stake or 0.)
        at_boundary = stake > max_stake
        stake = min(stake, max_stake)
        precision = lambda q: self.dp._exchange.amount_to_contract_precision(pair, q)
        matches = lambda amount: all(math.isclose(q, amount, rel_tol=1e-10, abs_tol=1e-10)
            for q in [precision(stake*leverage/current_rate), precision(stake/current_rate*leverage)])
        amount = original_amount
        if at_boundary and not matches(amount):
            # A capped stake may not represent the exact final lot in both
            # floating-point operation orders. Use the next smaller valid lot.
            amount = precision(math.nextafter(original_amount, 0.))
            stake = max(amount*current_rate/leverage*(1+1e-12), min_stake or 0.)
        if amount <= 0 or not matches(amount) or stake > max_stake:
            return 0.
        if amount != original_amount:
            selected.update(amount=amount, risk_multiplier=selected['risk_multiplier']*amount/original_amount)
        self.rotation.plans[pair] = selected['plan']
        self.rotation.hour_plan = {pair: selected}
        return stake

    def confirm_trade_entry(self, pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side, **kwargs):
        try:
            return self._confirm_entry_checked(pair, order_type, amount, rate, time_in_force,
                                               current_time, entry_tag, side, **kwargs)
        except Exception:
            logger.exception('Three-strategy entry validation failed; entry denied for %s', pair)
            return False

    def _confirm_entry_checked(self, pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side, **kwargs):
        component = self._component(entry_tag)
        opened = Trade.get_trades_proxy(is_open=True)
        if len(opened) >= self.MAX_OPEN_TRADES or any(t.pair == pair or self._component(t.enter_tag) == component for t in opened):
            return False
        if component != 'rotation':
            return super().confirm_trade_entry(pair, order_type, amount, rate, time_in_force,
                                               current_time, entry_tag, side, **kwargs)
        lev = self._entry_leverages.get((pair, int(current_time.timestamp())), 3.)
        if amount*rate/lev > self._capacity(component, current_time, lev, pair, rate, initial=True)*(1+1e-8):
            return False
        selected = self._rotation_choice(current_time, pair, rate)
        return bool(selected and selected['pair'] == pair and selected['side'] == (-1 if side == 'short' else 1)
                    and math.isclose(amount, selected['amount'], rel_tol=1e-10, abs_tol=1e-9))

    def order_filled(self, pair, trade, order, current_time, **kwargs):
        if self._component(trade.enter_tag) == 'rotation':
            return self.rotation.order_filled(pair, trade, order, current_time, **kwargs)
        return super().order_filled(pair, trade, order, current_time, **kwargs)

    def custom_stoploss(self, pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs):
        if self._component(trade.enter_tag) == 'rotation':
            return self.rotation.custom_stoploss(pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs)
        return super().custom_stoploss(pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs)

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        if self._component(trade.enter_tag) == 'rotation':
            return self.rotation.custom_exit(pair, trade, current_time, current_rate, current_profit, **kwargs)
        return super().custom_exit(pair, trade, current_time, current_rate, current_profit, **kwargs)

    def adjust_trade_position(self, trade, current_time, current_rate, current_profit, min_stake, max_stake,
                              current_entry_rate, current_exit_rate, current_entry_profit, current_exit_profit, **kwargs):
        if self._component(trade.enter_tag) == 'rotation':
            return None
        return super().adjust_trade_position(trade, current_time, current_rate, current_profit, min_stake, max_stake,
                                             current_entry_rate, current_exit_rate, current_entry_profit, current_exit_profit, **kwargs)
