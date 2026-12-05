"""Execution adapters for the frozen portfolio, using native Freqtrade orders.

No exchange orders are sent here. custom_exit requests a normal reduce-only
exit, and the engine admits a fresh trade only after the old trade is closed.
"""
from datetime import datetime, timezone
from functools import wraps
import json
import logging
import math
import os
from pathlib import Path

from freqtrade.persistence import PairLocks, Trade
from .native_capacity import bounded_stake, limits

INTENT_KEY = 'priority_four_handoff_v1'


def victim_order(trade):
    tag = str(trade.enter_tag or '')
    rank = 0 if tag.startswith('recovery_') else 1 if tag.startswith('grid_box_') else 2
    return rank, trade.open_date_utc, trade.id


def install_entry_ordering():
    """Process-local ordering, enabled only on the new strategy instance."""
    from freqtrade.freqtradebot import FreqtradeBot
    original = FreqtradeBot.enter_positions
    if getattr(original, '_priority_four', False):
        return

    @wraps(original)
    def enter(engine):
        strategy = engine.strategy
        if not getattr(strategy, 'priority_four_execution', False):
            return original(engine)
        previous = engine.active_pair_whitelist
        target = strategy.priority_target(datetime.now(timezone.utc))
        if target and target['pair'] in previous:
            engine.active_pair_whitelist = [target['pair']] + [p for p in previous if p != target['pair']]
        try:
            return original(engine)
        finally:
            engine.active_pair_whitelist = previous

    enter._priority_four = True
    FreqtradeBot.enter_positions = enter


def install_market_limit(exchange):
    """Expose MARKET_LOT_SIZE before native leverage/stake validation."""
    if getattr(exchange, '_priority_four_max_stake', False):
        return
    original = exchange.get_max_pair_stake_amount

    @wraps(original)
    def maximum(pair, price, leverage=1.0):
        market = exchange.markets[pair]
        _, quantity, _, cost = limits(market)
        if not math.isfinite(quantity) or quantity <= 0:
            raise ValueError('A finite market exit quantity is required: ' + pair)
        return min(original(pair, price, leverage), quantity * price / leverage, cost / leverage)

    exchange.get_max_pair_stake_amount = maximum
    exchange._priority_four_max_stake = True


class LiveExecutionMixin:
    def priority_target(self, current_time):
        if self._live_context_mode():
            if (self.config.get('max_open_trades', 0) <= 0
                    or self._entry_signal_clock(current_time) is None):
                return None
        target = super().priority_target(current_time)
        if target and self._live_context_mode() and PairLocks.is_pair_locked(
                target['pair'], current_time, target['side']):
            return None
        return target

    def _priority_victims(self, current_time):
        target = self.priority_target(current_time)
        if not target:
            return None, []
        opened = list(Trade.get_trades_proxy(is_open=True))
        victims = [t for t in opened if t.pair == target['pair'] and self._component(t.enter_tag) != 'breakout']
        remaining = [t for t in opened if t not in victims]
        while len(remaining) >= self.MAX_OPEN_TRADES:
            candidates = sorted([t for t in remaining if self._component(t.enter_tag) != 'breakout'], key=victim_order)
            if not candidates:
                break
            victims.append(candidates[0])
            remaining.remove(candidates[0])
        return target, victims

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        if self._live_context_mode() and self._component(trade.enter_tag) != 'breakout':
            target, victims = self._priority_victims(current_time)
            if any(t.id == trade.id for t in victims) and not trade.has_open_orders:
                # Exchange protective stops are intentionally not has_open_orders.
                # Native execute_trade_exit cancels them, submits reduceOnly and
                # reconciles fills. A partial fill continues to occupy the pair.
                intent = dict(target=target, signal_hour=int(current_time.timestamp()) // 3600 * 3600,
                              old_trade_id=trade.id, old_tag=trade.enter_tag,
                              old_side=trade.trade_direction, requested_at=current_time.isoformat())
                previous = trade.get_custom_data(INTENT_KEY, None)
                if previous is None or previous.get('signal_hour') != intent['signal_hour']:
                    trade.set_custom_data(INTENT_KEY, intent)
                    Trade.commit()
                    self._four_log('handoff_requested', **intent)
                return 'yield_to_breakout'
        return super().custom_exit(pair, trade, current_time, current_rate, current_profit, **kwargs)

    def confirm_trade_exit(self, pair, trade, order_type, amount, rate, time_in_force,
                           exit_reason, current_time, **kwargs):
        if self._live_context_mode() and exit_reason == 'yield_to_breakout':
            target, victims = self._priority_victims(current_time)
            return bool(target and any(t.id == trade.id for t in victims) and not trade.has_open_orders
                        and order_type == 'market' and amount <= trade.amount * (1 + 1e-10))
        return super().confirm_trade_exit(pair, trade, order_type, amount, rate, time_in_force,
                                          exit_reason, current_time, **kwargs)

    def lock_pair(self, pair, until, reason=None, side='*'):
        if self._live_context_mode() and reason == 'Auto lock':
            closed = sorted(Trade.get_trades_proxy(pair=pair, is_open=False),
                            key=lambda t: (t.close_date_utc, t.id))
            last = closed[-1] if closed else None
            intent = last.get_custom_data(INTENT_KEY, None) if last else None
            if (last and last.exit_reason == 'yield_to_breakout' and intent
                    and intent['signal_hour'] <= until.timestamp() <= intent['signal_hour'] + self.LIVE_ENTRY_WINDOW_SECONDS
                    and not Trade.get_trades_proxy(pair=pair, is_open=True)):
                # Skip only the automatic lock generated by this confirmed yield.
                # User locks and all native protection-generated locks remain.
                self._four_log('handoff_auto_lock_waived', pair=pair, trade_id=last.id,
                               side=side, signal_hour=intent['signal_hour'])
                return None
        return super().lock_pair(pair, until, reason=reason, side=side)

    def leverage(self, pair, current_time, current_rate, proposed_leverage,
                 max_leverage, entry_tag, side, **kwargs):
        result = super().leverage(pair, current_time, current_rate, proposed_leverage,
                                  max_leverage, entry_tag, side, **kwargs)
        if self._live_context_mode():
            hour = int(current_time.timestamp()) // 3600 * 3600
            self._entry_leverages[(pair, hour)] = result
            if not hasattr(self, '_four_unsafe_leverage'):
                self._four_unsafe_leverage = {}
            self._four_unsafe_leverage[(pair, hour, entry_tag)] = (
                pair, int(current_time.timestamp())) in getattr(self, '_ru_unsafe_entries', set())
        return result

    def confirm_trade_entry(self, pair, order_type, amount, rate, time_in_force,
                            current_time, entry_tag, side, **kwargs):
        if not self._live_context_mode():
            return super().confirm_trade_entry(pair, order_type, amount, rate, time_in_force,
                                               current_time, entry_tag, side, **kwargs)
        try:
            return self._four_confirm_entry(pair, order_type, amount, rate, time_in_force,
                                             current_time, entry_tag, side, **kwargs)
        except Exception:
            # Freqtrade's callback fallback is True: never allow that fallback
            # to authorize an entry after a state/market validation failure.
            logging.getLogger(__name__).exception('Four-strategy entry denied after validation failure: %s', pair)
            return False

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake,
                            min_stake, max_stake, leverage, entry_tag, side, **kwargs):
        if not self._live_context_mode():
            return super().custom_stake_amount(pair, current_time, current_rate, proposed_stake,
                                               min_stake, max_stake, leverage, entry_tag, side, **kwargs)
        try:
            if self._entry_signal_clock(current_time) is None:
                return 0.
            hour = int(current_time.timestamp()) // 3600 * 3600
            if getattr(self, '_four_unsafe_leverage', {}).get((pair, hour, entry_tag), False):
                return 0.
            # Native callbacks may span a wall-clock second. Record the actual
            # leverage supplied by the engine, including its exchange clamp.
            self._entry_leverages[(pair, hour)] = leverage
            self._entry_leverages[(pair, int(current_time.timestamp()))] = leverage
            return super().custom_stake_amount(pair, current_time, current_rate, proposed_stake,
                                               min_stake, max_stake, leverage, entry_tag, side, **kwargs)
        except Exception:
            logging.getLogger(__name__).exception('Four-strategy stake denied after calculation failure: %s', pair)
            return 0.

    def _four_confirm_entry(self, pair, order_type, amount, rate, time_in_force,
                            current_time, entry_tag, side, **kwargs):
        if self._live_context_mode():
            if self._entry_signal_clock(current_time) is None or order_type != 'market':
                return False
            if PairLocks.is_pair_locked(pair, current_time, side):
                return False
            if Trade.get_trades_proxy(pair=pair, is_open=True):
                return False
            hour = int(current_time.timestamp()) // 3600 * 3600
            leverage = self._entry_leverages.get((pair, hour))
            if leverage is None or getattr(self, '_four_unsafe_leverage', {}).get((pair, hour, entry_tag), False):
                return False
            self._entry_leverages[(pair, int(current_time.timestamp()))] = leverage
            maximum = limits(self.dp.market(pair))[1]
            if not math.isfinite(maximum) or amount > maximum + max(1e-10, maximum * 1e-12):
                return False
        allowed = super().confirm_trade_entry(pair, order_type, amount, rate, time_in_force,
                                              current_time, entry_tag, side, **kwargs)
        if allowed and self._live_context_mode() and (self.is_box(entry_tag) or self.is_recovery(entry_tag)):
            plans = self.box_plans if self.is_box(entry_tag) else self.recovery_plans
            if pair not in plans:
                return False
            self._durable_entry_plans[pair] = dict(tag=entry_tag,
                signal_hour=int(current_time.timestamp()) // 3600 * 3600, plan=plans[pair])
            path = self.four_state_dir / 'entry_plans.json'
            temp = path.with_suffix('.tmp')
            with temp.open('w') as stream:
                json.dump(dict(parameters_sha256=self.parameters_sha256, plans=self._durable_entry_plans),
                          stream, allow_nan=False)
                stream.flush(); os.fsync(stream.fileno())
            os.replace(temp, path)
        return allowed

    def _load_entry_plans(self):
        path = self.four_state_dir / 'entry_plans.json'
        self._durable_entry_plans = {}
        if path.exists():
            record = json.loads(path.read_text())
            if record['parameters_sha256'] not in getattr(self, 'STATE_COMPATIBLE_PARAMETER_HASHES', (self.parameters_sha256,)):
                raise ValueError('Pending entry plan parameters changed')
            self._durable_entry_plans = record['plans']
            for trade in Trade.get_trades_proxy(is_open=True):
                saved = self._durable_entry_plans.get(trade.pair)
                if (saved and saved['tag'] == trade.enter_tag
                        and saved['signal_hour'] == int(trade.open_date_utc.timestamp()) // 3600 * 3600):
                    plans = self.box_plans if self.is_box(trade.enter_tag) else self.recovery_plans
                    plans[trade.pair] = saved['plan']

    def order_filled(self, pair, trade, order, current_time, **kwargs):
        result = super().order_filled(pair, trade, order, current_time, **kwargs)
        if self._live_context_mode():
            self._four_log('native_fill', pair=pair, trade_id=trade.id, tag=trade.enter_tag,
                           order_id=order.order_id, side=order.ft_order_side,
                           amount=float(order.filled or 0.), price=float(order.safe_price or 0.))
        return result

    def adjust_trade_position(self, trade, current_time, current_rate, current_profit,
                              min_stake, max_stake, current_entry_rate, current_exit_rate,
                              current_entry_profit, current_exit_profit, **kwargs):
        result = super().adjust_trade_position(trade, current_time, current_rate, current_profit,
            min_stake, max_stake, current_entry_rate, current_exit_rate, current_entry_profit,
            current_exit_profit, **kwargs)
        if not self._live_context_mode() or result is None:
            return result
        stake = result[0] if isinstance(result, tuple) else result
        if stake is None or stake <= 0:
            return result
        market = self.dp.market(trade.pair)
        maximum = limits(market)[1]
        if not math.isfinite(maximum):
            return None
        available = max(0., maximum - float(trade.amount))
        capped, record = bounded_stake(attempted_stake=stake, rate=current_entry_rate,
            leverage=trade.leverage, capacity=available * current_entry_rate,
            min_stake=float(min_stake or 0.), max_stake=max_stake,
            wallet_available=self.wallets.get_available_stake_amount(), market=market,
            amount_floor=lambda q: self.dp._exchange.amount_to_contract_precision(trade.pair, q))
        if capped < stake:
            self._four_log('position_market_quantity_cap', trade_id=trade.id, **record)
        if capped <= 0:
            return None
        return (capped, *result[1:]) if isinstance(result, tuple) else capped

    def _long_observe_equity(self, current_time):
        result = super()._long_observe_equity(current_time)
        if self._live_context_mode() and result is not None:
            self._save_four_risk_state(current_time)
        return result

    def _load_four_risk_state(self):
        path = self.four_state_dir / 'long_risk.json'
        initial = float(self.wallets.get_total(self.config['stake_currency']))
        if not math.isfinite(initial) or initial <= 0:
            raise ValueError('Cannot initialize portfolio equity')
        self._long_risk_peak = initial
        self._four_saved_peak = None
        if path.exists():
            record = json.loads(path.read_text())
            peak = float(record['peak'])
            if record['parameters_sha256'] not in getattr(self, 'STATE_COMPATIBLE_PARAMETER_HASHES', (self.parameters_sha256,)) or not math.isfinite(peak) or peak <= 0:
                raise ValueError('Invalid persistent portfolio risk state')
            self._long_risk_peak = max(initial, peak)
            self._four_saved_peak = peak
        self._long_risk_observation = None

    def _save_four_risk_state(self, current_time):
        mode = self._adaptive_state_mode()
        if mode:
            self._persist_adaptive_high_water(mode, current_time)
        peak = float(self._long_risk_peak)
        if peak == self._four_saved_peak:
            return
        path = self.four_state_dir / 'long_risk.json'
        temp = path.with_suffix('.tmp')
        record = dict(peak=peak, updated_at=current_time.isoformat(),
                      parameters_sha256=self.parameters_sha256)
        with temp.open('w') as stream:
            json.dump(record, stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        self._four_saved_peak = peak
