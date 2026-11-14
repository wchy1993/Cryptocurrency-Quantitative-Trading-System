"""Common research execution guard for the frozen market-order quantity rules.

Native Freqtrade reads LOT_SIZE but ignores MARKET_LOT_SIZE when computing
maximum stake. Expose the smaller bound before strategy sizing. Also limit the
whole position to one permitted market order, so a full stop can close it
without an invented order-splitting implementation. This position constraint
is conservative and additional to the exchange's per-order rule. No volume
participation limit, historical rule reconstruction, or fill guarantee.
"""
import atexit
import json
import math
from pathlib import Path

from .native_capacity import bounded_stake, limits


def expose_market_limit(market):
    minimum, maximum, _, _ = limits(market)
    amount = market.setdefault('limits', {}).setdefault('amount', {})
    amount['min'] = minimum
    if math.isfinite(maximum):
        amount['max'] = maximum


def remaining_quantity(market, position_amount):
    maximum = limits(market)[1]
    if not math.isfinite(maximum):
        raise ValueError('This frozen futures universe requires finite quantity maxima')
    if not math.isfinite(position_amount) or position_amount < 0:
        raise ValueError('Invalid existing position amount')
    return max(0., maximum - position_amount), maximum


def install(config, metadata, output, backtesting_class=None):
    from freqtrade.optimize.backtesting import Backtesting, DATE_IDX
    cls = backtesting_class or Backtesting
    names = ('_enter_trade', 'get_valid_entry_price_and_stake', '_process_exit_order')
    original = {n: getattr(cls, n) for n in names}
    contexts, events = {}, []
    counts = {'attempts': 0, 'clipped': 0, 'native_rejected': 0, 'checked_exits': 0}

    def valid(self, pair, row, propose_rate, stake_amount, direction, current_time,
              entry_tag, trade, order_type, price_precision, precision_mode_price):
        native = original['get_valid_entry_price_and_stake'](
            self, pair, row, propose_rate, stake_amount, direction, current_time,
            entry_tag, trade, order_type, price_precision, precision_mode_price)
        rate, stake, leverage, minimum = native
        ctx = contexts[id(self)]
        if stake <= 0 or leverage <= 0:
            counts['native_rejected'] += 1
            return rate, 0., leverage, minimum
        actual_rate = ctx['requested_rate'] or rate
        requested = ctx['requested_stake']
        attempted = min(stake, requested) if requested else stake
        position = float(trade.amount) if trade else 0.
        available, maximum = remaining_quantity(metadata['markets'][pair], position)
        floor_amount = lambda q: self.exchange.amount_to_contract_precision(pair, q)
        quantity = floor_amount(attempted / actual_rate * leverage)
        if quantity <= available:
            return rate, attempted, leverage, minimum
        counts['clipped'] += 1
        if available <= 0:
            ctx.update(reason='position_quantity_limit', position=position, maximum=maximum)
            return rate, 0., leverage, minimum
        capped, details = bounded_stake(
            attempted_stake=attempted, rate=actual_rate, leverage=leverage,
            capacity=available * actual_rate,
            min_stake=float(minimum or 0.),
            max_stake=float(self.exchange.get_max_pair_stake_amount(pair, actual_rate, leverage)),
            wallet_available=float(self.wallets.get_available_stake_amount()),
            market=metadata['markets'][pair], amount_floor=floor_amount)
        ctx.update(reason='remaining_position_quantity', position=position, maximum=maximum,
                   original_stake=stake, bounded=details)
        return rate, capped, leverage, minimum

    def enter(self, pair, row, direction, stake_amount=None, trade=None,
              requested_rate=None, requested_stake=None, entry_tag1=None):
        counts['attempts'] += 1
        ctx = dict(pair=pair, timestamp=int(row[DATE_IDX].timestamp()),
                   requested_rate=requested_rate, requested_stake=requested_stake,
                   adjustment=trade is not None)
        previous = contexts.get(id(self))
        contexts[id(self)] = ctx
        try:
            # The native validation and strategy confirmation are still called.
            # Replacement stake is bounded in valid() rather than overwriting it.
            result = original['_enter_trade'](
                self, pair, row, direction, stake_amount, trade,
                requested_rate=requested_rate, requested_stake=None, entry_tag1=entry_tag1)
            if result:
                maximum = limits(metadata['markets'][pair])[1]
                if float(result.amount) > maximum + max(1e-10, maximum * 1e-12):
                    raise RuntimeError('Position exceeds single-market-order exit capacity')
            return result
        except Exception as exc:
            ctx['error'] = repr(exc)
            raise
        finally:
            if previous is None:
                contexts.pop(id(self), None)
            else:
                contexts[id(self)] = previous
            if 'reason' in ctx or 'error' in ctx:
                events.append(ctx)

    def exit_order(self, order, trade, current_time, row, pair):
        maximum = limits(metadata['markets'][pair])[1]
        counts['checked_exits'] += 1
        if float(order.safe_amount) > maximum + max(1e-10, maximum * 1e-12):
            events.append(dict(pair=pair, error='exit_quantity_limit', amount=float(order.safe_amount)))
            raise RuntimeError('Exit exceeds frozen market quantity limit')
        return original['_process_exit_order'](self, order, trade, current_time, row, pair)

    cls._enter_trade = enter
    cls.get_valid_entry_price_and_stake = valid
    cls._process_exit_order = exit_order

    def save():
        (Path(output) / 'market_limit_events.json').write_text(json.dumps(
            dict(counts=counts, events=events, single_position_quantity_cap=True,
                 volume_participation_cap=False), indent=2, allow_nan=False) + '\n')
    atexit.register(save)
    return dict(save=save, events=events, restore=lambda: [setattr(cls, k, v) for k, v in original.items()])
