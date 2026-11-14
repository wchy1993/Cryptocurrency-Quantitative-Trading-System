"""Size the actual order before applying the native leverage-tier gate.

Both native entry paths use this same scoped resolver. The installed engine,
market metadata and wallet are never modified. Temporary callback bindings are
restored even on failure. No order submission happens here. DCA/replacements
keep the leverage of the existing position and the existing whole-exit cap.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import wraps
import json
import logging
import math

from freqtrade.persistence import Trade
from .native_capacity import limits
from .quantity_precision import representable_stake, resize_choice
from .pre_entry_liquidation import pre_entry_liquidation_price

LOGGER = logging.getLogger(__name__)
DEFAULT_POLICY = dict(mode='actual_order', soft_start=.5, soft_ceiling=.9)


def softened_quantity(quantity, maximum, policy):
    """Identity at low utilization; monotone continuous approach to headroom."""
    if policy['mode'] == 'actual_order':
        return quantity
    if policy['mode'] == 'hard_headroom':
        fraction=float(policy['soft_ceiling'])
        if not 0<fraction<1:raise ValueError('Invalid hard quantity headroom')
        return min(quantity,maximum*fraction)
    if policy['mode'] != 'soft_headroom':raise ValueError('Unknown sizing policy')
    start = float(policy['soft_start']) * maximum
    ceiling = float(policy['soft_ceiling']) * maximum
    if not 0 < start < ceiling < maximum:
        raise ValueError('Invalid capacity headroom policy')
    if quantity <= start:
        return quantity
    return start + (ceiling-start) * -math.expm1(-(quantity-start)/(ceiling-start))


@contextmanager
def bindings(obj, **methods):
    """Instance-local bindings; retain whether each original was inherited."""
    old = {key: (key in vars(obj), getattr(obj, key)) for key in methods}
    try:
        for key, value in methods.items():
            setattr(obj, key, value)
        yield
    finally:
        for key, (owned, value) in old.items():
            if owned:
                setattr(obj, key, value)
            else:
                delattr(obj, key)


def clear_choices(strategy, pair, now):
    # A different provisional leverage can change margin capacity and selected
    # quantity. Never reuse a choice calculated for the previous trial.
    for name in ('_rotation_choices', 'box_choices', 'recovery_choices'):
        getattr(strategy, name, {}).clear()
    for key in list(getattr(strategy, '_entry_leverages', {})):
        if key[0] == pair:
            strategy._entry_leverages.pop(key)
    strategy._ru_unsafe_entries.discard((pair, int(now.timestamp())))
    hour = int(now.timestamp()) // 3600 * 3600
    for key in list(getattr(strategy, '_four_unsafe_leverage', {})):
        if key[0] == pair and key[1] == hour:
            strategy._four_unsafe_leverage.pop(key)


def protective_stop(strategy, pair, rate, now, tag, side):
    if strategy.is_box(tag):
        plan = strategy.box_plans.get(pair)
        return (plan['plan']['stop'], plan['plan']['atr']) if plan else (None, None)
    if strategy.is_recovery(tag):
        plan = strategy.recovery_plans.get(pair)
        return (plan['plan']['stop'], plan['plan']['atr']) if plan else (None, None)
    if strategy._component(tag) == 'rotation':
        plan = strategy.rotation.plans.get(pair)
        return (plan[0], plan[1]) if plan else (None, None)
    row = strategy._latest_signal_row(pair, 'breakout', now)
    if row is None:
        return None, None
    atr = float(row.get('atr', 0.))
    plan = strategy._market_stop_plan(pair, rate, atr, side == 'short')
    return (plan.hard_stop, atr) if plan else (None, None)


def resolve(strategy, exchange, wallets, pair, rate, now, tag, side,
            proposed_stake, stoploss):
    """Fixed point of original risk sizing, actual margin and native tiers.

The temporary upper bound permits evaluating a hypothetical order; every
successful result must pass the ORIGINAL native tier function on its actual
margin, native max stake, precision, wallet and stop/liquidation validation.
It is never authorization to submit an order above an exchange tier.
"""
    tier = exchange.get_max_leverage
    ceiling = float(tier(pair, 0.))
    trials = []
    try:
        legacy_max = float(tier(pair, proposed_stake))
    except Exception:
        legacy_max = None  # The proposed wallet allocation may exceed all tiers.
    for _ in range(12):
        clear_choices(strategy, pair, now)
        # Other ranked candidates may be examined. They are only hypothetical;
        # they receive their own complete actual-order validation if selected.
        def preview_tier(candidate, reference):
            return ceiling if candidate == pair else tier(candidate, 0.)
        with bindings(exchange, get_max_leverage=preview_tier):
            leverage = float(strategy.leverage(pair=pair, current_time=now,
                current_rate=rate, proposed_leverage=1., max_leverage=ceiling,
                entry_tag=tag, side=side))
            leverage = min(ceiling, max(1., leverage))
            minimum = float(exchange.get_min_pair_stake_amount(pair, rate, stoploss, leverage) or 0.)
            maximum = min(float(exchange.get_max_pair_stake_amount(pair, rate, leverage)),
                          float(wallets.get_available_stake_amount()))
            # Determine intended risk-sized quantity before a provisional
            # leverage tier can truncate it. A higher leverage can have a much
            # smaller notional ceiling (e.g. SIREN 5x vs 2x). The planning bound
            # retains wallet, market quantity and cost constraints; the ORIGINAL
            # native tier/max-stake bound is mandatory before returning a plan.
            min_qty, max_qty, min_cost, max_cost = limits(exchange.markets[pair])
            planning_maximum = min(float(wallets.get_available_stake_amount()),
                                   max_qty*rate/leverage, max_cost/leverage)
            stake = float(strategy.custom_stake_amount(pair=pair, current_time=now,
                current_rate=rate, proposed_stake=proposed_stake, min_stake=minimum,
                max_stake=planning_maximum, leverage=leverage, entry_tag=tag, side=side) or 0.)
        trial = dict(ceiling=ceiling, leverage=leverage, stake=stake,
                     minimum=minimum, maximum=maximum, planning_maximum=planning_maximum)
        trials.append(trial)
        if not math.isfinite(stake) or stake <= 0:
            return dict(stake=0., leverage=leverage, minimum=minimum,
                        reason='strategy_denied', trials=trials, legacy_max=legacy_max)
        if stake < minimum or stake > planning_maximum:
            raise ValueError('Strategy stake outside actual wallet/market bounds')
        quantity = float(exchange.amount_to_contract_precision(pair, stake/rate*leverage))
        min_qty, max_qty, min_cost, max_cost = limits(exchange.markets[pair])
        notional = quantity*rate
        if (quantity <= 0 or quantity < min_qty or quantity > max_qty
                or notional < min_cost or notional > max_cost):
            raise ValueError('Actual order violates quantity/notional limits')
        if (getattr(strategy,'execution_sizing_policy',{}).get('mode')=='hard_headroom'
                and quantity>strategy._headroom_remaining(pair)+max(1e-10,max_qty*1e-12)):
            raise ValueError('Actual order exceeds internal whole-position cap')
        # Check both the requested margin (with rounding cushion) and the exact
        # final quantity. No permissive wrapper is active here.
        allowed = min(float(tier(pair, stake)), float(tier(pair, notional/leverage)))
        trial.update(quantity=quantity, actual_tier=allowed)
        # Re-run the ORIGINAL leverage policy on the real ceiling, even when
        # the provisional leverage fits. Breakout deliberately selects 5x
        # when the available maximum is <=10x; accepting a provisional 10x
        # here would silently skip that existing defensive rule.
        if allowed < ceiling - 1e-12:
            ceiling = min(ceiling, allowed)
            continue
        if stake > maximum:
            raise ValueError('Resolved order exceeds original native max stake')
        stop, atr = protective_stop(strategy, pair, rate, now, tag, side)
        if stop is None or not math.isfinite(stop) or not math.isfinite(atr):
            raise ValueError('No protective-stop plan for actual order')
        liquidation = pre_entry_liquidation_price(exchange, pair=pair, open_rate=rate,
            is_short=side == 'short', amount=quantity, stake_amount=notional/leverage,
            leverage=leverage, wallet_balance=notional/leverage, open_trades=[])
        sign = -1 if side == 'short' else 1
        clearance = max(rate*1e-5, .05*atr)
        trial.update(stop=stop, buffered_liquidation=liquidation)
        if liquidation is None or sign*(stop-liquidation) <= clearance:
            if leverage <= 1.:
                return dict(stake=0., leverage=leverage, minimum=minimum,
                            reason='liquidation_clearance', trials=trials, legacy_max=legacy_max)
            ceiling = min(ceiling, 5. if leverage > 5. else leverage-1.)
            continue
        return dict(stake=stake, leverage=leverage, minimum=minimum,
                    quantity=quantity, reason='accepted', trials=trials,
                    legacy_max=legacy_max, actual_tier=allowed)
    raise ValueError('Actual-order leverage did not converge')


class ActualOrderSizingMixin:
    def _sizing_policy(self):
        return self.execution_sizing_policy

    def _headroom_remaining(self, pair, trade=None):
        maximum=limits(self.dp.market(pair))[1]
        cap=float(self.dp._exchange.amount_to_contract_precision(pair,
            maximum*float(self._sizing_policy()['soft_ceiling'])))
        opened=list(Trade.get_trades_proxy(pair=pair,is_open=True))
        if trade is not None and all(t is not trade for t in opened):opened.append(trade)
        reserved=0.
        for held in opened:
            reserved+=float(held.amount)
            for order in held.orders:
                if order.ft_is_open and order.ft_order_side==held.entry_side:
                    reserved+=max(0.,float(order.safe_amount)-float(order.safe_filled))
        return max(0.,cap-reserved)

    def _soft_choice(self, chosen, current_time):
        if chosen is None or chosen.get('_actual_capacity_sized'):
            return chosen
        if self._sizing_policy()['mode'] == 'actual_order':
            return chosen
        pair = chosen['pair']
        original = float(chosen['amount'])
        maximum = limits(self.dp.market(pair))[1]
        quantity = softened_quantity(original, maximum, self._sizing_policy())
        if self._sizing_policy()['mode']=='hard_headroom':
            quantity=min(quantity,self._headroom_remaining(pair))
        quantity = min(original, float(self.dp._exchange.amount_to_contract_precision(pair, quantity)))
        if quantity<=0:return None
        chosen['_actual_capacity_sized'] = True
        if quantity == original:
            return chosen
        resize_choice(chosen,quantity)
        self._sizing_log('capacity_headroom', time=current_time.isoformat(), pair=pair,
                         original_quantity=original, quantity=quantity, maximum=maximum)
        return chosen

    def _rotation_choice(self, current_time, requested_pair, current_rate):
        return self._soft_choice(super()._rotation_choice(current_time, requested_pair, current_rate), current_time)

    def _box_choice(self, current_time, requested_pair, current_rate):
        return self._soft_choice(super()._box_choice(current_time, requested_pair, current_rate), current_time)

    def _recovery_choice(self, current_time, requested_pair, current_rate):
        return self._soft_choice(super()._recovery_choice(current_time, requested_pair, current_rate), current_time)

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake,
                            min_stake, max_stake, leverage, entry_tag, side, **kwargs):
        stake = super().custom_stake_amount(pair, current_time, current_rate, proposed_stake,
            min_stake, max_stake, leverage, entry_tag, side, **kwargs)
        if not stake or self._component(entry_tag) != 'breakout':
            return stake
        quantity = stake/current_rate*leverage
        maximum = limits(self.dp.market(pair))[1]
        reduced = softened_quantity(quantity, maximum, self._sizing_policy())
        if self._sizing_policy()['mode']=='hard_headroom':
            reduced=min(reduced,self._headroom_remaining(pair))
        if reduced == quantity:
            return stake
        result = min(stake, reduced*current_rate/leverage)
        self._sizing_log('capacity_headroom', time=current_time.isoformat(), pair=pair,
            original_quantity=quantity, quantity=reduced, maximum=maximum)
        return result if result >= float(min_stake or 0.) else 0.

    def confirm_trade_entry(self, pair, order_type, amount, rate, time_in_force,
                            current_time, entry_tag, side, **kwargs):
        if self._sizing_policy()['mode']=='hard_headroom':
            remaining=self._headroom_remaining(pair)
            if amount>remaining+max(1e-10,remaining*1e-12):return False
        return super().confirm_trade_entry(pair,order_type,amount,rate,time_in_force,
            current_time,entry_tag,side,**kwargs)

    def adjust_trade_position(self, trade, current_time, current_rate, current_profit,
                              min_stake, max_stake, current_entry_rate, current_exit_rate,
                              current_entry_profit, current_exit_profit, **kwargs):
        result=super().adjust_trade_position(trade,current_time,current_rate,current_profit,
            min_stake,max_stake,current_entry_rate,current_exit_rate,current_entry_profit,
            current_exit_profit,**kwargs)
        if self._sizing_policy()['mode']!='hard_headroom' or result is None:return result
        stake=result[0] if isinstance(result,tuple) else result
        if stake is None or stake<=0:return result
        pair=trade.pair;remaining=self._headroom_remaining(pair,trade)
        precision=lambda q:self.dp._exchange.amount_to_contract_precision(pair,q)
        desired=float(precision(stake/current_entry_rate*trade.leverage))
        if desired<=remaining:return result
        quantity=float(precision(remaining))
        capped,quantity=representable_stake(quantity,current_entry_rate,trade.leverage,
            float(min_stake or 0.),min(max_stake,stake,self.wallets.get_available_stake_amount()),precision)
        self._sizing_log('positive_adjustment_headroom',pair=pair,time=current_time.isoformat(),
            original_quantity=desired,quantity=quantity,remaining_capacity=remaining)
        if capped<=0:return None
        return (capped,*result[1:]) if isinstance(result,tuple) else capped

    def _sizing_log(self, event, **values):
        with (self.study_output/'actual_order_sizing.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(event=event, **values), allow_nan=False, default=str)+'\n')


@contextmanager
def prepared_callbacks(engine, pair, rate, now, tag, side, stake, stoploss):
    strategy = engine.strategy
    try:
        plan = resolve(strategy, engine.exchange, engine.wallets, pair, rate,
                       now, tag, side, stake, stoploss)
    except Exception as error:
        LOGGER.exception('Actual-order sizing denied: %s', pair)
        strategy._sizing_log('error', pair=pair, time=now.isoformat(), error=repr(error))
        raise
    strategy._sizing_log('resolved', pair=pair, time=now.isoformat(), entry_tag=tag,
                         proposed_stake=stake, **plan)
    original_tier = engine.exchange.get_max_leverage
    def fixed_tier(candidate, reference):
        if candidate != pair:
            return original_tier(candidate, reference)
        return plan.get('actual_tier', max(1., plan['leverage']))
    def fixed_leverage(**kwargs):
        if kwargs['pair'] != pair or kwargs['current_rate'] != rate:
            raise ValueError('Entry context changed after sizing')
        return plan['leverage']
    def fixed_stake(**kwargs):
        if (kwargs['pair'] != pair or kwargs['current_rate'] != rate
                or kwargs['leverage'] != plan['leverage']):
            raise ValueError('Entry context changed after sizing')
        return plan['stake']
    with bindings(engine.exchange, get_max_leverage=fixed_tier), bindings(
            strategy, leverage=fixed_leverage, custom_stake_amount=fixed_stake):
        yield plan


def install(strategy):
    """Patch the process-local call sites, gated to this strategy instance."""
    strategy.actual_order_sizing_enabled = True
    from freqtrade.optimize.backtesting import Backtesting
    from freqtrade.freqtradebot import FreqtradeBot
    if not getattr(Backtesting.get_valid_entry_price_and_stake, '_actual_order_sizing', False):
        original = Backtesting.get_valid_entry_price_and_stake
        @wraps(original)
        def native(engine, pair, row, propose_rate, stake_amount, direction, current_time,
                   entry_tag, trade, order_type, price_precision, precision_mode_price):
            args = (pair, row, propose_rate, stake_amount, direction, current_time,
                    entry_tag, trade, order_type, price_precision, precision_mode_price)
            if trade is not None or not getattr(engine.strategy, 'actual_order_sizing_enabled', False):
                return original(engine, *args)
            try:
                if order_type != 'market':
                    raise ValueError('Actual-order resolver requires market entries')
                proposed = engine.wallets.get_trade_stake_amount(pair, engine.strategy.max_open_trades, update=False)
                with prepared_callbacks(engine, pair, propose_rate, current_time,
                        entry_tag, direction, proposed, -.05) as plan:
                    result = original(engine, *args)
                if (result[0] != propose_rate or result[2] != plan['leverage']
                        or result[1] > plan['stake']):
                    raise ValueError('Native callback fallback or changed entry context')
                return result
            except Exception:
                LOGGER.exception('Native entry denied after actual-order validation: %s', pair)
                return propose_rate, 0., 1., 0.
        native._actual_order_sizing = True
        Backtesting.get_valid_entry_price_and_stake = native
    if not getattr(FreqtradeBot.get_valid_enter_price_and_stake, '_actual_order_sizing', False):
        original_live = FreqtradeBot.get_valid_enter_price_and_stake
        @wraps(original_live)
        def live(engine, pair, price, stake_amount, trade_side, entry_tag, trade, mode, leverage_):
            if trade is not None or not getattr(engine.strategy, 'actual_order_sizing_enabled', False):
                return original_live(engine, pair, price, stake_amount, trade_side, entry_tag, trade, mode, leverage_)
            try:
                if leverage_ is not None or mode != 'initial':
                    raise ValueError('Unexpected explicit leverage or entry mode')
                rate = price or engine.exchange.get_rate(pair, side='entry', is_short=trade_side == 'short', refresh=True)
                now = datetime.now(timezone.utc)
                with prepared_callbacks(engine, pair, rate, now, entry_tag, trade_side,
                        stake_amount, engine.strategy.stoploss) as plan:
                    result = original_live(engine, pair, rate, stake_amount, trade_side,
                                           entry_tag, trade, mode, leverage_)
                if (result[0] != rate or result[2] != plan['leverage']
                        or result[1] > plan['stake']):
                    raise ValueError('Native callback fallback or changed entry context')
                return result
            except Exception:
                LOGGER.exception('Live entry denied after actual-order validation: %s', pair)
                return price or 0., 0., 1.
        live._actual_order_sizing = True
        FreqtradeBot.get_valid_enter_price_and_stake = live
