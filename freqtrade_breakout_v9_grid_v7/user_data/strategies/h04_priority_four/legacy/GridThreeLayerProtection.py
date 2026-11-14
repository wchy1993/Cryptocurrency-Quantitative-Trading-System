"""Selected deep_hour50 rule; persistent actual-fill-aware Grid protection."""

from datetime import timedelta, timezone

import math

from freqtrade.strategy import stoploss_from_absolute



class GridThreeLayerProtectionMixin:

    GRID_DEEP_ENABLED = True

    @staticmethod

    def _utc(value):
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value

    def _grid_cash_profit(self, trade, rate):
        """Actual campaign cash PnL, counting each settled funding fee once.

        Native total_profit adds realized_profit to a remaining-position PnL
        that can still contain already realized funding. Do not use that
        convenience field for the new cash-based protection rule.
        """
        # A partially filled live order already changes the campaign's cash
        # and quantity, even before the exchange marks the order closed.
        orders = [o for o in trade.orders if o.filled]
        if not orders:
            return float(trade.calculate_profit(rate).total_profit)
        signature = (float(trade.fee_open), float(trade.fee_close),
                     tuple((o.ft_order_side, float(o.safe_amount_after_fee),
                            float(o.safe_price)) for o in orders))
        cache = getattr(self, '_grid_cash_position_cache', None)
        if cache is None:
            cache = self._grid_cash_position_cache = {}
        cached = cache.get(id(trade))
        side = -1. if trade.is_short else 1.
        if cached is None or cached[0] is not trade or cached[1] != signature:
            quantity = average = cash = 0.
            for order in orders:
                amount, price = float(order.safe_amount_after_fee), float(order.safe_price)
                entry = order.ft_order_side == trade.entry_side
                cash -= amount * price * (trade.fee_open if entry else trade.fee_close)
                if entry:
                    average = (quantity * average + amount * price) / (quantity + amount)
                    quantity += amount
                else:
                    cash += side * amount * (price - average)
                    quantity = max(0., quantity - amount)
            cached = (trade, signature, quantity, average, cash)
            cache[id(trade)] = cached
        _, _, quantity, average, cash = cached
        return (cash + side * quantity * (rate - average)
                - quantity * rate * trade.fee_close + float(trade.funding_fees or 0.))

    def _campaign_target_price(self, trade, current_rate, target):
        # Fill-ledger campaign cash PnL is affine in the remaining exit price.
        net = self._grid_cash_profit(trade, current_rate)
        step = max(abs(current_rate) * .001, 1e-12)
        slope = (self._grid_cash_profit(trade, current_rate + step) - net) / step
        if not math.isfinite(slope) or abs(slope) < 1e-18:
            return None
        rate = current_rate + (target - net) / slope
        return rate if math.isfinite(rate) and rate > 0 else None

    def custom_stoploss(self, pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs):
        inherited = super().custom_stoploss(pair, trade, current_time, current_rate,
                                           current_profit, after_fill, **kwargs)
        target = self._confirmed_grid_floor(pair, trade, current_time)
        if target is None or self._grid_cash_profit(trade, current_rate) <= target:
            return inherited
        rate = self._campaign_target_price(trade, current_rate, target)
        if rate is None:
            return inherited
        protected = abs(float(stoploss_from_absolute(rate, current_rate=current_rate,
                            is_short=trade.is_short, leverage=trade.leverage)))
        if protected <= 0:
            return inherited
        return protected if inherited is None else min(abs(float(inherited)), protected)

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        inherited = super().custom_exit(pair, trade, current_time, current_rate, current_profit, **kwargs)
        if inherited:
            return inherited
        target = self._confirmed_grid_floor(pair, trade, current_time)
        if target is not None and self._grid_cash_profit(trade, current_rate) <= target:
            return 'research_grid_confirmed_campaign_floor'
        return inherited

    def _confirmed_grid_floor(self, pair, trade, current_time):
        if not getattr(self, 'GRID_DEEP_ENABLED', False):
            return None
        if self._component(trade.enter_tag) != 'grid':
            return None
        budget = float(trade.get_custom_data('grid_risk_budget', 0.))
        if budget <= 0:
            return None
        state = trade.get_custom_data('grid_deep_confirmed_state', None)
        if state and state['armed']:
            # Once confirmed, the campaign cap persists through subsequent
            # actual fills. Its cash target is recalculated for the current lot.
            return -.50 * budget
        if (int(trade.get_custom_data('grid_entry_count', 1)) < 3
                or int(trade.get_custom_data('grid_tp_count', 0)) != 0):
            return None
        live = getattr(self, '_live_context_mode', lambda: False)()
        if live and any(o.filled and (o.ft_is_open or o.order_filled_date is None)
                        for o in trade.orders):
            # An in-flight partial fill has no final fill timestamp. Its new
            # position cannot be applied retrospectively to an hourly close.
            return None
        hour = self._utc(current_time).replace(minute=0, second=0, microsecond=0)
        if state and state['checked_hour'] == hour.isoformat():
            return None
        state = {'armed': False, 'checked_hour': hour.isoformat(), 'events': []}
        candle = self._latest_completed_precision_candle(pair, hour)
        if live and candle is None:
            return None
        if candle is not None:
            date = candle['date'].to_pydatetime() if hasattr(candle['date'], 'to_pydatetime') else candle['date']
            available = self._utc(date) + timedelta(minutes=1)
            if live and available != hour:
                # The boundary minute can arrive after the first bot loop.
                # Do not mark this hour checked until that candle is available.
                return None
            fills = [self._utc(o.order_filled_date) for o in trade.orders
                     if o.order_filled_date is not None and o.filled]
            latest = max(fills, default=None)
            # Use exactly the completed hourly boundary, and only a position
            # structure already in existence when that hourly candle closed.
            if available == hour and latest is not None and latest < available:
                net = self._grid_cash_profit(trade, float(candle['close']))
                if net / budget <= -.25:
                    state['armed'] = True
                    state['events'].append({'decision_time': current_time.isoformat(),
                        'candle_close': available.isoformat(), 'latest_fill': latest.isoformat(),
                        'price': float(candle['close']), 'profit': net, 'budget': budget,
                        'net_r': net / budget, 'floor_r': -.50,
                        'entry_count': int(trade.get_custom_data('grid_entry_count', 1)),
                        'tp_count': int(trade.get_custom_data('grid_tp_count', 0))})
        trade.set_custom_data('grid_deep_confirmed_state', state)
        return -.50 * budget if state['armed'] else None
