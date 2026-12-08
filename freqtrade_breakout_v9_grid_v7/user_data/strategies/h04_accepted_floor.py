"""Protect an accepted H04 continuation with an executable, one-way stop."""
import math

from freqtrade.strategy import stoploss_from_absolute


def accepted_three(stamps, bars, now, opened, level):
    """Only use the three consecutive completed minutes following the first fill."""
    boundary = int(now) // 60 * 60
    i = int(stamps.searchsorted(boundary))
    if i < 3 or stamps[i-3] < opened:
        return False
    return (stamps[i-3] == boundary-180 and stamps[i-2] == boundary-120 and stamps[i-1] == boundary-60
            and bool((bars[i-3:i,3] >= level).all()))


class AcceptedFloorMixin:
    def _accepted_stop(self, pair, trade, now):
        if trade.is_short or str(trade.enter_tag) != 'bo_rebuild_continuation_long':
            return None
        plan = trade.get_custom_data('rebuild_plan', None)
        if not plan or not math.isfinite(plan['unit']) or plan['unit'] <= 0:
            return None
        floor = trade.get_custom_data('h04_accepted_floor', None)
        if floor is None:
            stamps, bars = self._cs08._minutes.arrays(pair)
            if not accepted_three(stamps, bars, now.timestamp(), plan['opened'], plan['anchor'] + plan['unit']):
                return None
        target = (trade.open_rate * (1 + trade.fee_open) + .15 * plan['unit']) / (1 - trade.fee_close)
        target = float(self._cs08._round_stop(pair, target, False))
        if floor is None or target > floor:
            trade.set_custom_data('h04_accepted_floor', target)
            return target
        return floor

    def custom_stoploss(self, pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs):
        original = super().custom_stoploss(pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs)
        floor = self._accepted_stop(pair, trade, current_time)
        if floor is None or current_rate <= floor:
            return original
        tighter = stoploss_from_absolute(floor, current_rate=current_rate, is_short=False, leverage=trade.leverage)
        return min(original, tighter) if original is not None else tighter

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        original = super().custom_exit(pair, trade, current_time, current_rate, current_profit, **kwargs)
        if original:
            return original
        floor = self._accepted_stop(pair, trade, current_time)
        if floor is not None and current_rate <= floor:
            return 'h04_accepted_floor_crossed'
        return None
