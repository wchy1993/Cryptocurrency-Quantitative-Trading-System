"""Carry a favorable cross-sectional move using stops from completed minute closes."""
from RecoveryOnly import RecoveryOnly


def protected_stop(entry, atr, previous_stop, side, completed_close, distance):
    advance = side * (completed_close - entry) / atr
    if advance < 1.5:
        return previous_stop
    candidate = entry + side * atr * max(1.1, advance - distance)
    return max(previous_stop, candidate) if side == 1 else min(previous_stop, candidate)


class ProtectedContinuation(RecoveryOnly):
    def _last_post_entry(self, pair, trade, current_time):
        if current_time <= trade.open_date_utc:
            return None
        row = self.minutes.completed(pair, current_time, 60)
        if row is None or row.date < trade.open_date_utc:
            return None
        return row

    def _managed_recovery_state(self, pair, trade, current_time):
        state = super()._managed_recovery_state(pair, trade, current_time)
        if not state:
            return state
        bar = self._last_post_entry(pair, trade, current_time)
        if bar is None:
            return state
        side = -1 if trade.is_short else 1
        new_stop = protected_stop(state['entry_rate'], state['atr'], state['stop'], side,
                                  float(bar.close), self.config['protection_trail_atr'])
        if new_stop != state['stop']:
            state = {**state, 'stop':new_stop}
            trade.set_custom_data(self.RECOVERY_STATE_KEY, state)
        return state

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        reason = super().custom_exit(pair, trade, current_time, current_rate, current_profit, **kwargs)
        if reason and reason != 'recovery_midpoint':
            return reason
        age_hours = (current_time - trade.open_date_utc).total_seconds() / 3600
        if age_hours >= 36:
            return 'recovery_time'
        if self.config['protection_stall'] and age_hours >= 12:
            bar = self._last_post_entry(pair, trade, current_time)
            side = -1 if trade.is_short else 1
            if bar is not None and side * (float(bar.close) - trade.open_rate) <= 0:
                return 'stalled_continuation'
        return None
