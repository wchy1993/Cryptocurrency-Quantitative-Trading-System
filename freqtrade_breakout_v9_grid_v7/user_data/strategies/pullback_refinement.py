"""Development alternatives that separate normal-tier protection from a strong trend."""
from dataclasses import replace
import math
import pandas as pd

from pullback_policy import Profile, PullbackPolicyMixin, protected_price


# entry filter, protect only ordinary entries, strong-tier trail/horizon extension
REFINEMENTS = {
    'normal_trail': ('original', True, False),
    'long_runner': ('original', False, True),
    'normal_trail_runner': ('original', True, True),
    'support_trail': ('normal_support', True, False),
    'prior_trail_runner': ('prior_retest', True, True),
}


class PullbackRefinementMixin(PullbackPolicyMixin):
    def _refinement(self):
        return REFINEMENTS[getattr(self, 'PULLBACK_RULE', None) or self.config['pullback_rule']]

    def _pullback_profile(self):
        return Profile(entry=self._refinement()[0])

    def bot_start(self, **kwargs):
        super().bot_start(**kwargs)
        if self._refinement()[2]:
            p = self.box_p
            self.box_p = replace(p, trail_atr=4., hold_hours=96,
                                 normal_trail_atr=p.normal_trail_atr or p.trail_atr,
                                 normal_hold_hours=p.normal_hold_hours or p.hold_hours)

    def _managed_box_state(self, pair, trade, current_time):
        state = super()._managed_box_state(pair, trade, current_time)
        if not self._refinement()[1] or not state or state.get('signal_tier') != 'normal':
            return state
        candle = self._latest_completed_precision_candle(pair, current_time)
        if candle is None:
            return state
        stamp = pd.Timestamp(candle['date'])
        age = pd.Timestamp(current_time) - stamp
        if stamp < trade.open_date_utc or not pd.Timedelta(minutes=1) <= age < pd.Timedelta(minutes=2):
            return state
        floor = protected_price('tiered_lock', 'normal', state['entry_rate'], state['initial_distance'],
                                float(candle['close']), self.box_p.fee_per_side)
        if floor is not None and math.isfinite(floor) and floor > state['stop']:
            state = {**state, 'stop':floor}
            trade.set_custom_data(self.BOX_STATE_KEY, state)
        return state
