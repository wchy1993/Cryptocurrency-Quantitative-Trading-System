"""Causal H04 breakout alternatives operating on the released hourly and 15m features."""
import math

import numpy as np
import pandas as pd

from h04_priority_four.continuation.quantity_precision import representable_stake
from h04_priority_four.continuation.native_capacity import limits


def expansion_signals(f):
    native = f.family.copy()
    prior = native.abs().gt(0).shift(fill_value=False).rolling(6, min_periods=6).max().eq(1)
    continuous = pd.to_datetime(f.date, utc=True).diff(24).eq(pd.Timedelta(hours=24))
    common = (native.eq(0) & ~prior & continuous & f.member.eq(True) & f.q_ready.eq(True) & f.age.ge(1440)
              & f.quote24.ge(5_000_000) & f.compression.le(1.) & f.volume_ratio.ge(1.5))
    for side in (1, -1):
        level = f.high24 if side == 1 else f.low24
        distance = side * (f.close - level) + .75 * f.atr
        directional_rank = f.strength_rank if side == 1 else 1. - f.strength_rank
        breadth = f.breadth if side == 1 else 1. - f.breadth
        signal = (common & (side * (f.ema4_20 - f.ema4_50)).gt(0) & (side * f.slope4).gt(0)
                  & (side * f.eff12).ge(.20) & directional_rank.ge(.65) & breadth.ge(.45)
                  & (side * (f.close - level)).gt(0) & (side * (f.close - level)).shift().le(0)
                  & (side * (f.qclose2 - level)).gt(0) & (side * (f.qclose3 - level)).gt(0)
                  & distance.le(2.5 * f.atr) & distance.gt(0))
        extra = signal & signal.shift(fill_value=False).rolling(6, min_periods=6).max().eq(0)
        f.loc[extra, 'family'] = side * 2
        f.loc[extra, 'entry_stop_distance'] = distance.loc[extra]
        f.loc[extra, 'entry_score'] = -2. + .25 * directional_rank.loc[extra]
        f.loc[extra, 'shape_extra'] = True


def shape_frame(frame, profile):
    f = frame.copy()
    f['shape_extra'] = False
    if profile == 'expansion':
        expansion_signals(f)
    family = f.family.copy()
    side = np.sign(family)
    continuation = family.abs().eq(2)
    previous_high, previous_low = f.high.shift(), f.low.shift()
    adjacent = pd.to_datetime(f.date, utc=True).diff().eq(pd.Timedelta(hours=1))
    pivot = f.upper_band.where(side.gt(0), f.lower_band)
    pivot = pivot.where(~continuation, previous_high.where(side.gt(0), previous_low))
    if profile == 'expansion':
        pivot = pivot.where(~f.shape_extra, f.high24.where(side.gt(0), f.low24))
    atr = f.atr.where(f.atr.gt(0))
    penetration = (side * (f.close - pivot) / (.60 * atr)).clip(0, 1)
    trend = (side * f.eff12 / .50).clip(0, 1)
    close_location = f.close_position.where(side.gt(0), 1 - f.close_position)
    final_quarter = (.50 + side * (f.qclose3 - f.qclose2) / (.70 * atr)).clip(0, 1)
    quality = (.35 * trend + .35 * penetration + .15 * close_location + .15 * final_quarter)
    valid = adjacent & f.q_ready.eq(True) & family.abs().isin([1, 2]) & np.isfinite(quality)
    f['shape_quality'] = quality.where(valid)
    f['shape_pivot'] = pivot.where(valid)
    f['shape_prev_close'] = f.close.shift().where(adjacent)
    if 'retest' not in profile:
        return f

    fragile = continuation & valid & quality.lt(.5)
    f.loc[fragile, 'family'] = 0
    # The incumbent's continuation is a long reclaim. Only a previously issued long
    # may be republished. A native signal on the confirmation bar takes precedence.
    pending = (fragile & family.eq(2)).shift(fill_value=False)
    reference = pivot.shift()
    old_stop = (f.close - frame.entry_stop_distance).shift()
    new_distance = f.close - old_stop
    touched = f.low.le(reference + .30 * atr.shift()) & f.close.gt(f.close.shift())
    held = f.qclose2.gt(f.high.shift()) & f.qclose3.gt(f.high.shift())
    confirm = (pending & adjacent & family.eq(0) & f.member.eq(True) & f.q_ready.eq(True)
               & f.age.ge(1440) & f.low.gt(old_stop) & f.close.gt(reference)
               & f.qclose2.gt(reference) & f.qclose3.gt(reference) & (touched | held)
               & new_distance.gt(0) & new_distance.le(1.5 * frame.entry_stop_distance.shift()))
    f.loc[confirm, 'family'] = 2
    f.loc[confirm, 'entry_stop_distance'] = new_distance.loc[confirm]
    f.loc[confirm, 'entry_score'] = frame.entry_score.shift().loc[confirm]
    f.loc[confirm, 'shape_pivot'] = reference.loc[confirm]
    f.loc[confirm, 'shape_quality'] = quality.shift().loc[confirm]
    return f


def failed_shape(origin, row, rate, now):
    side = origin['side']
    if not row.q_ready or not math.isfinite(rate) or rate <= 0:
        return False
    bar = int(pd.Timestamp(row.date).timestamp())
    age_hours = (bar - origin['entry_hour']) // 3600
    if not 1 <= age_hours <= 12 or not bar + 3600 <= now < bar + 7200:
        return False
    if side * (rate - origin['anchor']) >= 0 or side * (row.close - origin['anchor']) >= 0:
        return False
    level = origin['pivot'] - side * origin['atr'] * (.15 + .35 * origin['quality'])
    if side * (row.close - level) >= 0:
        return False
    sustained = age_hours >= 2 and side * (row.shape_prev_close - level) < 0
    late_selling = side * (row.qclose2 - level) < 0 and side * (row.qclose3 - row.qclose1) < 0
    return bool(sustained or late_selling)


class BreakoutShapeMixin:
    def _shape_profile(self):
        return self.config['structure_profile']

    def _eligible_shape_frame(self, pair, frame):
        return frame

    def populate_entry_trend(self, dataframe, metadata):
        pair = metadata['pair']
        if pair in self._cs08_inputs:
            raw = self._cs08_inputs[pair]
            profile = self._shape_profile()
            enriched = shape_frame(raw, profile) if profile != 'original' else raw
            self._cs08_inputs[pair] = self._eligible_shape_frame(pair, enriched)
        return super().populate_entry_trend(dataframe, metadata)

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, min_stake,
                            max_stake, leverage, entry_tag, side, **kwargs):
        stake = super().custom_stake_amount(pair, current_time, current_rate, proposed_stake,
                                            min_stake, max_stake, leverage, entry_tag, side, **kwargs)
        profile = self._shape_profile()
        if not stake or ('probe' not in profile and profile != 'expansion') or not str(entry_tag).startswith('bo_rebuild_continuation'):
            return stake
        row = self._cs08._row(pair, current_time)
        if row is None:
            return 0. if profile == 'expansion' else stake
        if not math.isfinite(row.shape_quality):
            if profile == 'expansion' and row.shape_extra:
                return 0.
            return stake
        plan = self._cs08._entry_plans[(pair, side == 'short')]
        if profile == 'expansion':
            if not row.shape_extra:
                return stake
            target, budget, fraction = .5 * plan['target'], .5 * plan['budget'], plan['fraction']
        else:
            factor = .5 + .5 * min(1., max(0., row.shape_quality / .70))
            if factor >= 1.:
                return stake
            target, budget, fraction = plan['target'], plan['budget'], plan['fraction'] * factor
        quantity = min(target * fraction, stake * leverage / current_rate)
        floor = lambda q: self.dp._exchange.amount_to_contract_precision(pair, q)
        result, lot = representable_stake(quantity, current_rate, leverage, float(min_stake or 0.), max_stake, floor)
        min_quantity, _, min_cost, _ = limits(self.dp.market(pair))
        if not result or lot < min_quantity or lot * current_rate < min_cost:
            self._cs08._entry_plans.pop((pair, side == 'short'), None)
            return 0.
        plan.update(fraction=fraction, target=target, budget=budget, admitted_quantity=lot,
                    shape_quality=float(row.shape_quality), shape_extra=bool(row.shape_extra))
        return result

    def order_filled(self, pair, trade, order, current_time, **kwargs):
        result = super().order_filled(pair, trade, order, current_time, **kwargs)
        if ('failure' not in self._shape_profile() or not str(trade.enter_tag).startswith('bo_')
                or order.ft_order_side != trade.entry_side or trade.nr_of_successful_entries != 1
                or trade.get_custom_data('h04_shape_origin') is not None):
            return result
        row = self._cs08._row(pair, trade.open_date_utc)
        if row is not None and all(math.isfinite(v) for v in (row.shape_quality, row.shape_pivot, row.atr)):
            hour = int(trade.open_date_utc.timestamp()) // 3600 * 3600
            if int(pd.Timestamp(row.date).timestamp()) + 3600 == hour:
                trade.set_custom_data('h04_shape_origin', dict(side=-1 if trade.is_short else 1,
                    entry_hour=hour, anchor=float(order.safe_price), atr=float(row.atr),
                    pivot=float(row.shape_pivot), quality=float(row.shape_quality)))
        return result

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        reason = super().custom_exit(pair, trade, current_time, current_rate, current_profit, **kwargs)
        if reason or 'failure' not in self._shape_profile() or not str(trade.enter_tag).startswith('bo_'):
            return reason
        origin = trade.get_custom_data('h04_shape_origin')
        if origin:
            row = self._cs08._row(pair, current_time)
            if row is not None and failed_shape(origin, row, current_rate, int(current_time.timestamp())):
                return 'h04_failed_structure'
        return None
