"""Research only: native rotation and rotation+Breakout comparison."""
from dataclasses import replace
import json
from pathlib import Path

from .BreakoutGridRotationDrawdown25LiveFreqtrade import BreakoutGridRotationDrawdown25LiveFreqtrade
from .ReadCacheMixin import ReadCacheMixin
from .rotation_upgrade_leverage import safe_leverage
from .pre_entry_liquidation import pre_entry_liquidation_price
from .rotation_upgrade_runtime import TwoStageRotationRuntime
from .rotation_upgrade_budget import ConsensusBudgetMixin
from .rotation_upgrade_capacity import CapacityAwareRotationMixin


class RotationUpgradeResearchFreqtrade(CapacityAwareRotationMixin, ConsensusBudgetMixin, ReadCacheMixin, BreakoutGridRotationDrawdown25LiveFreqtrade):
    def bot_start(self, **kwargs):
        mode = self.config.get('runmode', '')
        if str(getattr(mode, 'value', mode)) != 'backtest':
            raise RuntimeError('Research strategy is backtesting-only')
        super().bot_start(**kwargs)
        self._ru_output = Path(self.config['research_output'])
        self._ru_policy = self.config.get('research_rotation_policy', 'baseline')
        self._ru_leverage = float(self.config.get('research_rotation_leverage', 3.))
        self._ru_unsafe_entries = set()
        if self._ru_policy in {'long_two_stage', 'consensus_two_stage'}:
            self.rotation = TwoStageRotationRuntime(self)
        if self._ru_policy == 'long_keep_half':
            self.rotation.p = replace(self.rotation.p, long_floor_keep_fraction=.5)
        if self._ru_policy in {'long_floor', 'long_floor_rank'}:
            self.rotation.p = replace(self.rotation.p, long_floor_activation_atr=1.5)
        # Entry-only long variants are applied to the original closed-hour book.
        original_refresh = self.rotation.refresh
        def refresh(frames, **opts):
            original_refresh(frames, **opts)
            if self._ru_policy in {'long_trend55', 'consensus_trend55'}:
                book = self.rotation.book
                self.rotation.signals['entry_long'] &= (book['close'] > book['ema55']) & (book['ema21'] > book['ema55'])
            if self._ru_policy in {'long_rank', 'long_floor_rank', 'long_pullback', 'long_reclaim'}:
                from .QualityRotationPolicy import policy
                params = replace(self.rotation.p, rank_after_filters=True) if 'rank' in self._ru_policy else replace(self.rotation.p, entry_mode='reclaim' if self._ru_policy == 'long_reclaim' else 'pullback')
                other = policy(self.rotation.book, params)
                for key in other:
                    if key.endswith('_long'):
                        self.rotation.signals[key] = other[key]
        self.rotation.refresh = refresh

    def populate_entry_trend(self, dataframe, metadata):
        frame = dataframe.copy()
        components = ['grid']
        if self.config['study_mode'] == 'rotation':
            components.append('bo')
        for component in components:
            for column in (component+'_entry', component+'_entry_long', component+'_entry_short'):
                if column in frame:
                    frame[column] = 0
        return super().populate_entry_trend(frame, metadata)

    def _ranked_candidates(self, component, current_time):
        if component == 'grid' or (component == 'breakout' and self.config['study_mode'] == 'rotation'):
            return []
        return super()._ranked_candidates(component, current_time)

    def leverage(self, pair, current_time, current_rate, proposed_leverage, max_leverage, entry_tag, side, **kwargs):
        if self._component(entry_tag) != 'rotation' or self._ru_leverage == 3.:
            return super().leverage(pair, current_time, current_rate, proposed_leverage, max_leverage, entry_tag, side, **kwargs)
        value = min(self._ru_leverage, max_leverage)
        selected = self._rotation_choice(current_time, pair, current_rate)
        key = (pair, int(current_time.timestamp()))
        if selected is not None and selected['pair'] == pair:
            stop, atr, _ = selected['plan']
            amount = selected['amount']
            def boundary(lev):
                stake = amount*current_rate/lev
                return pre_entry_liquidation_price(self.dp._exchange,
                    pair=pair, open_rate=current_rate, is_short=(side == 'short'),
                    amount=amount, stake_amount=stake, leverage=lev,
                    wallet_balance=stake, open_trades=[])
            safe, attempts = safe_leverage(self._ru_leverage, max_leverage, stop,
                                          selected['side'], max(current_rate*1e-5, .05*atr), boundary)
            if safe is None:
                self._ru_unsafe_entries.add(key)
            else:
                value = safe
            with (self._ru_output/'leverage_decisions.jsonl').open('a') as f:
                f.write(json.dumps(dict(time=current_time.isoformat(), pair=pair,
                                        initial_stop=stop, selected=safe, attempts=attempts))+'\n')
        self._entry_leverages[(pair, int(current_time.timestamp()))] = value
        return value

    def _rotation_stake_amount(self, pair, current_time, current_rate, min_stake, max_stake, leverage):
        if self._ru_leverage >= 5 and (leverage < 5 or (pair, int(current_time.timestamp())) in self._ru_unsafe_entries):
            return 0.
        # Parent selection deliberately retains its 3x *reference notional cap*.
        # The actual stake/confirmation use actual leverage; no risk multiplication.
        return super()._rotation_stake_amount(pair, current_time, current_rate, min_stake, max_stake, leverage)

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        original = super().custom_exit(pair, trade, current_time, current_rate, current_profit, **kwargs)
        if original is not None or self._ru_policy not in {'long_fast_structure', 'consensus_fast_structure', 'long_trend55', 'consensus_trend55'} or trade.is_short or self._component(trade.enter_tag) != 'rotation':
            return original
        if (current_time-trade.open_date_utc).total_seconds() < self.rotation.p.min_hold_hours*3600:
            return None
        i = self.rotation._closed_index(current_time)
        if i is None:
            return None
        j = self.rotation.assets[pair]
        book = self.rotation.book
        if self._ru_policy in {'long_trend55', 'consensus_trend55'}:
            if book['close'][i,j] < book['ema55'][i,j] and book['roc24'][i,j] < 0:
                return 'rotation_long_trend55_failure'
            return None
        if book['close'][i,j] < book['ema21'][i,j] and book['roc6'][i,j] < 0:
            return 'rotation_long_fast_structure'
        return None

    def order_filled(self, pair, trade, order, current_time, **kwargs):
        super().order_filled(pair, trade, order, current_time, **kwargs)
        if self._component(trade.enter_tag) != 'rotation':
            return
        record = dict(time=current_time.isoformat(), trade_id=trade.id, pair=pair,
                      is_short=bool(trade.is_short), leverage=trade.leverage,
                      side=order.ft_order_side, price=order.safe_price, amount=order.safe_amount,
                      initial_stop=trade.get_custom_data('rotation_initial_stop', None),
                      liquidation_price=trade.liquidation_price, stop_loss=trade.stop_loss)
        with (self._ru_output/'rotation_fills.jsonl').open('a') as f:
            f.write(json.dumps(record, default=str, allow_nan=False)+'\n')
