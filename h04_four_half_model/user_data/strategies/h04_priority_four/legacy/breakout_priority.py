"""Research admission contract for BO priority; no portfolio relabelling."""
from pathlib import Path
import json
import pandas as pd
from freqtrade.strategy import Trade


class BreakoutPriorityMixin:
    def bot_start(self, **kwargs):
        self.priority_signals = {}
        self.priority_output = Path(self.config['research_output'])
        super().bot_start(**kwargs)

    def populate_entry_trend(self, dataframe, metadata):
        frame = super().populate_entry_trend(dataframe, metadata)
        pair = metadata['pair']
        mask = frame.enter_tag.fillna('').str.startswith('bo_')
        for row in frame.loc[mask, ['date', 'enter_long', 'enter_short', 'enter_tag']].itertuples(index=False):
            # Candle date is its OPEN. Signal is available only after this hour closes.
            available = int(pd.Timestamp(row.date).timestamp()) + 3600
            assert bool(row.enter_long) != bool(row.enter_short)
            self.priority_signals.setdefault(available, {})[pair] = ('short' if row.enter_short else 'long', row.enter_tag)
        return frame

    def priority_target(self, current_time):
        signals = self.priority_signals.get(int(current_time.timestamp()) // 3600 * 3600, {})
        if not signals:
            return None
        if any(self._component(t.enter_tag)=='breakout' for t in Trade.get_trades_proxy(is_open=True)):
            return None
        # Includes BO's own one-position limit, cooldown, daily cap and ranking.
        ranked = self._ranked_candidates('breakout', current_time)
        if not ranked or ranked[0][1] not in signals:
            return None
        pair = ranked[0][1]
        side, tag = signals[pair]
        return dict(pair=pair, side=side, tag=tag, rank=float(ranked[0][0]))

    def _confirm_entry_checked(self, pair, order_type, amount, rate, time_in_force,
                               current_time, entry_tag, side, **kwargs):
        if self.config.get('research_breakout_priority') and self._component(entry_tag) != 'breakout':
            opened = Trade.get_trades_proxy(is_open=True)
            has_bo = any(self._component(t.enter_tag) == 'breakout' for t in opened)
            if not has_bo and len(opened) >= self.MAX_OPEN_TRADES - 1:
                return False
            if any(t.pair == pair for t in opened):
                return False
        return super()._confirm_entry_checked(pair, order_type, amount, rate, time_in_force,
                                               current_time, entry_tag, side, **kwargs)
