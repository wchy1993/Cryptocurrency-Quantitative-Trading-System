"""One fourth-slot wallet prioritizing published Recovery and then hourly mark discounts."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from RecoveryOnly import RecoveryOnly
from basis import frame_for, still_dislocated
from h04_priority_four.legacy import recovery_math


class DualOnly(RecoveryOnly):
    def bot_start(self, **kwargs):
        super().bot_start(**kwargs)
        self.both_frames = set()
        self.recovery_math = SimpleNamespace(features=recovery_math.features, prepare_context=recovery_math.prepare_context,
            advance_stop=recovery_math.advance_stop, parameters_for_tier=self._parameters, entry_plan=self._entry_plan)

    @staticmethod
    def _parameters(p, tier):
        if tier == 'dislocation':
            return replace(p, direction_overrides=None, stop_atr=2., target_atr=2., hold_hours=3)
        return recovery_math.parameters_for_tier(p, tier)

    @staticmethod
    def _entry_plan(row, rate, side, parameters):
        if row is not None and row.fb_tier == 'dislocation':
            if not still_dislocated(rate, row.basis_mark, side, .003):
                return None
            row = row.copy()
            row['fb_valid'], row['recovery_atr'] = row['basis_valid'], row['basis_atr']
        return recovery_math.entry_plan(row, rate, side, parameters)

    def _recovery_features(self, pair):
        f = super()._recovery_features(pair)
        if pair in self.both_frames:
            return f
        b = frame_for(Path(self.config['datadir'])/'futures', pair, .003).reindex(f.index)
        original = f.fb_long | f.fb_short
        f['basis_mark'], f['basis_valid'], f['basis_atr'] = b.mark_close, b.fb_valid.eq(True), b.recovery_atr
        for label in ('long', 'short'):
            flag, score = 'fb_'+label, 'fb_score_'+label
            added = ~original & b[flag].eq(True)
            f.loc[f[flag], score] += 1_000_000.
            f.loc[added, flag] = True
            f.loc[added, score] = b.loc[added, score]
            f.loc[added, 'fb_tier'] = 'dislocation'
        self.both_frames.add(pair)
        return f

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        reason = super().custom_exit(pair, trade, current_time, current_rate, current_profit, **kwargs)
        if reason not in (None, 'recovery_invalidated'):
            return reason
        state = trade.get_custom_data(self.RECOVERY_STATE_KEY, None) or {}
        if state.get('signal_tier') != 'dislocation':
            return reason
        row = self._recovery_row(pair, current_time)
        return None if row is not None and row.basis_valid else 'recovery_invalidated'
