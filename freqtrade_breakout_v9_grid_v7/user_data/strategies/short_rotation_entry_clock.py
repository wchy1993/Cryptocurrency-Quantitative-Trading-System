"""Use a frozen entry profile with the production short-rotation runtime."""
from dataclasses import replace
import json
from pathlib import Path


class RotationClockMixin:
    def bot_start(self, **kwargs):
        super().bot_start(**kwargs)
        trial = self.config.get('research_rotation_entry')
        if trial is None:
            trial = json.loads(Path(__file__).with_name('short_rotation_entry_rule.json').read_bytes())['parameters']
        elif getattr(self.config.get('runmode'), 'value', None) != 'backtest':
            raise ValueError('Unfrozen entry profiles require backtest mode')
        allowed = {'rebalance_hours', 'lookback', 'fast_confirm', 'score_mode', 'entry_rank_limit'}
        if set(trial) - allowed:
            raise ValueError('Entry profile may only change signal timing or asset ranking')
        if self.rotation.book is not None:
            raise RuntimeError('Entry rules must be loaded before building any market context')
        self.rotation.p = replace(self.rotation.p, **trial)
