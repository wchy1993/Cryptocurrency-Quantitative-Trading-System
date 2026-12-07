"""Use the frozen new signals with the incumbent's native one-slot risk and execution."""
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import json
import pandas as pd

from RecoveryOnly import RecoveryOnly
from signals import EXITS, build, hourly_inputs


class ComplementOnly(RecoveryOnly):
    def bot_start(self, **kwargs):
        super().bot_start(**kwargs)
        self.rule = json.loads(Path(self.config['complement_selection']).read_bytes())
        stop, target, hours = EXITS[self.rule['exit']]
        values = asdict(self.recovery_p)
        values.update(family='complement', direction_overrides=None, stop_atr=stop, target_atr=target, hold_hours=hours)
        self.recovery_p = SimpleNamespace(**values)
        self.data_root = Path(self.config['datadir'])/'futures'
        self.btc_close = hourly_inputs(self.data_root, 'BTC/USDT:USDT')[0].close

    def _recovery_features(self, pair):
        if pair not in self.recovery_frames:
            bars, rates = hourly_inputs(self.data_root, pair)
            name = self.rule['family']
            frame = build(bars, self.btc_close, rates, (name,))
            for side in ('long','short'):
                scores = frame[name+'_'+side]
                frame['fb_'+side] = scores.notna()
                frame['fb_score_'+side] = scores
            self.recovery_frames[pair] = frame
        return self.recovery_frames[pair]
