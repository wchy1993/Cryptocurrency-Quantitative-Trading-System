"""Native one-slot Recovery risk budget, with a separate mark-dislocation signal and exit."""
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

from RecoveryOnly import RecoveryOnly
from basis import frame_for, still_dislocated
from h04_priority_four.legacy import recovery_math


class BasisOnly(RecoveryOnly):
    def bot_start(self, **kwargs):
        super().bot_start(**kwargs)
        self.rule = json.loads(Path(self.config['basis_selection']).read_bytes())
        values = asdict(self.recovery_p)
        values.update(family='mark_dislocation', direction_overrides=None, stop_atr=2., target_atr=2.,
                      hold_hours=self.rule['hours'])
        self.recovery_p = SimpleNamespace(**values)
        self.recovery_math = SimpleNamespace(parameters_for_tier=recovery_math.parameters_for_tier,
                                             entry_plan=self._basis_plan, advance_stop=recovery_math.advance_stop)
        self.data_root = Path(self.config['datadir'])/'futures'

    def _basis_plan(self, row, rate, side, parameters):
        if row is None or not still_dislocated(rate,row.mark_close,side,self.rule['threshold']):
            return None
        return recovery_math.entry_plan(row,rate,side,parameters)

    def _recovery_features(self, pair):
        if pair not in self.recovery_frames:
            self.recovery_frames[pair] = frame_for(self.data_root,pair,self.rule['threshold'])
        return self.recovery_frames[pair]
