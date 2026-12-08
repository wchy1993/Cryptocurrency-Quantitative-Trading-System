"""Two paper-only, single-sleeve adapters for prospective H04 comparison."""
from contextlib import nullcontext
import os
from unittest.mock import patch

from paper_runtime import live_adapter, windows_journal
from h04_accepted_floor import AcceptedFloorMixin

ReleaseAdapter = live_adapter()
from h04_priority_four import adapter


class WindowsPaperStructure(adapter.StructuralRuntime):
    def _save_journal(self):
        windows_journal(self.journal_path,self.journal)


class H04BreakoutControlPaper(ReleaseAdapter):
    def __init__(self, config):
        if config.get('dry_run') is not True or config.get('force_entry_enable'):
            raise ValueError('The H04 forward comparison uses dry-run accounts')
        runtime = patch.object(adapter,'StructuralRuntime',WindowsPaperStructure) if os.name=='nt' else nullcontext()
        with runtime:
            super().__init__(config)
        self.comparison_mode = 'cs08_solo_parity'

    def _save_probe_admissions(self):
        if os.name=='nt':
            return windows_journal(self.four_state_dir/'probe_admissions_r2.json',self._probe_durable)
        return super()._save_probe_admissions()

    def confirm_trade_entry(self, pair, order_type, amount, rate, time_in_force,
                            current_time, entry_tag, side, **kwargs):
        if not str(entry_tag or '').startswith('bo_'):
            return False
        return super().confirm_trade_entry(pair,order_type,amount,rate,time_in_force,
                                           current_time,entry_tag,side,**kwargs)


class H04BreakoutAcceptedPaper(AcceptedFloorMixin, H04BreakoutControlPaper):
    pass
