"""Frozen selected rotation, short-only before signal/candidate construction."""
from .RotationUpgradeResearchFreqtrade import RotationUpgradeResearchFreqtrade


class ShortRotationResearchFreqtrade(RotationUpgradeResearchFreqtrade):
    def bot_start(self, **kwargs):
        super().bot_start(**kwargs)
        original = self.rotation.refresh
        def refresh(frames, **opts):
            original(frames, **opts)
            self.rotation.signals['entry_long'][:] = False
            if self.config['study_mode'] == 'long':
                self.rotation.signals['entry_short'][:] = False
        self.rotation.refresh = refresh

    def populate_entry_trend(self, dataframe, metadata):
        frame = dataframe.copy()
        if self.config['study_mode'] == 'long':
            for column in ('bo_entry','bo_entry_long','bo_entry_short'):
                if column in frame:
                    frame[column] = 0
        return super().populate_entry_trend(frame, metadata)

    def _ranked_candidates(self, component, current_time):
        if component == 'breakout' and self.config['study_mode'] == 'long':
            return []
        return super()._ranked_candidates(component, current_time)
