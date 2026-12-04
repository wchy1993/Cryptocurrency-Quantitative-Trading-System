"""Offer only the release's raw short-rotation entries to a separate wallet."""
from RotationAuditResearch import RotationAuditResearch


class RotationStandaloneResearch(RotationAuditResearch):
    def populate_entry_trend(self, dataframe, metadata):
        pair = metadata['pair']
        self._cs08_inputs.pop(pair, None)
        self._ensure_rotation_history()
        signals = self.rotation.populate_entry_trend(dataframe, metadata)
        stem = pair.replace('/', '_').replace(':', '_')
        signals[['date','enter_long','enter_short','enter_tag']].reset_index(drop=True).to_feather(
            self.study_output / 'signals' / (stem + '.feather'))
        return signals

    def priority_target(self, current_time):
        # Other sleeves cannot claim or displace the standalone position.
        return None
