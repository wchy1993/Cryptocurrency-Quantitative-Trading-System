"""Opt-in native H04 variant, resolved only via this strategy directory."""
import hashlib
import json
from pathlib import Path
import sys

RESEARCH = Path(__file__).resolve().parents[1]
STRATEGIES = RESEARCH.parent/'user_data'/'strategies'
for directory in (RESEARCH.parent, STRATEGIES):
    if str(directory) not in sys.path:
        sys.path.insert(0,str(directory))

from h04_priority_four.adapter import H04LiveAdapter
from h04_research.model import EntryGate


class H04DeepAssistFreqtrade(H04LiveAdapter):
    def __init__(self, config):
        directory = RESEARCH/'results'
        weights = directory/'h04_tcn.npz'
        report = json.loads((directory/'training.json').read_bytes())
        if hashlib.sha256(weights.read_bytes()).hexdigest()!=report['artifact_sha256']:
            raise ValueError('H04 model checksum differs from the calibrated artifact')
        self._entry_gate = EntryGate(weights)
        super().__init__(config)

    def populate_indicators(self, dataframe, metadata):
        parent = super().populate_indicators(dataframe,metadata)
        pair = metadata['pair']
        self._cs08_inputs[pair] = self._entry_gate.apply_published(self._cs08._batch[pair], self._cs08_inputs[pair])
        return parent
