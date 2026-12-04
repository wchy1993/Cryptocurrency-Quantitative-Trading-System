"""Opt-in native H04 portfolio with the same frozen continuation ranking."""

import hashlib
import json
from pathlib import Path
import sys

RANKING = Path(__file__).resolve().parents[1]
PROJECT = RANKING.parents[1]
for directory in (PROJECT, PROJECT / 'user_data' / 'strategies'):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from h04_priority_four.adapter import H04LiveAdapter
from h04_research.ranking.continuation_rank import CandidateRanking


class H04ContinuationRankingFreqtrade(H04LiveAdapter):
    def __init__(self, config):
        weights = RANKING / 'results' / 'continuation_rank.npz'
        fit = json.loads((RANKING / 'results' / 'fit.json').read_bytes())
        if (
            hashlib.sha256(weights.read_bytes()).hexdigest() != fit['weights_sha256']
            or hashlib.sha256((RANKING / 'continuation_rank.py').read_bytes()).hexdigest()
            != fit['inference_source']
        ):
            raise ValueError('Continuation rank artifact or inference source changed')
        super().__init__(config)
        self._continuation_ranking = CandidateRanking(weights)
        self._continuation_ranking.bind(self._cs08)

    def populate_indicators(self, dataframe, metadata):
        parent = super().populate_indicators(dataframe, metadata)
        pair = metadata['pair']
        self._continuation_ranking.observe(pair, self._cs08_inputs[pair].tail(1))
        return parent
