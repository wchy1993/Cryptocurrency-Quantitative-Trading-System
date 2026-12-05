"""H04 in its published solo or four-sleeve mode, with optional candidate ranking."""
from pathlib import Path

from replay import HistoricalPortfolio
from mapped_minutes import MappedMinutes


class H04RankingResearch(HistoricalPortfolio):
    def __init__(self, config):
        super().__init__(config)
        self.comparison_mode = config['comparison_mode']
        self.minutes = MappedMinutes(Path(config['h04_minute_cache']))
        self._cs08._minutes = self.minutes
        self.ranking = None
        if config.get('h04_rank_path'):
            from continuation_rank import CandidateRanking
            self.ranking = CandidateRanking(Path(config['h04_rank_path']))
            self.ranking.bind(self._cs08)

    def populate_indicators(self, dataframe, metadata):
        result = super().populate_indicators(dataframe, metadata)
        if self.ranking:
            pair = metadata['pair']
            self.ranking.observe(pair, self._cs08_inputs[pair])
        return result
