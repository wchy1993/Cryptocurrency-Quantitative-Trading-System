"""The released shared account with one controlled research parameter."""
from dataclasses import replace

from H04FreshRankingResearch import DecemberStructural
from H04RankingResearch import H04RankingResearch


class RotationAuditResearch(H04RankingResearch):
    def __init__(self, config):
        super().__init__(config)
        if config.get('h04_features'):
            self._cs08 = DecemberStructural(dict(config), self.minutes)

    def bot_start(self, **kwargs):
        super().bot_start(**kwargs)
        if self.rotation.book is not None or self.rotation.p.breadth != 0.65:
            raise ValueError('Unexpected native rotation initialization')
        self.rotation.p = replace(self.rotation.p, breadth=self.config['audit_breadth'])
