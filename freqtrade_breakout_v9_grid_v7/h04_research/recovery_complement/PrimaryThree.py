"""Independent shadow of the three priority strategies, with Recovery entries disabled."""
from HalfModelPortfolio import HalfModelPortfolio


class PrimaryThree(HalfModelPortfolio):
    def bot_start(self, **kwargs):
        super().bot_start(**kwargs)
        self.config['recovery_enabled'] = False
