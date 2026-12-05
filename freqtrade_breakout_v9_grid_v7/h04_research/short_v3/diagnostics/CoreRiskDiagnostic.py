"""Research ablation: keep only frozen V2 entries under V3 sizing and leverage."""
from RegimeShortV3 import RegimeShortV3
from WeaknessRetestShort import WeaknessRetestShort


class CoreRiskDiagnostic(RegimeShortV3):
    populate_indicators = WeaknessRetestShort.populate_indicators

    def __init__(self,config):
        super().__init__(config)
        if not self.historical:
            raise ValueError('This component comparison requires backtesting')
