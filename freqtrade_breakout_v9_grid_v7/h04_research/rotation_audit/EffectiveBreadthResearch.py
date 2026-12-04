"""Research-only matching change to the second short market-breadth gate."""
from unittest.mock import patch

import numpy as np
import pandas as pd

from h04_priority_four.legacy import QualityRotationPolicy as release
from RotationAuditResearch import RotationAuditResearch

PUBLISHED_TARGETS = release.entry_targets


def short_targets(book, params, minimum):
    targets = PUBLISHED_TARGETS(book, params)
    prices = np.log(pd.DataFrame(book['close']))
    path = prices.diff().abs().rolling(72, min_periods=72).sum().clip(lower=1e-10)
    down_efficiency = -(prices.diff(72) / path).to_numpy()
    breadth = 1 - pd.Series(book['breadth']).rolling(24, min_periods=24).mean().to_numpy()[:, None]
    efficient = down_efficiency >= params.runner_efficiency

    def target_at(level):
        return np.where(efficient & (breadth >= level), params.runner_profit_atr, params.profit_atr)

    # Prove that the experiment reproduces the released second gate at 65%.
    np.testing.assert_array_equal(targets['target_atr_short'], target_at(0.65))
    targets['target_atr_short'] = target_at(minimum)
    return targets


class EffectiveBreadthResearch(RotationAuditResearch):
    def bot_start(self, **kwargs):
        super().bot_start(**kwargs)
        refresh = self.rotation.refresh

        def apply_threshold(frames, **options):
            def targets(book, params):
                return short_targets(book, params, self.rotation.p.breadth)

            with patch.object(release, 'entry_targets', targets):
                return refresh(frames, **options)

        self.rotation.refresh = apply_threshold
