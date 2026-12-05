"""Long-only two-stage floor; reuse the original closed-hour stop and state chain."""
from dataclasses import replace
from .QualityRotationRuntime import QualityRotationRuntime


class TwoStageRotationRuntime(QualityRotationRuntime):
    def _stop(self, trade, current_time):
        if trade.is_short:
            return super()._stop(trade, current_time)
        original = self.p
        # At1.5ATR protect only the existing0.1ATR net buffer; begin retaining
        #25% only at the original2.5ATR long activation threshold.
        self.p = replace(original, long_floor_activation_atr=1.5, floor_retention_atr=2.5)
        try:
            return super()._stop(trade, current_time)
        finally:
            self.p = original
