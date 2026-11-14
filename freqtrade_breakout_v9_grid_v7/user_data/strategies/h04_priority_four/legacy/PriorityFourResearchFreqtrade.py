from .breakout_priority import BreakoutPriorityMixin
from .breakout_dynamic import DynamicBreakoutMixin
from .FourthOptimizedResearchFreqtrade import FourthOptimizedResearchFreqtrade


class PriorityFourResearchFreqtrade(DynamicBreakoutMixin, BreakoutPriorityMixin, FourthOptimizedResearchFreqtrade):
    """Only the isolated backtest adapter implements close-confirm-reopen execution."""
    pass
