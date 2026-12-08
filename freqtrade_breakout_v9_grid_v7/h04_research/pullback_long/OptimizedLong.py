from DelayedBasis import DelayedQuote
from LongOnly import LongOnly
from pullback_policy import PullbackPolicyMixin


class OptimizedLong(PullbackPolicyMixin, LongOnly):
    """Use the same policy mixin and the same original risk callbacks as the live adapter."""


class DelayedOptimizedLong(DelayedQuote, OptimizedLong):
    pass
