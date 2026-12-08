from DelayedBasis import DelayedQuote
from LongOnly import LongOnly
from pullback_refinement import PullbackRefinementMixin


class RefinedLong(PullbackRefinementMixin, LongOnly):
    pass


class DelayedRefinedLong(DelayedQuote, RefinedLong):
    pass
