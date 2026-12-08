from DelayedBasis import DelayedQuote
from LongOnly import LongOnly


class DelayedLong(DelayedQuote, LongOnly):
    """Observe the same signal and match against the first quote sixty seconds later."""
