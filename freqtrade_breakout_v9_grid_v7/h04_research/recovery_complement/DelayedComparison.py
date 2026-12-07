"""Use the same one-minute delayed entry for incumbent and ranked two-signal competitor."""
from DelayedBasis import DelayedQuote
from DualOnly import DualOnly
from RecoveryOnly import RecoveryOnly


class DelayedOld(DelayedQuote, RecoveryOnly):
    pass


class DelayedDual(DelayedQuote, DualOnly):
    pass
