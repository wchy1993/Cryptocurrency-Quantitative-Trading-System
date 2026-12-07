"""Allow only idle entries, while letting trades that already filled finish normally."""
from BasisOnly import BasisOnly
from DualOnly import DualOnly
from ProtectedContinuation import ProtectedContinuation
from RecoveryOnly import RecoveryOnly


class EntryAdmission:
    def __init__(self, clock):
        self.allowed = clock.allowed

    @staticmethod
    def positions_before(timestamp):
        # RecoveryOnly.custom_exit consults this separate hook for mandatory handoffs.
        return 0


class NoForcedHandoff:
    def bot_start(self, **kwargs):
        super().bot_start(**kwargs)
        self.quiet_clock = EntryAdmission(self.quiet_clock)


class IdleEntryOld(NoForcedHandoff, RecoveryOnly):
    pass


class IdleEntryBasis(NoForcedHandoff, BasisOnly):
    pass


class IdleEntryDual(NoForcedHandoff, DualOnly):
    pass


class IdleEntryProtected(NoForcedHandoff, ProtectedContinuation):
    pass
