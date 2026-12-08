"""Research-only universe portability check, using the same hourly signals and native callbacks."""
from OptimizedLong import OptimizedLong


class CohortLong(OptimizedLong):
    def __init__(self, config):
        # The release constructor checks the order of its fixed 50. Initialize its
        # economics, then supply the research universe BEFORE loading any history,
        # calculating ranks, sizing trades, or publishing signals.
        from inputs import REFERENCE
        requested = config['exchange']
        boot = dict(config, exchange={**requested, 'pair_whitelist': list(REFERENCE)})
        super().__init__(boot)
        self.config['exchange'] = requested
        self._cs08.config['exchange'] = requested

