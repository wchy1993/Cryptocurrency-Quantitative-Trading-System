"""Look up the first actual tradable quote one minute after the signal."""
from BasisOnly import BasisOnly
from QuarterOnly import QuarterOnly


class DelayedQuote:
    def _entry_signal_clock(self, current_time):
        seconds = int(current_time.timestamp())
        period = 900 if self.timeframe == '15m' else 3600
        return seconds - 60 if seconds % period == 60 else None

    def _candidate_reference_rate(self, pair, current_time, requested_pair, current_rate, frame, current):
        if pair == requested_pair:
            return float(current_rate)
        times, bars = self.minutes.arrays(pair)
        now = int(current_time.timestamp())
        i = times.searchsorted(now)
        return float(bars[i, 0]) if i < len(times) and times[i] == now else float('nan')


class DelayedBasis(DelayedQuote, BasisOnly):
    pass


class DelayedQuarter(DelayedQuote, QuarterOnly):
    pass
