"""Clock built exclusively from the priority account's already observed position changes."""
import numpy as np
import pandas as pd


class QuietClock:
    def __init__(self, events):
        events = events.sort_index()
        self.times = events.index.as_unit('s').asi8
        self.open = (events.entries - events.exits).cumsum().to_numpy()
        self.entries = events.index[events.entries.gt(0)].as_unit('s').asi8
        if self.open.min() < 0 or self.open[-1] != 0:
            raise ValueError('Unsettled priority shadow')

    def positions_before(self, times):
        i = self.times.searchsorted(times, side='left') - 1
        return np.where(i < 0, 0, self.open[np.maximum(i, 0)])

    def allowed(self, times):
        latest = self.entries.searchsorted(times, side='left') - 1
        return (self.positions_before(times) == 0) & ((latest < 0) | (times - self.entries[np.maximum(latest, 0)] >= 6 * 3600))


def event_tape(trades):
    entries = trades.open_date.value_counts().rename('entries')
    exits = trades.close_date.value_counts().rename('exits')
    return pd.concat([entries, exits], axis=1).fillna(0).astype(int).sort_index()
