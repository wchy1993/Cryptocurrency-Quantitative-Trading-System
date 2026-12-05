"""Causal H04 entry features and portable NumPy inference for a trained temporal CNN."""
import json

import numpy as np
import pandas as pd

HOURS = 24
SEQUENCE = ('bar_return','roc4','roc24','close_location','last30_return','path_efficiency',
            'eff12','breadth','btc_roc4','strength_rank','log_atr_pct','log_compression',
            'log_volume_ratio','log_quote_volume')
DIRECTIONAL = 10
STATIC = ('side','continuation','score','stop_atr','trend_4h','market_slow')
SCHEMA = 'h04-entry-tcn-1'


def panel(book):
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.column_stack((np.log(book.close/book.open), book.roc4, book.roc24,
                book.close_position-.5, book.last30_return, book.path_efficiency, book.eff12,
                book.breadth-.5, book.btc_roc4, book.strength_rank-.5, np.log(book.atr/book.close),
                np.log(book.atr/book.atr_slow), np.log1p(book.volume_ratio), np.log1p(book.quote24/1e6)
                )).astype('float32')


def windows(book, positions, families):
    positions = np.asarray(positions, dtype=int)
    side = np.sign(families).astype('float32')
    offsets = positions[:, None] + np.arange(1-HOURS, 1)
    safe = np.maximum(offsets, 0)
    x = panel(book)[safe]
    x[:, :, :DIRECTIONAL] *= side[:, None, None]
    stamps = pd.DatetimeIndex(book.date).as_unit('s').asi8
    valid = ((offsets[:, 0] >= 0) & (np.diff(stamps[safe], axis=1) == 3600).all(axis=1)
             & np.isfinite(x).all(axis=(1, 2)))
    return x, valid


def examples(book, positions):
    rows = book.iloc[positions]
    family = rows.family.to_numpy()
    side = np.sign(family)
    x, valid = windows(book, positions, family)
    context = np.column_stack((side, np.abs(family)==2, rows.entry_score, rows.entry_stop_distance/rows.atr,
                               side*rows.slope4, side*(rows.slow_breadth-.5))).astype('float32')
    return x, context, valid & np.isfinite(context).all(axis=1)


def eligible(book):
    return (book.family.isin([-2,-1,1,2]) & book.age.ge(1440) & np.isfinite(book.entry_score)
            & np.isfinite(book.entry_stop_distance) & book.entry_stop_distance.gt(0)).to_numpy()


def normalize(values, center, scale):
    return np.clip((values-center)/scale, -6., 6.).astype('float32')


def conv(x, weights, bias, dilation):
    width = x.shape[1] - dilation*(weights.shape[2]-1)
    y = np.broadcast_to(bias, (len(x),width,len(bias))).copy()
    for i in range(weights.shape[2]):
        start = i*dilation
        y += x[:,start:start+width] @ weights[:,:,i].T
    return np.maximum(y,0.)


def numpy_outputs(a, raw_sequence, raw_context):
    x = normalize(raw_sequence, a['sequence_center'], a['sequence_scale'])
    s = normalize(raw_context, a['static_center'], a['static_scale'])
    h = conv(x, a['first.weight'], a['first.bias'], 1)
    h = conv(h, a['second.weight'], a['second.bias'], 2)
    features = np.concatenate([h[:,-1], h.mean(axis=1), s], axis=1)
    hidden = np.maximum(features @ a['hidden.weight'].T + a['hidden.bias'], 0.)
    return hidden @ a['output.weight'].T + a['output.bias']


class EntryGate:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as artifact:
            self.meta = json.loads(str(artifact['metadata'].item()))
            self.arrays = {k:artifact[k] for k in artifact.files if k!='metadata'}
        if (self.meta['schema'] != SCHEMA or self.meta['sequence'] != list(SEQUENCE)
                or self.meta['static'] != list(STATIC) or self.meta['hours'] != HOURS
                or self.meta['scope'] not in ('all','continuation')):
            raise ValueError('Incompatible H04 decision model')
        self.active = pd.Timestamp(self.meta['active_from'])
        self.threshold = float(self.meta['threshold'])

    def outputs(self, raw_sequence, raw_context):
        return numpy_outputs(self.arrays, raw_sequence, raw_context)

    def decisions(self, book):
        clock = pd.DatetimeIndex(book.date) + pd.Timedelta(hours=1)
        mask = eligible(book) & (clock >= self.active)
        if self.meta['scope'] == 'continuation':
            mask &= book.family.abs().eq(2).to_numpy()
        positions = np.flatnonzero(mask)
        x, s, valid = examples(book, positions)
        score = np.full(len(positions), np.nan)
        if valid.any():
            score[valid] = joint_score(self.outputs(x[valid], s[valid]))
        return positions, score

    def apply(self, book, pair):
        positions, scores = self.decisions(book)
        # Missing input keeps the frozen decision. Ambiguous rows cannot trigger a veto.
        veto = positions[scores < self.threshold]
        if len(veto):
            book = book.copy()
            book.iloc[veto, book.columns.get_loc('family')] = 0
        return book

    def apply_published(self, book, published):
        """Use the full closed prefix even when the native provider publishes a short overlap."""
        if published.empty or not eligible(published).any():
            return published
        dates = pd.DatetimeIndex(book.date)
        requested = pd.DatetimeIndex(published.date)
        start = max(0, int(dates.searchsorted(requested.min()))-HOURS+1)
        end = int(dates.searchsorted(requested.max(),side='right'))
        window = book.iloc[start:end]
        pos, scores = self.decisions(window)
        rejected = requested.isin(pd.DatetimeIndex(window.date.iloc[pos[scores < self.threshold]]))
        if rejected.any():
            published = published.copy()
            published.loc[rejected,'family'] = 0
        return published


def joint_score(output):
    probability = 1/(1+np.exp(-np.clip(output[:,0],-40,40)))
    return .6*(2*probability-1) + .4*np.tanh(output[:,1])
