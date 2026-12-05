"""Compute short signals against a stable market reference observed at each closed hour."""
from dataclasses import replace

import numpy as np
from h04_priority_four.legacy.QualityRotationPolicy import policy
from h04_priority_four.legacy.QualityRotationRuntime import build_rotation_book
from h04_priority_four.legacy.rotation_upgrade_budget_math import consensus_arrays


def clears_reference(scores, reference_indices, slots):
    """Top-k against just the reference assets; ties use the sorted pair name."""
    observed = scores[:, reference_indices]
    order = np.argsort(-observed, axis=1, kind='stable')
    boundary = reference_indices[order[:, slots - 1]]
    cutoff = scores[np.arange(len(scores)), boundary][:, None]
    asset = np.arange(scores.shape[1])[None, :]
    return np.isfinite(scores) & ((scores > cutoff) | ((scores == cutoff) & (asset <= boundary[:, None])))


def reference_signals(frames, trading, reference, params, rebound=False, **window):
    if len(set(reference)) != len(reference) or len(reference) < max(10, params.slots):
        raise ValueError('The reference requires at least ten distinct markets')
    if params.exit_mode != 'structural' or params.rank_after_filters:
        raise ValueError('Reference ranking must be reviewed if release ranking or exits change')
    universe = sorted(set(trading) | set(reference))
    positions = {pair:j for j,pair in enumerate(universe)}
    ref = np.array(sorted(positions[p] for p in reference))
    trade = np.array([positions[p] for p in trading])
    book = build_rotation_book(frames, universe, **window)
    eligible = book['eligible'][:,ref]
    n = eligible.sum(axis=1)
    above = (book['close'][:,ref] > book['ema21'][:,ref]) & eligible
    book['breadth'] = np.where(n >= 10, above.sum(axis=1)/np.maximum(n,1), np.nan)

    # Preserve individual quality checks, targets and exits. Replace just the
    # pool-dependent rank cutoff and the shortlist used by consensus sizing.
    signals = policy(book, replace(params,entry_rank_limit=len(universe)))
    signals['entry_long'][:] = False
    signals['entry_short'] &= clears_reference(signals['score_short'],ref,params.slots)
    if rebound:
        majors = [positions[p] for p in ('BTC/USDT:USDT','ETH/USDT:USDT')]
        price, average = book['close'][:,majors], book['ema21'][:,majors]
        confirmed = np.isfinite(price).all(axis=1) & np.isfinite(average).all(axis=1)
        signals['entry_short'] &= (confirmed & ~(price > average).all(axis=1))[:,None]

    # Use the same signed 72-hour momentum and volatility as the frozen budget.
    consensus = consensus_arrays(book, signals, params.slots)['short']
    raw = consensus['signed_roc']/np.maximum(book['sigma48']*np.sqrt(72),1e-8)
    scores = np.where(np.isfinite(signals['score_short']) & np.isfinite(raw),raw,-np.inf)
    strong = clears_reference(scores,ref,params.slots) & (consensus['signed_roc'] > 0)
    weights = np.where(strong,1.,.5)[:,trade]
    def restrict(arrays):
        return {k:(v[:,trade] if v.ndim == 2 and v.shape[1] == len(universe) else v) for k,v in arrays.items()}
    return restrict(book), restrict(signals), {'short':{'weight':weights}}
