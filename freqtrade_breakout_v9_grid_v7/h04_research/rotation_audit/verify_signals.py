"""Rebuild the published rotation signals and verify the effective threshold and timing."""
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
from freqtrade.data.history import load_pair_history
from freqtrade.enums import CandleType

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'ranking'), str(HERE.parent)]
from prepare import STORE, PACKAGE, read_json, save_json
from h04_priority_four.legacy import QualityRotationPolicy as release
from h04_priority_four.legacy.QualityRotationRuntime import build_rotation_book
from EffectiveBreadthResearch import short_targets


def short_signals(book, parameters, align_runner=False):
    if align_runner:
        def targets(raw, current):
            return short_targets(raw, current, parameters.breadth)
        with patch.object(release, 'entry_targets', targets):
            all_signals = release.policy(book, parameters)
    else:
        all_signals = release.policy(book, parameters)
    return {k:all_signals[k] for k in ('entry_short','score_short','target_atr_short','regime_exit_short','rank_exit_short')}


def equal_at_entry(left, right):
    np.testing.assert_array_equal(left['entry_short'], right['entry_short'])
    mask = left['entry_short']
    np.testing.assert_array_equal(left['score_short'][mask], right['score_short'][mask])
    np.testing.assert_array_equal(left['target_atr_short'][mask], right['target_atr_short'][mask])
    for label in ('regime_exit_short', 'rank_exit_short'):
        np.testing.assert_array_equal(left[label], right[label])


def main():
    base = STORE / 'runs' / 'baseline'
    cfg = read_json(base / 'config.json')
    parameters = release.Parameters(**read_json(PACKAGE / 'legacy' / 'quality_rotation_p2_extension25.json'))
    pairs = sorted(cfg['exchange']['pair_whitelist'])
    frames = {pair: load_pair_history(pair=pair, timeframe='1h', datadir=STORE/'data',
                                      data_format='feather', candle_type=CandleType.FUTURES) for pair in pairs}
    book = build_rotation_book(frames, pairs, start=cfg.get('rotation_history_start'))
    native = short_signals(book, parameters)
    available = pd.to_datetime(book['times'] + 3600, unit='s', utc=True)
    in_range = (available >= pd.Timestamp('2023-12-01',tz='UTC')) & (available < pd.Timestamp('2026-12-01',tz='UTC'))
    rebalance = in_range & (available.hour % parameters.rebalance_hours == 0)

    def count(signals):
        return int(signals['entry_short'][rebalance].sum())

    count_by_level = {'native_65': count(native)}
    loose = replace(parameters, breadth=.60)
    nominal = short_signals(book, loose)
    equal_at_entry(native, nominal)
    count_by_level['nominal_60'] = count(nominal)
    del nominal
    count_by_level['effective_60'] = count(short_signals(book, loose, align_runner=True))
    tight = replace(parameters, breadth=.70)
    nominal = short_signals(book, tight)
    equal_at_entry(nominal, short_signals(book, tight, align_runner=True))
    count_by_level['effective_70'] = count(nominal)
    del nominal

    trades = pd.read_parquet(base / 'trades.parquet')
    rotation = trades[trades.enter_tag.str.startswith('quality_rotation')]
    for trade in rotation.itertuples():
        i = available.get_loc(trade.open_date)
        j = pairs.index(trade.pair)
        if not (rebalance[i] and native['entry_short'][i,j] and
                f"quality_rotation_q{native['score_short'][i,j]:.8f}" == trade.enter_tag):
            raise ValueError(f'Published closed-hour signal differs from its fill at {trade.open_date}')

    checks = []
    for date in ('2024-09-01', '2025-09-01', '2026-11-15'):
        cutoff = pd.Timestamp(date, tz='UTC')
        truncated = {pair:f[f.date + pd.Timedelta(hours=1) <= cutoff] for pair,f in frames.items()}
        book_cut = build_rotation_book(truncated, pairs, start=pd.Timestamp(book['times'][0], unit='s',tz='UTC'),
                                       end=cutoff-pd.Timedelta(hours=1))
        partial = short_signals(book_cut, parameters)
        length = len(book_cut['times'])
        np.testing.assert_array_equal(book_cut['times'],book['times'][:length])
        for key in partial:
            if key == 'score_short':
                np.testing.assert_allclose(partial[key],native[key][:length],rtol=1e-10,atol=1e-12,equal_nan=True)
            else:
                np.testing.assert_array_equal(partial[key],native[key][:length])
        checks.append(dict(cutoff=str(cutoff), hour_rows=length, contracts=len(pairs)))
        del partial, book_cut, truncated
    evidence = dict(candidates_before_portfolio=count_by_level, verified_original_entries=len(rotation),
                    nominal60_equals65=True, nominal70_equals_effective70_at_entry=True, prefix_checks=checks)
    save_json(HERE/'results'/'signals.json',evidence)
    print(evidence,flush=True)


if __name__ == '__main__':
    main()
