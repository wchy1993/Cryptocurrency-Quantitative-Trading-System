from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from continuation_rank import CandidateRanking, reorder

ARTIFACT = Path(__file__).resolve().parent / 'results' / 'continuation_rank.npz'


def event(pair, score, tag='bo_rebuild_continuation_long'):
    return dict(pair=pair, score=score, tag=tag, side='short' if tag.endswith('short') else 'long')


def test_same_sleeve_preserves_singletons_eligibility_and_native_fields():
    events = [
        event('A', 0.62),
        event('B', 0.58),
        event('C', 0.52),
        event('D', 0.7, 'bo_rebuild_impulse_short'),
    ]
    forecasts = {'A': 0.1, 'B': 0.4, 'C': 3.0, 'D': 4.0}
    updated, changes = reorder(events, forecasts, 0.1, 0.15)
    assert [(u['pair'], u['score']) for u in updated] == [('A', 0.58), ('B', 0.62), ('C', 0.52), ('D', 0.7)]
    assert events[0]['score'] == 0.62 and len(changes) == 1
    assert reorder(events[:1], forecasts, 0.1, 0.15)[1] == []
    assert reorder(events, {'A': 0.1}, 0.1, 0.15)[1] == []
    assert reorder(events, forecasts, 0.01, 0.15)[1] == []
    assert reorder(events + [event('E', 0.58)], forecasts, 0.1, 0.15)[1] == []


@pytest.mark.parametrize('denied,expected', [([], 'B'), (['B'], 'A'), (['A', 'B'], None)])
def test_native_denial_and_order_book_restoration(denied, expected):
    g = CandidateRanking(ARTIFACT)
    now = datetime(2026, 12, 2, 1, tzinfo=timezone.utc)
    stamp = int(now.timestamp())
    original = [event('A', 0.62), event('B', 0.58)]
    delegate = SimpleNamespace(_events={stamp: original})
    delegate.priority_target = lambda now: min(
        (e for e in delegate._events[stamp] if e['pair'] not in denied),
        key=lambda e: -e['score'],
        default=None,
    )
    g.forecasts[stamp] = {'A': 0.1, 'B': 0.5}
    g.bind(delegate)
    choice = delegate.priority_target(now)
    assert (choice['pair'] if choice else None) == expected
    if choice is not None:
        assert choice is original[0 if expected == 'A' else 1]
    assert delegate._events[stamp] is original


def test_observation_uses_the_closed_row_and_asof_weights():
    g = CandidateRanking(ARTIFACT)
    stamps = pd.to_datetime(['2024-08-31 22:00Z', '2024-08-31 23:00Z', '2025-01-01 00:00Z'])
    book = pd.DataFrame(
        dict(
            date=stamps,
            family=2,
            age=3000,
            entry_stop_distance=2.0,
            entry_score=0.64,
            strength_rank=0.7,
            eff12=0.3,
            path_efficiency=0.4,
            close_position=0.7,
            roc24=0.02,
            close=100.0,
            atr=1.5,
            slope4=0.4,
            volume_ratio=1.2,
            quote24=2e7,
        )
    )
    g.observe('A', book.iloc[:2])
    first = {k: dict(v) for k, v in g.forecasts.items()}
    assert list(first) == [int(pd.Timestamp('2024-09-01', tz='UTC').timestamp())]
    book.loc[2, 'atr'] = 0.05
    g.observe('A', book)
    assert all(g.forecasts[k] == v for k, v in first.items())
    for i in (1, 2):
        live = CandidateRanking(ARTIFACT)
        live.observe('A', book.iloc[[i]])
        key = int(stamps[i].timestamp()) + 3600
        assert np.isclose(live.forecasts[key]['A'], g.forecasts[key]['A'], atol=2e-6)


def test_training_proxy_charges_fees_and_funding_and_honors_a_gap():
    from fit_rank import proxy_trade

    prices = np.array([[100.0, 103.0, 99.0, 102.0], [95.0, 98.0, 94.0, 97.0], [99.0, 102.0, 99.0, 102.0]])
    time = np.array([0, 60, 120], dtype=np.int64)
    funding = (np.array([0, 60]), np.array([0.0, 0.1, 0.3]))
    got = proxy_trade(1, 100.0, 3.0, prices, 0.01, funding, time)
    assert got == pytest.approx((-5.0 - 0.0008 * 195.0 - 0.2) / (3.0 + 0.0008 * 197.0))
    stop_free = proxy_trade(-1, 100.0, 4.0, prices, 0.01, funding, time)
    assert stop_free == pytest.approx((-2.0 - 0.0008 * 202.0 + 0.2) / (4.0 + 0.0008 * 204.0))


def test_exchange_aggregation_uses_first_traded_minute_and_carries_empty_interval():
    from fresh_data import aggregate

    dates = pd.date_range('2026-12-01', periods=6, freq='min', tz='UTC')
    minutes = pd.DataFrame(
        {
            'date': dates,
            'open': [100.0, 110.0, 109.0, 114.0, 114.0, 114.0],
            'high': [100.0, 113.0, 116.0, 114.0, 114.0, 114.0],
            'low': [100.0, 108.0, 107.0, 114.0, 114.0, 114.0],
            'close': [100.0, 109.0, 114.0, 114.0, 114.0, 114.0],
            'volume': [0.0, 3.0, 2.0, 0.0, 0.0, 0.0],
        }
    )
    bars = aggregate(minutes, '3min')
    np.testing.assert_array_equal(
        bars[['open', 'high', 'low', 'close', 'volume']],
        [[110.0, 116.0, 107.0, 114.0, 5.0], [114.0, 114.0, 114.0, 114.0, 0.0]],
    )
