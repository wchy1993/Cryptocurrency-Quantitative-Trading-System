from types import SimpleNamespace

import numpy as np
import pandas as pd

from portfolio_minute import minute_equity


def test_overlapping_long_and_short_include_partial_exit_and_same_minute_roundtrip():
    start = pd.Timestamp('2023-12-01T00:00:00Z')
    times = int(start.timestamp()) + 60 * np.arange(4)

    def order(minute, side, amount, price, entry):
        return dict(order_filled_timestamp=times[minute] * 1000, ft_order_side=side,
                    amount=amount, safe_price=price, ft_is_entry=entry)

    def trade(pair, orders, funding, pnl):
        return dict(pair=pair, orders=orders, fee_open=.01, fee_close=.01,
                    funding_fees=funding, profit_abs=pnl, open_date=start)

    ledger = pd.DataFrame([
        trade('long', [order(0, 'buy', 2, 10, True), order(1, 'sell', 1, 13, False),
                       order(3, 'sell', 1, 12, False)], -.10, 4.45),
        trade('short', [order(1, 'sell', 1, 20, True), order(2, 'buy', 1, 18, False)], .05, 1.67),
        trade('roundtrip', [order(2, 'buy', 1, 5, True), order(2, 'sell', 1, 5, False)], 0., -.10),
    ])
    closes = {'long': [11., 12., 8., 12.], 'short': [20., 19., 18., 18.]}
    tape = SimpleNamespace(arrays=lambda pair: (times, np.column_stack([closes[pair]] * 4)))
    funding = {'long': (times[[1]], np.array([.10])), 'short': (times[[1, 2]], np.array([.05, .35]))}
    curve, adjustment = minute_equity(ledger, start, start + pd.Timedelta(minutes=4), 1000., tape, funding.__getitem__)
    np.testing.assert_allclose(curve, [1000., 1001.80, 1005.42, 1002.14, 1006.02])
    assert adjustment < 1e-12
