"""Mark concurrent futures positions at real minute closes, including partial fills."""
import numpy as np
import pandas as pd

from locations import PROJECT, read_json
from minute_risk import fixings


def minute_equity(trades, start, end, initial, tape, funding_for_pair):
    begin = int(start.timestamp())
    minutes = int((end - start).total_seconds() // 60)
    realized = np.zeros(minutes)
    open_value = np.zeros(minutes)
    max_funding_adjustment = 0.
    for trade in trades.itertuples():
        orders = sorted(trade.orders, key=lambda order: order['order_filled_timestamp'])
        stamps = np.array([order['order_filled_timestamp'] for order in orders], dtype=np.int64)
        if (stamps % 60_000).any():
            raise ValueError('Expected fills aligned to native one-minute bars')
        seconds = stamps // 1000
        first, last = seconds[0], seconds[-1]
        left, right = (seconds[[0, -1]] - begin) // 60
        if left < 0 or right >= minutes:
            raise ValueError('Fill outside the wallet window')
        fill_index = (seconds - first) // 60
        quantity = np.zeros(right - left + 1)
        cash = np.zeros_like(quantity)
        for index, order in zip(fill_index, orders, strict=True):
            signed = order['amount'] if order['ft_order_side'] == 'buy' else -order['amount']
            price = order['safe_price']
            fee = trade.fee_open if order['ft_is_entry'] else trade.fee_close
            quantity[index] += signed
            cash[index] -= price * (signed + order['amount'] * fee)
        quantity = quantity.cumsum()
        cash = cash.cumsum()
        if abs(quantity[-1]) > max(1e-8, 1e-10 * np.abs(quantity).max()):
            raise ValueError(f'Open quantity after final fill for {trade.pair}')
        if not np.isclose(cash[-1] + trade.funding_fees, trade.profit_abs, rtol=1e-8, atol=.012):
            raise ValueError(f'Minute cash flows disagree with the native trade for {trade.pair}')
        realized[right] += trade.profit_abs

        # The closing minute has already realized the fill price and the native funding total.
        # In prior minutes mark the remaining quantity after all fills in that bar.
        funding = np.zeros(right - left)
        if right > left:
            stamps, bars = tape.arrays(trade.pair)
            low, high = stamps.searchsorted([first, last])
            if not np.array_equal(stamps[low:high], np.arange(first, last, 60)):
                raise ValueError(f'Missing minute prices for open {trade.pair} at {trade.open_date}')
            fixing_times, fixing_values = funding_for_pair(trade.pair)
            a, b = fixing_times.searchsorted([first, last])
            indices = (fixing_times[a:b] - first) // 60
            np.add.at(funding, indices, -quantity[indices] * fixing_values[a:b])
            open_value[left:right] += cash[:-1] + quantity[:-1] * bars[low:high, 3] + funding.cumsum()
        max_funding_adjustment = max(max_funding_adjustment, abs(funding.sum() - trade.funding_fees))
    return np.r_[initial, initial + realized.cumsum() + open_value], float(max_funding_adjustment)


def portfolio_minute_risk(book, tape):
    folder = PROJECT / book['directory']
    ledger = pd.read_parquet(folder / 'trades.parquet')
    datadir = read_json(folder / 'config.json')['datadir']
    full = book['full']
    start, end = map(pd.Timestamp, (full['start'], full['end_exclusive']))
    equity, adjustment = minute_equity(ledger, start, end, full['initial_equity'], tape,
                                       lambda pair: fixings(datadir, pair))
    if not np.isfinite(equity).all() or not np.isclose(equity[-1], full['end_equity'], rtol=1e-10, atol=.02):
        raise ValueError('Minute equity does not reconcile to the full wallet')
    drawdown = 1 - equity / np.maximum.accumulate(equity)
    trough = int(drawdown.argmax())
    peak = int(equity[:trough + 1].argmax())
    return dict(drawdown_pct=100 * float(drawdown[trough]), peak=(start + pd.Timedelta(minutes=peak)).isoformat(),
                trough=(start + pd.Timedelta(minutes=trough)).isoformat(), peak_equity=float(equity[peak]),
                trough_equity=float(equity[trough]), max_funding_settlement_adjustment=adjustment)
