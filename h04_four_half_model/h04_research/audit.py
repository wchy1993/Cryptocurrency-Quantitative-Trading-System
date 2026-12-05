"""Reconcile native fills and compute three-year portfolio and yearly metrics."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from prepare import STORE, digest, read_json, save_json


def sleeve(tag):
    for prefix, name in (("bo_v9_", "H04 breakout"), ("bo_rebuild_", "H04 structural"),
                         ("grid_box_", "Pullback V2"), ("quality_rotation", "Short rotation"),
                         ("recovery_", "Recovery")):
        if str(tag).startswith(prefix):
            return name
    raise ValueError(f"Unrecognized portfolio entry tag {tag!r}")


def hourly_equity(trades, start, end, initial, candle_directory=None):
    # Futures are valued as cumulative signed positions plus the opposite cash
    # flows. This includes additions, partial exits and fees on their fill dates.
    candle_directory = STORE/"data"/"futures" if candle_directory is None else Path(candle_directory)
    hours = pd.date_range(start, end, freq="h")
    ticks = hours.as_unit("ms").asi8
    flow = np.zeros(len(hours))
    stocks = np.zeros(len(hours))
    max_ledger_error = 0.
    for pair, group in trades.groupby("pair"):
        quantities = np.zeros(len(hours))
        open_count = np.zeros(len(hours), dtype=int)
        for trade in group.itertuples():
            net = 0.
            open_count[ticks.searchsorted(trade.open_timestamp)] += 1
            open_count[ticks.searchsorted(trade.close_timestamp)] -= 1
            for order in trade.orders:
                i = int(ticks.searchsorted(order["order_filled_timestamp"]))
                if i == len(hours):
                    raise ValueError("Fill after the research boundary")
                sign = 1 if order["ft_order_side"] == "buy" else -1
                amount = order["amount"]
                gross = order["safe_price"] * amount
                fee = trade.fee_open if order["ft_is_entry"] else trade.fee_close
                cash = -sign*gross - fee*gross
                quantities[i] += sign*amount
                flow[i] += cash
                net += cash
            funding = float(trade.funding_fees)
            flow[ticks.searchsorted(trade.close_timestamp)] += funding
            err = abs(net + funding - trade.profit_abs)
            max_ledger_error = max(max_ledger_error, err)
            if not np.isclose(net + funding, trade.profit_abs, atol=.012, rtol=1e-7):
                raise ValueError(f"Unreconciled order flow for {pair} at {trade.open_date} ({err})")
        holding = np.cumsum(quantities)
        tolerance = max(1e-9, 1e-12*np.abs(quantities).sum())
        flat = np.cumsum(open_count)==0
        if not flat[-1] or np.any(np.abs(holding[flat]) > tolerance):
            raise ValueError(f"Unsettled position for {pair}")
        holding[flat] = 0
        stem = pair.replace("/", "_").replace(":", "_")
        market = pd.read_feather(candle_directory/f"{stem}-1h-futures.feather", columns=["date","close"])
        prices = pd.Series(market.close.to_numpy(), index=market.date+pd.Timedelta(hours=1)).reindex(hours)
        if prices[holding != 0].isna().any():
            raise ValueError(f"Missing hourly valuation for open {pair}")
        stocks += holding * prices.fillna(0.).to_numpy()
    return pd.Series(initial + np.cumsum(flow) + stocks, index=hours), max_ledger_error


def period_metrics(trades, equity, start, end):
    # Underlying native trade accounting: a win is a strictly positive, closed,
    # after-fee/after-funding trade. Flat trades remain in the denominator.
    closed = trades.loc[trades.close_date.ge(start) & trades.close_date.lt(end)]
    pnl = closed.profit_abs
    curve = equity.loc[start:end]
    positive = float(pnl[pnl > 0].sum())
    negative = float(-pnl[pnl < 0].sum())
    return dict(start=str(start), end_exclusive=str(end), initial_equity=float(curve.iloc[0]),
                end_equity=float(curve.iloc[-1]), return_pct=float(100*(curve.iloc[-1]/curve.iloc[0]-1)),
                trades=len(closed), wins=int((pnl>0).sum()),
                win_rate_pct=float((pnl>0).mean()*100) if len(pnl) else None,
                profit_factor=positive/negative if negative else None,
                hourly_drawdown_pct=float(100*(1-curve/curve.cummax()).max()))


def audit(directory):
    summary = read_json(directory/"summary.json")
    if digest(directory/"trades.parquet") != summary["trades_sha256"]:
        raise ValueError("Trade file differs from its frozen summary")
    start, end = (pd.to_datetime(x, format="%Y%m%d", utc=True) for x in summary["timerange"].split("-"))
    trades = pd.read_parquet(directory/"trades.parquet")
    if not (trades.fee_open.eq(.0008).all() and trades.fee_close.eq(.0008).all()):
        raise ValueError("Fee drift")
    trades["sleeve"] = trades.enter_tag.map(sleeve)
    # Event times are available to minute precision. Simultaneous completed
    # handoffs are netted at that instant.
    for group, cap in (("all",4),("H04",1),("Pullback V2",2),("Short rotation",1),("Recovery",1)):
        selected = trades if group=="all" else trades[trades.sleeve.str.startswith(group)]
        entries = pd.Series(1, index=selected.open_date, dtype=int)
        exits = pd.Series(-1, index=selected.close_date, dtype=int)
        count = pd.concat([entries, exits]).groupby(level=0).sum().sort_index().cumsum()
        if len(count) and (count.min()<0 or count.max()>cap or count.iloc[-1]!=0):
            raise ValueError(f"{group} position limit violated")
    equity, max_error = hourly_equity(trades, start, end, summary["initial"])
    if not np.isclose(equity.iloc[-1],summary["final"],rtol=1e-8,atol=.02):
        raise ValueError("Hourly valuation differs from native final wallet")
    equity.rename("equity").rename_axis("hour_utc").to_frame().to_parquet(directory/"hourly_equity.parquet")
    cuts = [start, *[t for t in pd.date_range(start, end, freq="YS") if start<t<end], end]
    report = dict(full=period_metrics(trades, equity, start, end),
                  by_year=[period_metrics(trades,equity,a,b) for a,b in zip(cuts,cuts[1:])],
                  sleeves={s:dict(trades=len(g),wins=int(g.profit_abs.gt(0).sum()),net_usdt=float(g.profit_abs.sum()))
                           for s,g in trades.groupby("sleeve")},
                  max_single_trade_reconciliation_error_usdt=max_error,
                  valuation="Hourly futures closes; funding recognized at native trade close.")
    test = pd.Timestamp("2026-01-01",tz="UTC")
    if start<test<end:
        report["test"] = period_metrics(trades,equity,test,end)
    save_json(directory/"audit.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    print(audit(parser.parse_args().run_directory.resolve())["full"])
