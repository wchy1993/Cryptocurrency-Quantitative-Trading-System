"""Run two comparable native Freqtrade portfolios against pinned public inputs."""
import argparse
from datetime import timedelta
import json
import logging
from pathlib import Path
import sys

import ccxt
import numpy as np
import pandas as pd
import requests
from freqtrade.commands.arguments import Arguments
from freqtrade.commands.optimize_commands import setup_optimize_configuration
from freqtrade.enums import RunMode
from freqtrade.optimize.backtesting import Backtesting
from freqtrade.persistence import LocalTrade
from freqtrade.resolvers import ExchangeResolver

from prepare import PACKAGE, ROOT, STORE, digest, read_json, save_json
from state_index import indexed_trade_state


def pinned_exchange(config):
    snapshot = STORE / "binance_contracts.json"
    if not snapshot.exists():
        response = requests.get("https://fapi.binance.com/fapi/v1/exchangeInfo", timeout=30)
        response.raise_for_status()
        client = ccxt.binance()
        markets = [client.parse_market(m) for m in response.json()["symbols"] if m.get("contractType") == "PERPETUAL"]
        pairs = config["exchange"]["pair_whitelist"]
        selected = {m["symbol"]:m for m in markets if m["symbol"] in pairs}
        if set(selected) != set(pairs):
            raise ValueError(f"Public contract metadata missing for {set(pairs) - set(selected)}")
        save_json(snapshot, selected)
    markets = read_json(snapshot)
    exchange = ExchangeResolver.load_exchange(config, validate=False, load_leverage_tiers=True)
    for api in (exchange._api, exchange._api_async):
        api.set_markets(list(markets.values()))
    exchange._markets = exchange._api.markets
    exchange.validate_config(config)
    return exchange


class DetailReplay(Backtesting):
    def _time_generator(self, start_date, end_date):
        for hour in super()._time_generator(start_date, end_date):
            if hour.day == 1 and hour.hour == 0:
                print(f"Replay {hour:%Y-%m-%d} closed={len(LocalTrade.bt_trades)}", flush=True)
            yield hour

    def _load_bt_data_detail(self):
        # Use actual raw minutes on demand; the normal history loader also fills
        # missing intervals. Keep native funding/mark loading and settlement.
        detail = self.timeframe_detail
        self.timeframe_detail = None
        try:
            super()._load_bt_data_detail()
        finally:
            self.timeframe_detail = detail
        self.detail_data = dict.fromkeys(self.pairlists.whitelist)

    def get_pair_precision(self, pair, current_time):
        return self.exchange.get_precision_price(pair), self.precision_mode_price

    def _time_pair_generator_det(self, current_time, pairs):
        # Native signals expire after 30 s. After minute zero only open trades
        # can change; Freqtrade processes those through its ordinary 1m loop.
        if not 0 < self.strategy.ignore_buying_expired_candle_after < 60:
            yield from super()._time_pair_generator_det(current_time, pairs)
            return
        for now, first, detail, idx in self._time_generator_det(current_time, current_time + self.timeframe_td):
            opened = [t.pair for t in LocalTrade.bt_trades_open]
            if not first and not opened:
                break
            for pair in dict.fromkeys(opened + (pairs if first else [])):
                yield now, first, detail, idx, pair

    def get_detail_data(self, pair, row):
        stamps, prices = self.strategy.minutes.arrays(pair)
        start = int(row[0].timestamp())
        i = stamps.searchsorted(start)
        if not np.array_equal(stamps[i:i+60], np.arange(start, start+3600, 60)):
            raise ValueError(f"Incomplete 1m execution hour {pair} {row[0]}")
        return [[row[0] + timedelta(minutes=j), *ohlc, *row[5:]]
                for j, ohlc in enumerate(prices[i:i+60, :4].tolist())]


class CallbackGuard(logging.Handler):
    def emit(self, record):
        if record.name.startswith("freqtrade.strategy.strategy_wrapper") and "Strategy caused" in record.getMessage():
            raise RuntimeError(record.getMessage())
        if record.exc_info:
            error = record.exc_info[1]
            if record.name.startswith("freqtrade.strategy.strategy_wrapper") or not isinstance(error, ValueError):
                raise RuntimeError(f"Strategy callback failed during replay: {record.name}") from error


def run(name, timerange, model=None):
    if not name.isidentifier():
        raise ValueError("Run name must be an identifier.")
    out = STORE / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    cfg = read_json(PACKAGE / "frozen_backtest_reference.json")
    cfg.update(strategy="H04Rebuilt", strategy_path=str(Path(__file__).resolve().parent),
               user_data_dir=str(ROOT / "user_data"), datadir=str(STORE / "data"),
               research_output=str(out), research_rotation_audit_path=str(out / "rotation.jsonl"),
               timerange=timerange, export="none", dry_run=True)
    cfg.pop("api_server", None)
    if model:
        cfg["h04_deep_model"] = str(model.resolve(strict=True))
    path = out / "config.json"
    save_json(path, cfg)
    args = Arguments(["backtesting","-c",str(path),"--datadir",str(STORE / "data"),
                      "--cache","none","--no-color"]).get_parsed_arg()
    cfg = setup_optimize_configuration(args, RunMode.BACKTEST)
    logging.getLogger().addHandler(CallbackGuard(logging.WARNING))
    # Scope log volume to useful warnings while retaining callback errors for audit.
    logfile = logging.FileHandler(out / "engine.log", mode="w", encoding="utf-8")
    logfile.setLevel(logging.WARNING)
    logging.getLogger().addHandler(logfile)
    exchange = pinned_exchange(cfg)
    engine = DetailReplay(cfg, exchange=exchange)
    if set(engine.pairlists.whitelist) != set(cfg["exchange"]["pair_whitelist"]):
        raise RuntimeError("Freqtrade dropped a member of the frozen 50.")
    data, trange = engine.load_bt_data()
    print(f"Native run {name} {timerange} ({len(data)} pairs with history)", flush=True)
    with indexed_trade_state():
        engine.backtest_one_strategy(engine.strategylist[0], data, trange)
    content = engine.all_bt_content["H04Rebuilt"]
    trades = content["results"].copy()
    trades.to_parquet(out / "trades.parquet", index=False)
    wallet = content["wallet_summary"]
    if isinstance(wallet, pd.DataFrame):
        wallet.to_parquet(out / "wallet.parquet", index=False)
    ordered = trades.sort_values("close_date")
    profits = ordered.profit_abs.to_numpy(float)
    equity = np.r_[3000., 3000. + np.cumsum(profits)]
    peaks = np.maximum.accumulate(equity)
    total = float(content["final_balance"])
    if not np.isclose(total, equity[-1], atol=.02, rtol=1e-9):
        raise ValueError("Closed trade ledger differs from final wallet")
    save_json(out / "summary.json", dict(name=name, timerange=timerange, initial=3000., final=total,
        trades=len(trades), wins=int((profits > 0).sum()), win_rate=float((profits > 0).mean()) if len(trades) else None,
        return_pct=(total / 3000 - 1) * 100, closed_equity_drawdown_pct=float(np.max(1-equity/peaks)*100),
        fees_per_side=cfg["fee"], funding_fees=float(ordered.funding_fees.sum()), max_open=cfg["max_open_trades"],
        strategy_sha256=digest(Path(__file__).with_name("replay.py")), runner_sha256=digest(Path(__file__)),
        trades_sha256=digest(out / "trades.parquet"),
        market_sha256=digest(STORE / "binance_contracts.json"), inputs_sha256=digest(STORE / "inputs.json"),
        model_sha256=digest(model) if model else None))
    print((out / "summary.json").read_text(encoding="utf-8"), flush=True)
    engine.cleanup()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name")
    cli.add_argument("timerange")
    cli.add_argument("--model", type=Path)
    options = cli.parse_args()
    run(options.name, options.timerange, options.model)
