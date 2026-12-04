"""Historical adapters for the published H04 portfolio, restricted to backtesting."""
from collections import defaultdict
from functools import lru_cache
import math
from pathlib import Path

import numpy as np
import pandas as pd
from freqtrade.enums import RunMode
from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy

from prepare import PACKAGE, STORE, read_json
from h04_priority_four.composition import H04PortfolioMixin, is_cs08
from h04_priority_four.continuation.core import StructuralBreakoutCore
from h04_priority_four.continuation.actual_order_sizing import ActualOrderSizingMixin
from h04_priority_four.legacy.live_execution import victim_order
from h04_priority_four.legacy_runtime import AdaptivePriorityFourLiveFreqtrade


class MinuteStore:
    def __init__(self, directory):
        self.directory = Path(directory)

    @lru_cache(maxsize=None)
    def arrays(self, pair):
        stem = pair.replace("/", "_").replace(":", "_")
        f = pd.read_feather(self.directory / f"{stem}-1m-futures.feather")
        return (pd.DatetimeIndex(f.date).as_unit("s").asi8,
                f[["open", "high", "low", "close", "volume"]].to_numpy(dtype=float))

    @lru_cache(maxsize=128)
    def completed(self, pair, now, max_age):
        timestamps, prices = self.arrays(pair)
        stamp = now.timestamp()
        i = timestamps.searchsorted(math.floor(stamp - 60), side="right") - 1
        if i < 0 or stamp - (timestamps[i] + 60) > max_age:
            return None
        return ClosedBar(date=pd.Timestamp(timestamps[i], unit="s", tz="UTC"),
                         **dict(zip(("open","high","low","close","volume"), prices[i])))


class ClosedBar(dict):
    @property
    def close(self):
        return self["close"]

    @property
    def date(self):
        return self["date"]


class HistoricalStructural(ActualOrderSizingMixin, StructuralBreakoutCore):
    """Research constructor from the frozen fixture; management uses release callbacks."""
    def __init__(self, config, minutes):
        if config["runmode"] != RunMode.BACKTEST or not config["dry_run"]:
            raise ValueError("Historical adapter requires backtesting.")
        IStrategy.__init__(self, config)
        self.profile = dict(config["rebuild_profile"])
        self.study_output = Path(config["research_output"])
        self.execution_sizing_policy = {"mode":"hard_headroom", "soft_start":.5, "soft_ceiling":.9}
        self._ru_unsafe_entries = set()
        self._entry_leverages, self._frames, self._hour_rows = {}, {}, {}
        self._events, self._entry_plans = defaultdict(list), {}
        self._used_signals, self._denied_candidates = set(), set()
        self._risk_cache, self._minutes = None, minutes
        self.gate = None
        if config.get("h04_deep_model"):
            from model import EntryGate
            self.gate = EntryGate(Path(config["h04_deep_model"]))

    def populate_indicators(self, dataframe, metadata):
        stem = metadata["pair"].replace("/", "_").replace(":", "_")
        book = pd.read_feather(STORE / "features" / f"{stem}.feather")
        if self.gate is not None:
            book = self.gate.apply(book, metadata["pair"])
        # The full prefix determined each spacing/cooldown before native startup trimming.
        return book.set_index("date").reindex(pd.DatetimeIndex(dataframe.date)).reset_index()


class HistoricalPortfolio(H04PortfolioMixin, AdaptivePriorityFourLiveFreqtrade):
    def __init__(self, config):
        if config["runmode"] != RunMode.BACKTEST or not config["dry_run"]:
            raise ValueError("H04 research runs in backtesting mode only.")
        self.comparison_mode = "cs08_four"
        self.original_impulse_core, self.original_impulse_scope = True, "both"
        self._legacy_callback = False
        self._cs08, self._cs08_inputs, self._sizing_routes = None, {}, {}
        self.minutes = MinuteStore(Path(config["datadir"]) / "futures")
        super().__init__(config)
        self._cs08 = HistoricalStructural(dict(config), self.minutes)
        self.excluded_intervals = [(pd.Timestamp(x["start_utc"]), pd.Timestamp(x["end_utc"]))
                                   for x in config["research_live_conditions"]["blocked_entry_intervals"]]

    def bot_start(self, **kwargs):
        super().bot_start(**kwargs)
        self._cs08.dp, self._cs08.wallets = self.dp, self.wallets
        self._cs08.bot_start(**kwargs)

    def _latest_completed_precision_candle(self, pair, current_time):
        return self.minutes.completed(pair, current_time, self.PRECISION_GUARD_MAX_CANDLE_AGE_SECONDS)

    def _box_row(self, pair, current_time):
        return self._closed_feature_row(pair, int(current_time.timestamp())//3600, "box")

    def _recovery_row(self, pair, current_time):
        return self._closed_feature_row(pair, int(current_time.timestamp())//3600, "recovery")

    @lru_cache(maxsize=128)
    def _closed_feature_row(self, pair, hour, kind):
        now = pd.Timestamp(hour * 3600, unit="s", tz="UTC")
        return (super()._box_row(pair, now) if kind == "box"
                else super()._recovery_row(pair, now))

    def priority_target(self, current_time):
        if current_time.timestamp() % 3600 > 30:
            return None
        return super().priority_target(current_time)

    def _handoffs(self, now):
        target = self.priority_target(now)
        if target is None:
            return []
        opened = list(Trade.get_trades_proxy(is_open=True))
        eligible = [t for t in opened if self.rebuild_can_yield(t, target, now)]
        victims = [t for t in eligible if t.pair == target["pair"] or self._component(t.enter_tag) == "breakout"]
        needed = max(0, len(opened) - len(victims) - self.MAX_OPEN_TRADES + 1)
        return victims + sorted((t for t in eligible if t not in victims), key=victim_order)[:needed]

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        if is_cs08(trade.enter_tag):
            plan = trade.get_custom_data("rebuild_plan", None)
            if not plan:
                return "structural_missing_plan"
            direction = -1 if trade.is_short else 1
            if direction * (current_rate - plan["stop"]) <= 0:
                return "structural_stop_crossed"
        # Apply a native release's target and yield eligibility before opening the new trade.
        if current_time.timestamp() % 3600 <= 30 and any(t.id == trade.id for t in self._handoffs(current_time)):
            if not trade.has_open_orders:
                return "yield_to_breakout"
        return super().custom_exit(pair, trade, current_time, current_rate, current_profit, **kwargs)

    def confirm_trade_entry(self, pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side, **kwargs):
        if any(a <= current_time < b for a, b in self.excluded_intervals):
            return False
        if str(entry_tag).startswith("bo_") and current_time.timestamp() % 3600 > 30:
            return False
        return super().confirm_trade_entry(pair, order_type, amount, rate, time_in_force,
                                            current_time, entry_tag, side, **kwargs)
