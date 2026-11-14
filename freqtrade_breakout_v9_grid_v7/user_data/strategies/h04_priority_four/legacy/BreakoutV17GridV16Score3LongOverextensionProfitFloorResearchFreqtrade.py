from __future__ import annotations

from datetime import datetime
import logging
import math
from typing import Any

from ccxt import ROUND_UP
import pandas as pd

from freqtrade.exchange.exchange_utils import price_to_precision
from freqtrade.strategy import Trade, stoploss_from_absolute

from .BreakoutV17GridV16DynamicPositionResearchFreqtrade import (
    BreakoutV17GridV16DynamicRiskBalancedResearchFreqtrade,
)


logger = logging.getLogger(__name__)


class _Score3LongOverextensionProfitFloorMixin:
    """Research-only completed-minute protection for overextended S3 longs.

    This overlay does not alter entries, ranking, stake, leverage, Grid, shorts,
    Score-4/5 trades, or the inherited exit schedules.  It snapshots the entry
    extension after the first fill and can tighten only an eligible trade's
    stop after one fully completed one-minute candle confirms both conditions:

    * finalized high reached at least 1.25 net R; and
    * finalized close retained at least 1.00 net R.

    The resulting floor is net +0.10R under the frozen two-sided cost model.
    The trigger candle becomes actionable only after that candle has closed,
    so its own low can never be tested against the newly armed floor.

    LIVE IS DISABLED.  Freqtrade currently cancels the old exchange stop before
    creating its replacement, and generic replacement errors are not proven
    fail-closed.  This class must remain research-only until exchange-stop ACK
    behavior has a dedicated integration test.
    """

    LIVE_DISABLED_UNTIL_STOP_REPLACE_ACK_TESTED = True
    RESEARCH_ONLY = True

    S3_LONG_FLOOR_MIN_ENTRY_EXTENSION = 2.60
    S3_LONG_FLOOR_TRIGGER_HIGH_R = 1.25
    S3_LONG_FLOOR_TRIGGER_CLOSE_R = 1.00
    S3_LONG_FLOOR_LOCKED_R = 0.10
    S3_LONG_FLOOR_R_COMPARISON_EPSILON = 1e-12
    S3_LONG_FLOOR_EXIT_REASON = "bo_s3_long_overextension_profit_floor"

    S3_LONG_FLOOR_STATE_VERSION = 1
    S3_LONG_FLOOR_VERSION_KEY = "bo_s3l_floor_state_version"
    S3_LONG_FLOOR_ELIGIBLE_KEY = "bo_s3l_floor_eligible"
    S3_LONG_FLOOR_ENTRY_EXTENSION_KEY = "bo_s3l_floor_entry_extension"
    S3_LONG_FLOOR_ENTRY_SIGNAL_DATE_KEY = "bo_s3l_floor_entry_signal_date"
    S3_LONG_FLOOR_LAST_1M_KEY = "bo_s3l_floor_last_completed_1m"
    S3_LONG_FLOOR_ARMED_KEY = "bo_s3l_floor_armed"
    S3_LONG_FLOOR_ARMED_CANDLE_KEY = "bo_s3l_floor_armed_candle"
    S3_LONG_FLOOR_TRIGGER_HIGH_R_KEY = "bo_s3l_floor_trigger_high_r"
    S3_LONG_FLOOR_TRIGGER_CLOSE_R_KEY = "bo_s3l_floor_trigger_close_r"
    S3_LONG_FLOOR_RATE_KEY = "bo_s3l_floor_rate"

    @staticmethod
    def _s3_long_floor_utc_timestamp(value: Any) -> pd.Timestamp | None:
        try:
            timestamp = pd.Timestamp(value)
        except (TypeError, ValueError):
            return None
        if pd.isna(timestamp):
            return None
        if timestamp.tzinfo is None:
            return timestamp.tz_localize("UTC")
        return timestamp.tz_convert("UTC")

    def _s3_long_floor_candidate(self, trade: Trade) -> bool:
        try:
            score = int(trade.get_custom_data("bo_score", 0) or 0)
        except (TypeError, ValueError):
            return False
        return bool(
            self._component(trade.enter_tag) == "breakout"
            and not bool(trade.is_short)
            and score == 3
            # Capture has its own audited 4R protection.  Keep that path
            # disjoint so this early floor cannot truncate it.
            and not bool(trade.get_custom_data("bo_capture", False))
        )

    def bot_start(self, **kwargs: Any) -> None:
        runmode = str(getattr(getattr(self.dp, "runmode", None), "value", ""))
        if (
            bool(self.LIVE_DISABLED_UNTIL_STOP_REPLACE_ACK_TESTED)
            and runmode == "live"
        ):
            raise RuntimeError(
                "Score3 long overextension floor is research-only until "
                "exchange-stop replacement ACK behavior is tested."
            )
        super().bot_start(**kwargs)

    def order_filled(
        self,
        pair: str,
        trade: Trade,
        order: Any,
        current_time: datetime,
        **kwargs: Any,
    ) -> None:
        super().order_filled(pair, trade, order, current_time, **kwargs)
        if (
            getattr(order, "ft_order_side", None) != trade.entry_side
            or int(getattr(trade, "nr_of_successful_entries", 0)) != 1
            or not self._s3_long_floor_candidate(trade)
            or trade.get_custom_data(
                self.S3_LONG_FLOOR_VERSION_KEY,
                None,
            )
            is not None
        ):
            return

        row = self._latest_signal_row(pair, "breakout", current_time)
        raw_extension = None if row is None else row.get("bo_long_extension")
        try:
            extension = float(raw_extension)
        except (TypeError, ValueError):
            extension = math.nan
        if not math.isfinite(extension):
            stored_extension: float | None = None
            eligible = False
        else:
            stored_extension = extension
            eligible = bool(
                extension > float(self.S3_LONG_FLOOR_MIN_ENTRY_EXTENSION)
            )

        signal_date = ""
        if row is not None and row.get("date") is not None:
            timestamp = self._s3_long_floor_utc_timestamp(row.get("date"))
            signal_date = "" if timestamp is None else timestamp.isoformat()

        # Write the version last.  A repeated fill callback can safely finish
        # initialization after an interrupted partial write, but can never
        # reset a fully initialized or already armed state.
        trade.set_custom_data(
            self.S3_LONG_FLOOR_ENTRY_EXTENSION_KEY,
            stored_extension,
        )
        trade.set_custom_data(
            self.S3_LONG_FLOOR_ENTRY_SIGNAL_DATE_KEY,
            signal_date,
        )
        trade.set_custom_data(self.S3_LONG_FLOOR_ELIGIBLE_KEY, eligible)
        trade.set_custom_data(self.S3_LONG_FLOOR_LAST_1M_KEY, "")
        trade.set_custom_data(self.S3_LONG_FLOOR_ARMED_KEY, False)
        trade.set_custom_data(self.S3_LONG_FLOOR_ARMED_CANDLE_KEY, "")
        trade.set_custom_data(self.S3_LONG_FLOOR_RATE_KEY, 0.0)
        trade.set_custom_data(
            self.S3_LONG_FLOOR_VERSION_KEY,
            int(self.S3_LONG_FLOOR_STATE_VERSION),
        )

    def _s3_long_floor_state_enabled(self, trade: Trade) -> bool:
        try:
            version = int(
                trade.get_custom_data(self.S3_LONG_FLOOR_VERSION_KEY, 0)
                or 0
            )
            extension = float(
                trade.get_custom_data(
                    self.S3_LONG_FLOOR_ENTRY_EXTENSION_KEY,
                    math.nan,
                )
            )
        except (TypeError, ValueError):
            return False
        return bool(
            version == int(self.S3_LONG_FLOOR_STATE_VERSION)
            and self._s3_long_floor_candidate(trade)
            and bool(
                trade.get_custom_data(
                    self.S3_LONG_FLOOR_ELIGIBLE_KEY,
                    False,
                )
            )
            and math.isfinite(extension)
            and extension > float(self.S3_LONG_FLOOR_MIN_ENTRY_EXTENSION)
        )

    def _s3_long_floor_completed_candle(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
    ) -> tuple[pd.Timestamp, float, float] | None:
        """Consume at most one exact, fully completed one-minute candle."""

        candle = self._latest_completed_precision_candle(pair, current_time)
        if candle is None or candle.get("date") is None:
            return None
        candle_date = self._s3_long_floor_utc_timestamp(candle.get("date"))
        now = self._s3_long_floor_utc_timestamp(current_time)
        if candle_date is None or now is None:
            return None

        expected = now.floor("min") - pd.Timedelta(minutes=1)
        if candle_date != candle_date.floor("min") or candle_date != expected:
            # The inherited helper accepts candles up to 75 seconds old.  This
            # overlay is stricter: a missing expected minute cannot be silently
            # replaced by an older observation.
            return None

        raw_last = str(
            trade.get_custom_data(self.S3_LONG_FLOOR_LAST_1M_KEY, "") or ""
        )
        if raw_last:
            last = self._s3_long_floor_utc_timestamp(raw_last)
            if last is None or candle_date <= last:
                return None

        # Claim the timestamp before validating prices.  If an exchange later
        # revises a malformed candle, the same minute is not retroactively used
        # to arm a state that live execution could not have known at its close.
        trade.set_custom_data(
            self.S3_LONG_FLOOR_LAST_1M_KEY,
            candle_date.isoformat(),
        )

        opened = self._s3_long_floor_utc_timestamp(
            self._trade_open_time(trade)
        )
        if opened is None or candle_date < opened.ceil("min"):
            # Skip the entry minute whenever the live fill occurred after its
            # open; its earlier high/close is not post-entry information.
            return None

        try:
            open_rate = float(candle.get("open", math.nan))
            high = float(candle.get("high", math.nan))
            low = float(candle.get("low", math.nan))
            close = float(candle.get("close", math.nan))
        except (TypeError, ValueError):
            return None
        if (
            not all(
                math.isfinite(value) and value > 0.0
                for value in (open_rate, high, low, close)
            )
            or low > high
            or not low <= open_rate <= high
            or not low <= close <= high
        ):
            return None
        return candle_date, high, close

    def _s3_long_floor_executable_rate(
        self,
        trade: Trade,
    ) -> float | None:
        try:
            entry = float(trade.open_rate)
            unit_risk = float(
                trade.get_custom_data("initial_unit_risk", 0.0) or 0.0
            )
            side_cost = float(self.SIDE_COST)
        except (TypeError, ValueError):
            return None
        if (
            not all(
                math.isfinite(value)
                for value in (entry, unit_risk, side_cost)
            )
            or entry <= 0.0
            or unit_risk <= 0.0
            or side_cost < 0.0
        ):
            return None

        raw_floor = entry + (
            float(self.S3_LONG_FLOOR_LOCKED_R) * unit_risk
            + 2.0 * side_cost * entry
        )
        try:
            executable = price_to_precision(
                raw_floor,
                getattr(trade, "price_precision", None),
                getattr(trade, "precision_mode_price", None),
                rounding_mode=ROUND_UP,
            )
        except (TypeError, ValueError):
            return None
        if not math.isfinite(executable) or executable <= entry:
            return None
        return float(executable)

    def _s3_long_floor_sync(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
    ) -> bool:
        if not self._s3_long_floor_state_enabled(trade):
            return False
        if bool(
            trade.get_custom_data(self.S3_LONG_FLOOR_ARMED_KEY, False)
        ):
            return True

        completed = self._s3_long_floor_completed_candle(
            pair,
            trade,
            current_time,
        )
        if completed is None:
            return False
        candle_date, high, close = completed

        try:
            unit_risk = float(
                trade.get_custom_data("initial_unit_risk", 0.0) or 0.0
            )
        except (TypeError, ValueError):
            return False
        if not math.isfinite(unit_risk) or unit_risk <= 0.0:
            return False

        high_r = float(self._trade_r(trade, high))
        close_r = float(self._trade_r(trade, close))
        if (
            not math.isfinite(high_r)
            or not math.isfinite(close_r)
            or high_r + float(self.S3_LONG_FLOOR_R_COMPARISON_EPSILON)
            < float(self.S3_LONG_FLOOR_TRIGGER_HIGH_R)
            or close_r + float(self.S3_LONG_FLOOR_R_COMPARISON_EPSILON)
            < float(self.S3_LONG_FLOOR_TRIGGER_CLOSE_R)
        ):
            return False

        floor_rate = self._s3_long_floor_executable_rate(trade)
        if floor_rate is None:
            return False
        trade.set_custom_data(
            self.S3_LONG_FLOOR_ARMED_CANDLE_KEY,
            candle_date.isoformat(),
        )
        trade.set_custom_data(self.S3_LONG_FLOOR_TRIGGER_HIGH_R_KEY, high_r)
        trade.set_custom_data(self.S3_LONG_FLOOR_TRIGGER_CLOSE_R_KEY, close_r)
        trade.set_custom_data(self.S3_LONG_FLOOR_RATE_KEY, floor_rate)
        # Publish ARMED last so a restart can never observe an armed state
        # before its executable floor and audit fields have been persisted.
        trade.set_custom_data(self.S3_LONG_FLOOR_ARMED_KEY, True)
        logger.info(
            "Research S3-long profit floor armed: pair=%s candle=%s "
            "entry_extension=%.4f high_r=%.4f close_r=%.4f floor=%.12g",
            pair,
            candle_date.isoformat(),
            float(
                trade.get_custom_data(
                    self.S3_LONG_FLOOR_ENTRY_EXTENSION_KEY,
                    math.nan,
                )
            ),
            high_r,
            close_r,
            floor_rate,
        )
        return True

    @staticmethod
    def _s3_long_floor_tighter_stop(
        inherited: float | None,
        protected: float | None,
    ) -> float | None:
        if (
            protected is None
            or not math.isfinite(float(protected))
            or float(protected) <= 0.0
        ):
            return inherited
        if (
            inherited is None
            or not math.isfinite(float(inherited))
            or float(inherited) <= 0.0
        ):
            return float(protected)
        return min(abs(float(inherited)), abs(float(protected)))

    def custom_stoploss(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        after_fill: bool,
        **kwargs: Any,
    ) -> float | None:
        inherited = super().custom_stoploss(
            pair,
            trade,
            current_time,
            current_rate,
            current_profit,
            after_fill,
            **kwargs,
        )
        if not self._s3_long_floor_sync(pair, trade, current_time):
            return inherited
        floor_rate = float(
            trade.get_custom_data(self.S3_LONG_FLOOR_RATE_KEY, 0.0) or 0.0
        )
        if (
            not math.isfinite(floor_rate)
            or floor_rate <= 0.0
            or float(current_rate) <= floor_rate
        ):
            # stoploss_from_absolute() returns zero when a long stop is already
            # above current price.  custom_exit() is the causal market fallback.
            return inherited
        protected = float(
            stoploss_from_absolute(
                floor_rate,
                current_rate=float(current_rate),
                is_short=False,
                leverage=trade.leverage,
            )
        )
        return self._s3_long_floor_tighter_stop(inherited, protected)

    def custom_exit(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        **kwargs: Any,
    ) -> str | bool | None:
        inherited = super().custom_exit(
            pair,
            trade,
            current_time,
            current_rate,
            current_profit,
            **kwargs,
        )
        if inherited is not None:
            return inherited
        if not self._s3_long_floor_sync(pair, trade, current_time):
            return None
        floor_rate = float(
            trade.get_custom_data(self.S3_LONG_FLOOR_RATE_KEY, 0.0) or 0.0
        )
        if (
            math.isfinite(floor_rate)
            and floor_rate > 0.0
            and float(current_rate) <= floor_rate
        ):
            return self.S3_LONG_FLOOR_EXIT_REASON
        return None


class BreakoutV17GridV16Score3LongOverextensionProfitFloorResearchFreqtrade(
    _Score3LongOverextensionProfitFloorMixin,
    BreakoutV17GridV16DynamicRiskBalancedResearchFreqtrade,
):
    """Isolated research candidate; intentionally absent from live config."""

    STRATEGY_VERSION = (
        "breakout_v17_grid_v16_s3_long_overextension_profit_floor_"
        "research_20260905"
    )
