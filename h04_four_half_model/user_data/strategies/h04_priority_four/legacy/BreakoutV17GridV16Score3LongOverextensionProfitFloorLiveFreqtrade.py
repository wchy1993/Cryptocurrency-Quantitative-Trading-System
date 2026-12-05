from __future__ import annotations

from datetime import datetime, timedelta
import logging
import math
from typing import Any
from uuid import uuid4

import pandas as pd

from freqtrade.strategy import Trade

from .BreakoutV17GridV16DynamicPositionResearchFreqtrade import (
    BreakoutV17GridV16DynamicRiskBalancedResearchFreqtrade,
)
from .BreakoutV17GridV16Score3LongOverextensionProfitFloorResearchFreqtrade import (
    _Score3LongOverextensionProfitFloorMixin,
)


logger = logging.getLogger(__name__)


class _Score3LongProfitFloorStopAckWatchdogMixin:
    """Fail closed when a live exchange-stop replacement is not acknowledged.

    Freqtrade evaluates exchange stops before ``custom_stoploss`` in each bot
    iteration.  Consequently, a floor armed by ``custom_stoploss`` can only be
    installed on exchange in a later iteration.  This watchdog gives the arm
    iteration exactly one generation grace.  In the next iteration it accepts
    only a fresh, open, full-size stop at the requested floor (or tighter).

    Freqtrade's replacement path cancels the old order before creating the new
    one.  If creation returns no order, ``custom_exit`` runs later in that same
    iteration and requests a market exit.  A still-present stale/mismatched
    order is allowed only until its normal replacement interval plus one bot
    throttle; after that the market exit is requested on the next iteration.

    This is deliberately a strategy-layer guard.  It neither patches nor
    monkey-patches Freqtrade's order engine.
    """

    LIVE_STOP_REPLACE_ACK_WATCHDOG = True
    S3_LONG_STOP_ACK_STATE_VERSION = 1
    S3_LONG_STOP_ACK_STATE_VERSION_KEY = "bo_s3l_floor_stop_ack_version"
    S3_LONG_STOP_ACK_STATE_KEY = "bo_s3l_floor_stop_ack_state"
    S3_LONG_STOP_ACK_EXPECTED_RATE_KEY = "bo_s3l_floor_stop_ack_rate"
    S3_LONG_STOP_ACK_REQUESTED_AT_KEY = "bo_s3l_floor_stop_ack_requested_at"
    S3_LONG_STOP_ACK_REQUEST_LOOP_KEY = "bo_s3l_floor_stop_ack_request_loop"
    S3_LONG_STOP_ACK_NOT_BEFORE_KEY = "bo_s3l_floor_stop_ack_not_before"
    S3_LONG_STOP_ACK_PREVIOUS_IDS_KEY = "bo_s3l_floor_stop_ack_previous_ids"
    S3_LONG_STOP_ACK_ORDER_ID_KEY = "bo_s3l_floor_stop_ack_order_id"
    S3_LONG_STOP_ACK_OBSERVED_AT_KEY = "bo_s3l_floor_stop_ack_observed_at"
    S3_LONG_STOP_ACK_FAILURE_KEY = "bo_s3l_floor_stop_ack_failure"
    S3_LONG_STOP_ACK_EXIT_REASON = "bo_s3l_floor_stop_ack_failed"

    S3_LONG_STOP_ACK_IDLE = "idle"
    S3_LONG_STOP_ACK_PENDING = "pending"
    S3_LONG_STOP_ACK_ACKED = "acked"
    S3_LONG_STOP_ACK_ACKED_EXISTING = "acked_existing"
    S3_LONG_STOP_ACK_FAILED = "failed"

    S3_LONG_STOP_ACK_PRICE_REL_EPSILON = 1e-10
    S3_LONG_STOP_ACK_AMOUNT_REL_EPSILON = 1e-8

    def _s3_long_stop_ack_is_live(self) -> bool:
        runmode = str(getattr(getattr(self.dp, "runmode", None), "value", ""))
        return bool(runmode == "live" and not bool(self.config.get("dry_run", True)))

    def _s3_long_stop_ack_validate_live_contract(self) -> None:
        if not self._s3_long_stop_ack_is_live():
            return
        failures: list[str] = []
        if not bool(self.order_types.get("stoploss_on_exchange", False)):
            failures.append("stoploss_on_exchange must be enabled")
        try:
            interval = float(self.order_types.get("stoploss_on_exchange_interval", 0.0))
        except (TypeError, ValueError):
            interval = 0.0
        if not math.isfinite(interval) or interval <= 0.0:
            failures.append("stoploss_on_exchange_interval must be positive")
        if str(self.order_types.get("exit", "")).lower() != "market":
            failures.append("exit order type must be market")
        if not bool(self.use_custom_stoploss):
            failures.append("use_custom_stoploss must be enabled")
        if not bool(self.use_exit_signal):
            failures.append("use_exit_signal must be enabled")
        if failures:
            raise RuntimeError(
                "S3-long live stop-ACK contract is not satisfied: "
                + "; ".join(failures)
            )

    def bot_start(self, **kwargs: Any) -> None:
        """Start the dedicated live class without weakening the research lock."""

        self._s3_long_stop_ack_loop_sequence = 0
        self._s3_long_stop_ack_boot_nonce = uuid4().hex
        self._s3_long_stop_ack_loop_token = ""
        self._s3_long_stop_ack_loop_started_at = None
        self._s3_long_stop_ack_validate_live_contract()

        # Do not flip or shadow the research mixin's safety constant.  This
        # dedicated class supplies the tested ACK watchdog and intentionally
        # enters the unchanged production parent directly.
        BreakoutV17GridV16DynamicRiskBalancedResearchFreqtrade.bot_start(
            self,
            **kwargs,
        )

    def bot_loop_start(self, current_time: datetime, **kwargs: Any) -> None:
        timestamp = self._s3_long_floor_utc_timestamp(current_time)
        sequence = int(
            getattr(self, "_s3_long_stop_ack_loop_sequence", 0) or 0
        ) + 1
        boot_nonce = str(
            getattr(self, "_s3_long_stop_ack_boot_nonce", "") or ""
        )
        if not boot_nonce:
            boot_nonce = uuid4().hex
            self._s3_long_stop_ack_boot_nonce = boot_nonce
        self._s3_long_stop_ack_loop_sequence = sequence
        self._s3_long_stop_ack_loop_started_at = timestamp
        self._s3_long_stop_ack_loop_token = (
            ""
            if timestamp is None
            else f"{boot_nonce}:{timestamp.isoformat()}#{sequence}"
        )
        super().bot_loop_start(current_time=current_time, **kwargs)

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
            not self._s3_long_stop_ack_is_live()
            or getattr(order, "ft_order_side", None) != trade.entry_side
            or int(getattr(trade, "nr_of_successful_entries", 0)) != 1
            or trade.get_custom_data(
                self.S3_LONG_FLOOR_VERSION_KEY,
                None,
            )
            is None
            or trade.get_custom_data(
                self.S3_LONG_STOP_ACK_STATE_VERSION_KEY,
                None,
            )
            is not None
        ):
            return

        trade.set_custom_data(self.S3_LONG_STOP_ACK_EXPECTED_RATE_KEY, 0.0)
        trade.set_custom_data(self.S3_LONG_STOP_ACK_REQUESTED_AT_KEY, "")
        trade.set_custom_data(self.S3_LONG_STOP_ACK_REQUEST_LOOP_KEY, "")
        trade.set_custom_data(self.S3_LONG_STOP_ACK_NOT_BEFORE_KEY, "")
        trade.set_custom_data(self.S3_LONG_STOP_ACK_PREVIOUS_IDS_KEY, [])
        trade.set_custom_data(self.S3_LONG_STOP_ACK_ORDER_ID_KEY, "")
        trade.set_custom_data(self.S3_LONG_STOP_ACK_OBSERVED_AT_KEY, "")
        trade.set_custom_data(self.S3_LONG_STOP_ACK_FAILURE_KEY, "")
        trade.set_custom_data(
            self.S3_LONG_STOP_ACK_STATE_KEY,
            self.S3_LONG_STOP_ACK_IDLE,
        )
        # Publish the version last so a restart never accepts a partial state.
        trade.set_custom_data(
            self.S3_LONG_STOP_ACK_STATE_VERSION_KEY,
            int(self.S3_LONG_STOP_ACK_STATE_VERSION),
        )

    @staticmethod
    def _s3_long_stop_ack_order_id(order: Any) -> str:
        return str(
            getattr(order, "order_id", None)
            or getattr(order, "id", None)
            or ""
        )

    @staticmethod
    def _s3_long_stop_ack_order_value(order: Any, *names: str) -> Any:
        for name in names:
            try:
                value = getattr(order, name, None)
            except (AttributeError, TypeError, ValueError):
                value = None
            if value is not None:
                return value
        return None

    def _s3_long_stop_ack_open_orders(self, trade: Trade) -> tuple[Any, ...]:
        try:
            return tuple(trade.open_sl_orders)
        except (AttributeError, TypeError):
            return ()

    def _s3_long_stop_ack_order_matches(
        self,
        order: Any,
        trade: Trade,
        expected_rate: float,
        *,
        require_fresh: bool,
    ) -> bool:
        if not bool(getattr(order, "ft_is_open", True)):
            return False
        status = str(getattr(order, "status", "") or "").lower()
        if status in {
            "canceled",
            "cancelled",
            "closed",
            "expired",
            "rejected",
            "triggered",
        }:
            return False
        if str(getattr(order, "side", "") or "").lower() != str(
            trade.exit_side
        ).lower():
            return False
        order_id = self._s3_long_stop_ack_order_id(order)
        if not order_id:
            return False
        try:
            rate = float(
                self._s3_long_stop_ack_order_value(
                    order,
                    "stop_price",
                    "safe_placement_price",
                    "ft_price",
                    "price",
                )
            )
            amount = float(
                self._s3_long_stop_ack_order_value(
                    order,
                    "safe_amount",
                    "amount",
                    "ft_amount",
                )
            )
            trade_amount = float(trade.amount)
        except (TypeError, ValueError):
            return False
        if not all(
            math.isfinite(value) and value > 0.0
            for value in (rate, amount, trade_amount, expected_rate)
        ):
            return False
        price_epsilon = max(
            1e-15,
            abs(expected_rate) * float(self.S3_LONG_STOP_ACK_PRICE_REL_EPSILON),
        )
        if rate + price_epsilon < expected_rate:
            return False
        minimum_amount = trade_amount * (
            1.0 - float(self.S3_LONG_STOP_ACK_AMOUNT_REL_EPSILON)
        )
        if amount < minimum_amount:
            return False
        if not require_fresh:
            return True

        update_value = self._s3_long_stop_ack_order_value(
            order,
            "order_update_date",
        )
        update_time = self._s3_long_floor_utc_timestamp(update_value)
        loop_start = getattr(
            self,
            "_s3_long_stop_ack_loop_started_at",
            None,
        )
        if update_time is None or loop_start is None:
            return False
        return bool(update_time >= loop_start)

    def _s3_long_stop_ack_current_loop(
        self,
        current_time: datetime,
    ) -> tuple[str, pd.Timestamp | None]:
        timestamp = self._s3_long_floor_utc_timestamp(current_time)
        token = str(getattr(self, "_s3_long_stop_ack_loop_token", "") or "")
        if token:
            return token, timestamp
        # Freqtrade always calls bot_loop_start first.  The fallback keeps a
        # direct callback invocation idempotent and, critically, never makes it
        # stricter than the real loop lifecycle.
        token = "" if timestamp is None else f"callback:{timestamp.isoformat()}"
        self._s3_long_stop_ack_loop_token = token
        self._s3_long_stop_ack_loop_started_at = timestamp
        return token, timestamp

    def _s3_long_stop_ack_interval(self) -> float:
        try:
            value = float(
                self.order_types.get("stoploss_on_exchange_interval", 60.0)
            )
        except (TypeError, ValueError):
            value = 60.0
        return value if math.isfinite(value) and value > 0.0 else 60.0

    def _s3_long_stop_ack_throttle(self) -> float:
        try:
            value = float(
                self.config.get("internals", {}).get(
                    "process_throttle_secs",
                    5.0,
                )
            )
        except (AttributeError, TypeError, ValueError):
            value = 5.0
        return value if math.isfinite(value) and value > 0.0 else 5.0

    def _s3_long_stop_ack_publish(
        self,
        trade: Trade,
        *,
        state: str,
        current_time: datetime,
        order_id: str = "",
        failure: str = "",
    ) -> None:
        timestamp = self._s3_long_floor_utc_timestamp(current_time)
        observed = "" if timestamp is None else timestamp.isoformat()
        trade.set_custom_data(self.S3_LONG_STOP_ACK_ORDER_ID_KEY, order_id)
        trade.set_custom_data(self.S3_LONG_STOP_ACK_OBSERVED_AT_KEY, observed)
        trade.set_custom_data(self.S3_LONG_STOP_ACK_FAILURE_KEY, failure)
        trade.set_custom_data(self.S3_LONG_STOP_ACK_STATE_KEY, state)

    def _s3_long_stop_ack_begin(
        self,
        trade: Trade,
        current_time: datetime,
        expected_rate: float,
    ) -> None:
        state = str(
            trade.get_custom_data(self.S3_LONG_STOP_ACK_STATE_KEY, "") or ""
        )
        if state in {
            self.S3_LONG_STOP_ACK_PENDING,
            self.S3_LONG_STOP_ACK_ACKED,
            self.S3_LONG_STOP_ACK_ACKED_EXISTING,
            self.S3_LONG_STOP_ACK_FAILED,
        }:
            return

        orders = self._s3_long_stop_ack_open_orders(trade)
        trade.set_custom_data(
            self.S3_LONG_STOP_ACK_STATE_VERSION_KEY,
            int(self.S3_LONG_STOP_ACK_STATE_VERSION),
        )
        trade.set_custom_data(
            self.S3_LONG_STOP_ACK_EXPECTED_RATE_KEY,
            float(expected_rate),
        )
        for order in orders:
            if self._s3_long_stop_ack_order_matches(
                order,
                trade,
                expected_rate,
                require_fresh=False,
            ):
                self._s3_long_stop_ack_publish(
                    trade,
                    state=self.S3_LONG_STOP_ACK_ACKED_EXISTING,
                    current_time=current_time,
                    order_id=self._s3_long_stop_ack_order_id(order),
                )
                return

        loop_token, now = self._s3_long_stop_ack_current_loop(current_time)
        previous_ids = sorted(
            {
                order_id
                for order in orders
                if (order_id := self._s3_long_stop_ack_order_id(order))
            }
        )
        order_dates = [
            value
            for order in orders
            if (
                value := self._s3_long_floor_utc_timestamp(
                    self._s3_long_stop_ack_order_value(order, "order_date_utc")
                )
            )
            is not None
        ]
        not_before = now
        if order_dates:
            engine_due = max(order_dates) + timedelta(
                seconds=self._s3_long_stop_ack_interval()
            )
            not_before = engine_due + timedelta(
                seconds=self._s3_long_stop_ack_throttle()
            )
        requested = "" if now is None else now.isoformat()
        not_before_text = "" if not_before is None else not_before.isoformat()

        trade.set_custom_data(self.S3_LONG_STOP_ACK_REQUESTED_AT_KEY, requested)
        trade.set_custom_data(self.S3_LONG_STOP_ACK_REQUEST_LOOP_KEY, loop_token)
        trade.set_custom_data(
            self.S3_LONG_STOP_ACK_NOT_BEFORE_KEY,
            not_before_text,
        )
        trade.set_custom_data(
            self.S3_LONG_STOP_ACK_PREVIOUS_IDS_KEY,
            previous_ids,
        )
        trade.set_custom_data(self.S3_LONG_STOP_ACK_ORDER_ID_KEY, "")
        trade.set_custom_data(self.S3_LONG_STOP_ACK_OBSERVED_AT_KEY, "")
        trade.set_custom_data(self.S3_LONG_STOP_ACK_FAILURE_KEY, "")
        # Publish pending last; all data needed after a restart is now durable.
        trade.set_custom_data(
            self.S3_LONG_STOP_ACK_STATE_KEY,
            self.S3_LONG_STOP_ACK_PENDING,
        )
        logger.info(
            "Live S3-long floor exchange-stop ACK pending: pair=%s "
            "floor=%.12g prior_ids=%s not_before=%s",
            trade.pair,
            expected_rate,
            previous_ids,
            not_before_text,
        )

    def _s3_long_stop_ack_evaluate(
        self,
        trade: Trade,
        current_time: datetime,
    ) -> str:
        state = str(
            trade.get_custom_data(self.S3_LONG_STOP_ACK_STATE_KEY, "") or ""
        )
        if state not in {
            self.S3_LONG_STOP_ACK_PENDING,
            self.S3_LONG_STOP_ACK_ACKED,
            self.S3_LONG_STOP_ACK_ACKED_EXISTING,
        }:
            return state
        try:
            expected_rate = float(
                trade.get_custom_data(
                    self.S3_LONG_STOP_ACK_EXPECTED_RATE_KEY,
                    0.0,
                )
                or 0.0
            )
        except (TypeError, ValueError):
            expected_rate = 0.0
        if not math.isfinite(expected_rate) or expected_rate <= 0.0:
            self._s3_long_stop_ack_publish(
                trade,
                state=self.S3_LONG_STOP_ACK_FAILED,
                current_time=current_time,
                failure="invalid_expected_rate",
            )
            return self.S3_LONG_STOP_ACK_FAILED

        current_loop, now = self._s3_long_stop_ack_current_loop(current_time)
        orders = self._s3_long_stop_ack_open_orders(trade)
        if state in {
            self.S3_LONG_STOP_ACK_ACKED,
            self.S3_LONG_STOP_ACK_ACKED_EXISTING,
        }:
            for order in orders:
                if self._s3_long_stop_ack_order_matches(
                    order,
                    trade,
                    expected_rate,
                    require_fresh=True,
                ):
                    return state
            self._s3_long_stop_ack_publish(
                trade,
                state=self.S3_LONG_STOP_ACK_FAILED,
                current_time=current_time,
                failure="acknowledged_stop_missing_or_stale",
            )
            logger.error(
                "Live S3-long floor acknowledged stop is no longer valid; "
                "requesting market exit: pair=%s floor=%.12g",
                trade.pair,
                expected_rate,
            )
            return self.S3_LONG_STOP_ACK_FAILED

        request_loop = str(
            trade.get_custom_data(self.S3_LONG_STOP_ACK_REQUEST_LOOP_KEY, "")
            or ""
        )
        # The arm loop has already passed exchange-stop management.  Never
        # demand its replacement before the next generation.
        if not current_loop or current_loop == request_loop:
            return self.S3_LONG_STOP_ACK_PENDING

        previous_ids = {
            str(value)
            for value in (
                trade.get_custom_data(
                    self.S3_LONG_STOP_ACK_PREVIOUS_IDS_KEY,
                    [],
                )
                or []
            )
            if str(value)
        }
        for order in orders:
            order_id = self._s3_long_stop_ack_order_id(order)
            if order_id in previous_ids:
                continue
            if self._s3_long_stop_ack_order_matches(
                order,
                trade,
                expected_rate,
                require_fresh=True,
            ):
                self._s3_long_stop_ack_publish(
                    trade,
                    state=self.S3_LONG_STOP_ACK_ACKED,
                    current_time=current_time,
                    order_id=order_id,
                )
                logger.info(
                    "Live S3-long floor exchange-stop ACK received: "
                    "pair=%s order_id=%s floor=%.12g",
                    trade.pair,
                    order_id,
                    expected_rate,
                )
                return self.S3_LONG_STOP_ACK_ACKED

        current_ids = {
            order_id
            for order in orders
            if (order_id := self._s3_long_stop_ack_order_id(order))
        }
        replacement_attempt_observed = (
            not previous_ids or previous_ids.isdisjoint(current_ids)
        )
        not_before = self._s3_long_floor_utc_timestamp(
            trade.get_custom_data(
                self.S3_LONG_STOP_ACK_NOT_BEFORE_KEY,
                "",
            )
        )
        overdue = bool(
            now is not None
            and (not_before is None or now >= not_before)
        )
        if not replacement_attempt_observed and not overdue:
            return self.S3_LONG_STOP_ACK_PENDING

        failure = (
            "replacement_missing_after_attempt"
            if replacement_attempt_observed
            else "replacement_ack_overdue"
        )
        self._s3_long_stop_ack_publish(
            trade,
            state=self.S3_LONG_STOP_ACK_FAILED,
            current_time=current_time,
            failure=failure,
        )
        logger.error(
            "Live S3-long floor exchange-stop ACK failed; requesting market "
            "exit: pair=%s floor=%.12g prior_ids=%s open_ids=%s reason=%s",
            trade.pair,
            expected_rate,
            sorted(previous_ids),
            sorted(current_ids),
            failure,
        )
        return self.S3_LONG_STOP_ACK_FAILED

    @staticmethod
    def _s3_long_stop_ack_absolute_rate(
        ratio: float | None,
        trade: Trade,
        current_rate: float,
    ) -> float | None:
        if ratio is None:
            return None
        try:
            value = float(ratio)
            rate = float(current_rate)
            leverage = float(trade.leverage or 1.0)
        except (TypeError, ValueError):
            return None
        if (
            not all(math.isfinite(item) for item in (value, rate, leverage))
            or value == 0.0
            or rate <= 0.0
            or leverage <= 0.0
        ):
            return None
        return rate * (1.0 - abs(value) / leverage)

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
        protected = super().custom_stoploss(
            pair,
            trade,
            current_time,
            current_rate,
            current_profit,
            after_fill,
            **kwargs,
        )
        if (
            not self._s3_long_stop_ack_is_live()
            or not bool(
                trade.get_custom_data(
                    self.S3_LONG_FLOOR_ARMED_KEY,
                    False,
                )
            )
        ):
            return protected
        try:
            floor_rate = float(
                trade.get_custom_data(self.S3_LONG_FLOOR_RATE_KEY, 0.0)
                or 0.0
            )
            market_rate = float(current_rate)
        except (TypeError, ValueError):
            return protected
        requested_rate = self._s3_long_stop_ack_absolute_rate(
            protected,
            trade,
            market_rate,
        )
        epsilon = max(
            1e-15,
            abs(floor_rate) * float(self.S3_LONG_STOP_ACK_PRICE_REL_EPSILON),
        )
        if (
            math.isfinite(floor_rate)
            and floor_rate > 0.0
            and market_rate > floor_rate
            and requested_rate is not None
            and requested_rate + epsilon >= floor_rate
        ):
            self._s3_long_stop_ack_begin(
                trade,
                current_time,
                floor_rate,
            )
        return protected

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
        if (
            self._s3_long_stop_ack_is_live()
            and self._s3_long_stop_ack_evaluate(trade, current_time)
            == self.S3_LONG_STOP_ACK_FAILED
        ):
            return self.S3_LONG_STOP_ACK_EXIT_REASON
        return None

    def confirm_trade_exit(
        self,
        pair: str,
        trade: Trade,
        order_type: str,
        amount: float,
        rate: float,
        time_in_force: str,
        exit_reason: str,
        current_time: datetime,
        **kwargs: Any,
    ) -> bool:
        # A stop-ACK failure is a fail-closed safety exit and may never be
        # vetoed by an inherited discretionary confirmation callback.
        if exit_reason == self.S3_LONG_STOP_ACK_EXIT_REASON:
            return True
        return bool(
            super().confirm_trade_exit(
                pair,
                trade,
                order_type,
                amount,
                rate,
                time_in_force,
                exit_reason,
                current_time,
                **kwargs,
            )
        )


"""Grid execution bookkeeping fixes; signals and campaign risk plans stay inherited."""

import logging
import math
from typing import Any

from freqtrade.util import FtPrecise

logger = logging.getLogger(__name__)


class GridV16ExecutionParityMixin:
    GRID_EXECUTION_VERSION = "grid_v16_execution_parity_20260909"
    GRID_LOT_OWNERS_KEY = "grid_execution_lot_owners_v1"

    def _grid_execution_owners(self, trade: Any) -> dict[str, str]:
        stored = trade.get_custom_data(self.GRID_LOT_OWNERS_KEY, None)
        if stored is not None:
            return dict(stored)
        # Migrate existing campaign state only from fills the old handler claimed.
        # Never infer ownership from a level's price: levels are reused by cycles.
        claimed = set(trade.get_custom_data(self.FILL_STATE_ORDER_IDS_KEY, []) or [])
        owners: dict[str, str] = {}
        orders = list(getattr(trade, "orders", []) or [])
        orders.sort(key=lambda o: str(getattr(o, "order_filled_date", None) or
                                      getattr(o, "order_date", "")))
        for order in orders:
            identity = self._filled_order_identity(order)
            if (identity not in claimed or getattr(order, "ft_is_open", False)
                    or (hasattr(order, "filled") and not (float(order.filled or 0) > 0))):
                continue
            tag = str(getattr(order, "ft_order_tag", "") or "")
            if getattr(order, "ft_order_side", None) == trade.entry_side:
                if tag.startswith("grid_dca_"):
                    owners[tag.rsplit("_", 1)[-1]] = identity
                elif tag == trade.enter_tag:
                    owners["0"] = identity
            elif tag.startswith("grid_tp_"):
                owners.pop(tag.rsplit("_", 1)[-1], None)
        lots = trade.get_custom_data("grid_lots", {}) or {}
        return {level: identity for level, identity in owners.items() if level in lots}

    def _grid_reconcile_execution(self, trade: Any, current_order: Any = None) -> None:
        lots = dict(trade.get_custom_data("grid_lots", {}) or {})
        owners = self._grid_execution_owners(trade)
        orders = {self._filled_order_identity(o): o for o in
                  (getattr(trade, "orders", []) or [])}
        if current_order is not None:
            orders[self._filled_order_identity(current_order)] = current_order
        changed = False
        for level, identity in owners.items():
            order = orders.get(identity)
            if level not in lots or order is None or getattr(order, "ft_is_open", False):
                continue
            try:
                price = float(order.safe_price)
                stake = float(order.stake_amount_filled)
            except (AttributeError, TypeError, ValueError, ArithmeticError):
                continue
            if not all(math.isfinite(v) and v > 0 for v in (price, stake)):
                continue
            revised = dict(lots[level], entry=price, stake=stake)
            if revised != lots[level]:
                logger.info("Reconciling Grid execution: trade_id=%s level=%s order=%s "
                            "entry=%s stake=%s", getattr(trade, "id", None),
                            level, identity, price, stake)
                lots[level] = revised
                changed = True
        if changed:
            trade.set_custom_data("grid_lots", lots)
        # Frozen anchor, level prices, hard stop and risk budget are the campaign
        # plan, not mutable fill accounting. A fee revision must not re-arm risk.
        if owners != trade.get_custom_data(self.GRID_LOT_OWNERS_KEY, None):
            trade.set_custom_data(self.GRID_LOT_OWNERS_KEY, owners)

    def order_filled(self, pair, trade, order, current_time, **kwargs):
        if self._component(getattr(trade, "enter_tag", None)) != "grid":
            return super().order_filled(pair, trade, order, current_time, **kwargs)
        if (getattr(order, "ft_is_open", False)
                or (hasattr(order, "filled") and not (float(order.filled or 0) > 0))):
            return  # only terminal executions belong in campaign counters
        identity = self._filled_order_identity(order)
        claimed = set(trade.get_custom_data(self.FILL_STATE_ORDER_IDS_KEY, []) or [])
        if identity is not None and identity in claimed:
            self._grid_reconcile_execution(trade, order)
            return  # do not re-run any inherited initial-fill/stop callbacks
        owners = self._grid_execution_owners(trade)
        super().order_filled(pair, trade, order, current_time, **kwargs)
        after = set(trade.get_custom_data(self.FILL_STATE_ORDER_IDS_KEY, []) or [])
        if identity is not None and identity in after:
            tag = str(getattr(order, "ft_order_tag", "") or "")
            if getattr(order, "ft_order_side", None) == trade.entry_side:
                level = tag.rsplit("_", 1)[-1] if tag.startswith("grid_dca_") else "0"
                if level in (trade.get_custom_data("grid_lots", {}) or {}):
                    owners[level] = identity
            elif tag.startswith("grid_tp_"):
                owners.pop(tag.rsplit("_", 1)[-1], None)
            trade.set_custom_data(self.GRID_LOT_OWNERS_KEY, owners)
            self._grid_reconcile_execution(trade, order)

    def adjust_trade_position(self, trade, current_time, current_rate, current_profit,
                              min_stake, max_stake, current_entry_rate,
                              current_exit_rate, current_entry_profit,
                              current_exit_profit, **kwargs):
        if self._component(getattr(trade, "enter_tag", None)) == "grid":
            self._grid_reconcile_execution(trade)
            exchange = getattr(getattr(self, "dp", None), "_exchange", None)
            if exchange is not None:
                # Freqtrade 2026.6 backtesting omits leverage here and passes
                # stoploss=-0.1. Use the same entry margin limit as its live bot.
                min_stake = exchange.get_min_pair_stake_amount(
                    trade.pair, current_entry_rate, 0.0, trade.leverage)
                if hasattr(exchange, "get_max_pair_stake_amount"):
                    limit = exchange.get_max_pair_stake_amount(
                        trade.pair, current_entry_rate, trade.leverage)
                    wallets = getattr(self, "wallets", None)
                    available = (wallets.get_available_stake_amount() if wallets is not None
                                 else max_stake)
                    max_stake = min(limit, available)
        return super().adjust_trade_position(
            trade, current_time, current_rate, current_profit, min_stake, max_stake,
            current_entry_rate, current_exit_rate, current_entry_profit,
            current_exit_profit, **kwargs)

    def _promote_untradeable_tail_to_full_exit(self, pair, trade, current_exit_rate,
                                              min_stake, adjustment):
        if self._component(getattr(trade, "enter_tag", None)) != "grid":
            return super()._promote_untradeable_tail_to_full_exit(
                pair, trade, current_exit_rate, min_stake, adjustment)
        requested, tag, as_tuple = self._split_position_adjustment(adjustment)
        if requested is None or requested >= 0:
            return adjustment
        stake = float(trade.stake_amount)
        amount = float(trade.amount)
        if stake <= 0 or amount <= 0:
            return adjustment
        lots = trade.get_custom_data("grid_lots", {}) or {}
        if (len(lots) == 1 and tag == f"grid_tp_{next(iter(lots))}"
                and int(trade.get_custom_data("grid_entry_count", 1)) < self.GRID_MAX_ENTRIES):
            # Last active layer, with rebuilding capacity: preserve the existing
            # 1% campaign seed deliberately, not by exact float equality.
            requested = -stake * 0.99
        exchange = getattr(getattr(self, "dp", None), "_exchange", None)
        if exchange is not None and current_exit_rate > 0:
            exit_amount = float(exchange.amount_to_contract_precision(pair, abs(float(
                FtPrecise(requested) * FtPrecise(amount) / FtPrecise(stake)))))
            remaining_notional = max(amount - exit_amount, 0.0) * current_exit_rate
            # Compare quote notional with quote notional (leverage=1), using
            # the existing stop/reserve buffer. This also clears both native
            # engine dust checks, which otherwise use different callback limits.
            minimum_notional = exchange.get_min_pair_stake_amount(
                pair, current_exit_rate, self.stoploss, 1.0)
            if minimum_notional and 0 < remaining_notional < minimum_notional:
                requested = -stake
        elif min_stake and 0 < stake - abs(requested) < min_stake:
            requested = -stake
        return (requested, tag) if as_tuple else requested



class BreakoutV17GridV16Score3LongOverextensionProfitFloorLiveFreqtrade(
    GridV16ExecutionParityMixin,
    _Score3LongProfitFloorStopAckWatchdogMixin,
    _Score3LongOverextensionProfitFloorMixin,
    BreakoutV17GridV16DynamicRiskBalancedResearchFreqtrade,
):
    """Dedicated LIVE strategy selected by the guarded GUI release path.

    The research mixin and its live-disable lock remain unchanged.  This class
    has a separate start path guarded by a fail-closed exchange-stop ACK
    watchdog. Entry signals, ranking, initial allocation, leverage and the
    Breakout signals remain inherited. Score 4/5 Breakout positions may extend
    from 20h to 36h under the inherited runner eligibility rules. Grid fill reconciliation, adjustment
    minimums and campaign-tail precision are repaired by the execution mixin.
    """

    RESEARCH_ONLY = False
    LIVE_ENABLED_WITH_STOP_REPLACE_ACK_WATCHDOG = True
    SPLIT_RUNNER_ENABLED = True
    STRATEGY_VERSION = (
        "breakout_v17_grid_v16_s3_long_overextension_profit_floor_"
        "live_ack_grid_execution_runner36_20261012"
    )

    def version(self) -> str:
        return self.STRATEGY_VERSION
