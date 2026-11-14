"""Frozen retained impulse signal math only; no trading or risk inheritance."""

from __future__ import annotations

from typing import Any

import numpy as np

import pandas as pd

from pandas import DataFrame, Series



def _ema(values: Series, period: int) -> Series:
    """Match crypto_scalper.indicators.ema (seeded from the first value)."""

    return values.astype(float).ewm(span=period, adjust=False).mean()


def _atr(dataframe: DataFrame, period: int) -> Series:
    """Match crypto_scalper.indicators.atr (Wilder alpha, adjust=False)."""

    previous_close = dataframe["close"].shift(1).fillna(dataframe["close"])
    true_range = pd.concat(
        (
            dataframe["high"] - dataframe["low"],
            (dataframe["high"] - previous_close).abs(),
            (dataframe["low"] - previous_close).abs(),
        ),
        axis=1,
    ).max(axis=1)
    return true_range.ewm(alpha=1.0 / period, adjust=False).mean()


def _efficiency_ratio(values: Series, lookback: int) -> Series:
    displacement = values - values.shift(lookback)
    path = values.diff().abs().rolling(lookback, min_periods=lookback).sum()
    return displacement / path.replace(0.0, np.nan)


def _causal_signal_cap(
    signal: Series,
    dates: Series,
    daily_limit: int,
    minimum_bar_gap: int = 0,
) -> Series:
    """Apply the frozen per-symbol cap without looking past the current row."""

    accepted = np.zeros(len(signal), dtype=np.int8)
    counts: dict[Any, int] = {}
    last_index = -10**12
    for position, enabled in enumerate(signal.fillna(False).astype(bool).to_numpy()):
        if not enabled:
            continue
        day = pd.Timestamp(dates.iloc[position]).date()
        if position - last_index < minimum_bar_gap:
            continue
        if counts.get(day, 0) >= daily_limit:
            continue
        accepted[position] = 1
        counts[day] = counts.get(day, 0) + 1
        last_index = position
    return Series(accepted, index=signal.index, dtype=np.int8)


def _clip_ratio(values: Series, scale: float) -> Series:
    return (values / scale).clip(lower=-2.0, upper=2.0)


class LegacyBase(object):

    BO_CAPTURE_CONFIRMED_FLOOR_1 = 0.25

    BO_CAPTURE_CONFIRMED_FLOOR_2 = 1.0

    BO_CAPTURE_CONFIRMED_TRIGGER_1 = 3.0

    BO_CAPTURE_CONFIRMED_TRIGGER_2 = 4.0

    BO_CONTINUATION_EFFICIENCY_MAX = 0.55

    BO_CONTINUATION_EFFICIENCY_MIN = 0.25

    BO_CONTINUATION_EMA55_ATR_MAX = 3.0

    BO_CONTINUATION_EMA55_ATR_MIN = 1.5

    BO_CONTINUATION_MARKET_EFFICIENCY_MAX = 0.4

    BO_CONTINUATION_VOLUME_MAX = 1.5

    BO_EXTREME_SHORT_MIN_SESSION_MOVE = 0.15

    BO_LATE_SHORT_MAX_QUALITY = 1.12

    BO_LATE_SHORT_MAX_VOLUME_RATIO = 1.1

    BO_LATE_SHORT_MIN_SESSION_MOVE = 0.06

    BO_LATE_SHORT_MIN_TREND_AGE = 20

    BO_LONG_BREADTH_ACCELERATION_MAX = 0.1

    BO_LONG_CONFIRMED_FLOOR_1 = 0.5

    BO_LONG_CONFIRMED_FLOOR_2 = 1.0

    BO_LONG_CONFIRMED_TRIGGER_1 = 5.0

    BO_LONG_CONFIRMED_TRIGGER_2 = 6.5

    BO_LONG_K = 0.7

    BO_LOOKBACK_DAYS = 5

    BO_LOW_MAX_LEVERAGE = 5.0

    BO_LOW_MAX_LEVERAGE_THRESHOLD = 10.0

    BO_MAX_HOLD_MINUTES = 1200

    BO_MAX_NOTIONAL = 9.0

    BO_MAX_RISK = 0.1

    BO_MIN_SCORE = 2

    BO_RUNNER_ARMED_FLOOR_FRACTION = 0.5

    BO_RUNNER_MAX_HOLD_MINUTES = 2160

    BO_RUNNER_MIN_DIRECTIONAL_BREADTH = 0.0

    BO_RUNNER_MIN_EMA55_ATR = 1.5

    BO_RUNNER_MIN_EMA_SPREAD_ATR = 0.5

    BO_RUNNER_MIN_FLOOR_R = 1.0

    BO_RUNNER_MIN_R = 2.0

    BO_RUNNER_MIN_RETURN_8H = -0.03

    BO_RUNNER_MIN_SCORE = 4

    BO_RUNNER_MOMENTUM_MARKET_EFFICIENCY = 0.4

    BO_RUNNER_MOMENTUM_RETURN_4H = 0.02

    BO_RUNNER_PROTECT_ARMED_PROFIT = False

    BO_SHORT_K = 0.6

    BO_SHORT_MARKET_EFFICIENCY_MAX = 0.35

    BO_SHORT_SPLIT_FLOOR_1_R = -0.55

    BO_SHORT_SPLIT_FLOOR_2_R = 0.0

    BO_SHORT_SPLIT_TRIGGER_1_R = 1.5

    BO_SHORT_SPLIT_TRIGGER_2_R = 3.0

    BO_STOP_ATR = 0.77

    BO_TAKE_PROFIT_R = 60.0

    BO_V12_LONG_SLEEVE_MAX_MARKET_RETURN_24H = 0.01

    BO_V12_LONG_SLEEVE_MAX_RETURN = -0.1

    BO_V12_LONG_SLEEVE_MIN_LOSSES = 4

    BO_V12_LONG_SLEEVE_MIN_SYMBOL_RETURN_4H = 0.06

    BO_V12_LONG_SLEEVE_SCALE = 0.35

    BO_V12_LONG_SLEEVE_WINDOW = 6

    BO_V12_MATURE_BULL_CHASE_MAX_BREADTH_CHANGE_4H = 0.05

    BO_V12_MATURE_BULL_CHASE_MIN_PERSISTENCE = 0.75

    BO_V12_MATURE_BULL_CHASE_MIN_REGIME = 0.2

    BO_V12_MATURE_BULL_CHASE_MIN_SYMBOL_RETURN_4H = 0.04

    BO_V12_MATURE_BULL_CHASE_SCALE = 0.6

    BO_V12_SHORT_SLEEVE_MAX_RETURN = -0.2

    BO_V12_SHORT_SLEEVE_MIN_LOSSES = 3

    BO_V12_SHORT_SLEEVE_MIN_LOW_OPPORTUNITY = 0.5

    BO_V12_SHORT_SLEEVE_SCALE = 0.35

    BO_V12_SHORT_SLEEVE_WINDOW = 3

    V16_CONFIRM_TIMEFRAME = '15m'

    V16_ENABLE_NO_FOLLOW_EXIT = True

    V16_ENABLE_WATCH_PROFIT_FLOOR = True

    V16_NO_FOLLOW_STAGE1_CURRENT_R = -0.45

    V16_NO_FOLLOW_STAGE1_MAX_R = 0.0

    V16_NO_FOLLOW_STAGE1_MINUTES = 15

    V16_NO_FOLLOW_STAGE2_CURRENT_R = -0.6

    V16_NO_FOLLOW_STAGE2_MAX_R = 0.1

    V16_NO_FOLLOW_STAGE2_MINUTES = 30

    V16_NO_FOLLOW_WINDOW_MINUTES = 60

    V16_REJECT_SHORT_EXHAUSTION = False

    V16_SHORT_CLOSE_FROM_EXTREME_MAX = 0.2

    V16_SHORT_EXHAUSTION_RISK_SCALE = 1.0

    V16_SHORT_LAST15_SHARE_MIN = 0.15

    V16_SHORT_REJECTION_MAX = 0.16

    V16_WATCH_CLOSE_FROM_EXTREME_MAX = 0.25

    V16_WATCH_HOUR_DIRECTIONAL_RETURN_MAX = 0.01

    V16_WATCH_MIN_DIRECTIONAL_QUARTERS = 4

    V16_WATCH_PROFIT_FLOOR_R = 0.1

    V16_WATCH_PROFIT_FLOOR_TRIGGER_R = 1.25

    V17_WATCH_REJECT_SCORES = (2, 4, 5)

    @staticmethod
    def _daily_dual_range(dataframe: DataFrame, lookback: int) -> Series:
        day = dataframe["date"].dt.floor("D")
        daily = (
            dataframe.assign(_day=day)
            .groupby("_day", sort=True)
            .agg(
                day_high=("high", "max"),
                day_low=("low", "min"),
                day_close=("close", "last"),
            )
        )
        prior_high = (
            daily["day_high"].shift(1).rolling(lookback, min_periods=lookback).max()
        )
        prior_high_close = (
            daily["day_close"]
            .shift(1)
            .rolling(lookback, min_periods=lookback)
            .max()
        )
        prior_low_close = (
            daily["day_close"]
            .shift(1)
            .rolling(lookback, min_periods=lookback)
            .min()
        )
        prior_low = (
            daily["day_low"].shift(1).rolling(lookback, min_periods=lookback).min()
        )
        dual_range = pd.concat(
            (
                prior_high - prior_low_close,
                prior_high_close - prior_low,
            ),
            axis=1,
        ).max(axis=1)
        return day.map(dual_range)


    @staticmethod
    def _regime_score(dataframe: DataFrame, side: float) -> Series:
        directional_breadth = (
            dataframe["breadth"]
            if side > 0
            else 1.0 - dataframe["breadth"]
        )
        return (
            0.18 * _clip_ratio(side * dataframe["btc_return_4h"], 0.01)
            + 0.14 * _clip_ratio(side * dataframe["eth_return_4h"], 0.012)
            + 0.18 * _clip_ratio(directional_breadth - 0.5, 0.20)
            + 0.12
            * _clip_ratio(side * dataframe["breadth_change_4h"], 0.10)
            + 0.18 * _clip_ratio(side * dataframe["symbol_return_4h"], 0.02)
            + 0.12
            * _clip_ratio(side * dataframe["symbol_efficiency_12h"], 0.25)
            + 0.08
            * _clip_ratio(side * dataframe["symbol_ema55_atr"], 2.0)
        )


    def _populate_breakout(self, dataframe: DataFrame) -> DataFrame:
        dataframe["session_open"] = dataframe.groupby(
            dataframe["date"].dt.floor("D")
        )["open"].transform("first")
        dataframe["dual_range"] = self._daily_dual_range(
            dataframe, self.BO_LOOKBACK_DAYS
        )
        dataframe["upper_band"] = (
            dataframe["session_open"] + self.BO_LONG_K * dataframe["dual_range"]
        )
        dataframe["lower_band"] = (
            dataframe["session_open"] - self.BO_SHORT_K * dataframe["dual_range"]
        )

        long_cross = (
            (dataframe["close"].shift(1) <= dataframe["upper_band"])
            & (dataframe["close"] > dataframe["upper_band"])
        )
        short_cross = (
            (dataframe["close"].shift(1) >= dataframe["lower_band"])
            & (dataframe["close"] < dataframe["lower_band"])
        )
        candle_range = (dataframe["high"] - dataframe["low"]).clip(
            lower=1e-12
        )
        average_volume = (
            dataframe["volume"]
            .shift(1)
            .rolling(20, min_periods=1)
            .mean()
            .clip(lower=1e-12)
        )
        dataframe["bo_volume_ratio"] = dataframe["volume"] / average_volume
        dataframe["bo_body_atr"] = (
            dataframe["close"] - dataframe["open"]
        ).abs() / dataframe["atr"].clip(lower=1e-12)
        close_position = (
            dataframe["close"] - dataframe["low"]
        ) / candle_range
        dataframe["bo_long_close_position"] = close_position
        dataframe["bo_short_close_position"] = 1.0 - close_position
        dataframe["bo_long_alignment"] = (
            dataframe["close"] - dataframe["ema48"]
        ) / dataframe["atr"].clip(lower=1e-12)
        dataframe["bo_short_alignment"] = -dataframe["bo_long_alignment"]
        dataframe["bo_range_atr"] = dataframe["dual_range"] / dataframe[
            "atr"
        ].clip(lower=1e-12)
        dataframe["bo_long_extension"] = (
            dataframe["close"] - dataframe["upper_band"]
        ) / dataframe["atr"].clip(lower=1e-12)
        dataframe["bo_short_extension"] = (
            dataframe["lower_band"] - dataframe["close"]
        ) / dataframe["atr"].clip(lower=1e-12)

        def quality(
            volume: Series,
            body: Series,
            close_pos: Series,
            alignment: Series,
            extension: Series,
        ) -> Series:
            return (
                0.30 * volume.clip(lower=0.0, upper=3.0)
                + 0.25 * body.clip(lower=0.0, upper=2.0)
                + 0.20 * close_pos.clip(lower=0.0, upper=1.0)
                + 0.15 * (alignment.clip(lower=-1.0) + 1.0).clip(
                    lower=0.0, upper=2.0
                )
                + 0.10 * extension.clip(lower=0.0, upper=1.5)
            )

        dataframe["bo_long_quality"] = quality(
            dataframe["bo_volume_ratio"],
            dataframe["bo_body_atr"],
            dataframe["bo_long_close_position"],
            dataframe["bo_long_alignment"],
            dataframe["bo_long_extension"],
        )
        dataframe["bo_short_quality"] = quality(
            dataframe["bo_volume_ratio"],
            dataframe["bo_body_atr"],
            dataframe["bo_short_close_position"],
            dataframe["bo_short_alignment"],
            dataframe["bo_short_extension"],
        )

        context_ready = dataframe[
            [
                "breadth",
                "market_efficiency",
                "btc_return_4h",
                "eth_return_4h",
                "symbol_efficiency_12h",
                "symbol_ema55_atr",
            ]
        ].notna().all(axis=1)
        long_breadth = dataframe["breadth"]
        short_breadth = 1.0 - dataframe["breadth"]
        dataframe["bo_regime_long"] = self._regime_score(dataframe, 1.0)
        dataframe["bo_regime_short"] = self._regime_score(dataframe, -1.0)

        long_gate = (
            long_cross
            & context_ready
            & (dataframe["bo_long_quality"] >= 1.8)
            & (dataframe["bo_body_atr"] >= 1.7)
            & (dataframe["bo_long_extension"] >= 0.7)
            & (dataframe["bo_range_atr"].between(0.0, 5.5))
            & (long_breadth.between(0.0, 1.0))
            & (dataframe["btc_return_4h"] <= 0.02)
            & (dataframe["eth_return_4h"] <= 0.015)
        )
        short_gate = (
            short_cross
            & context_ready
            & (dataframe["bo_short_quality"] >= 1.0)
            & (dataframe["bo_short_extension"] >= 0.25)
            & (dataframe["bo_range_atr"].between(0.0, 7.5))
            & (short_breadth.between(0.7, 1.0))
            & (-dataframe["btc_return_4h"] <= 0.02)
        )
        combined_gate = long_gate | short_gate
        capped = _causal_signal_cap(
            combined_gate, dataframe["date"], daily_limit=2
        ).astype(bool)
        long_gate &= capped
        short_gate &= capped

        long_score = (
            (dataframe["bo_long_quality"] <= 2.4).astype(int)
            + (dataframe["bo_body_atr"] >= 2.8).astype(int)
            + (dataframe["bo_volume_ratio"] >= 2.0).astype(int)
            + (dataframe["bo_long_extension"] <= 2.6).astype(int)
            + (long_breadth <= 0.84).astype(int)
        )
        short_score = (
            (dataframe["bo_short_quality"] >= 1.05).astype(int)
            + (dataframe["bo_body_atr"] >= 0.5).astype(int)
            + (dataframe["bo_volume_ratio"] >= 2.0).astype(int)
            + (dataframe["bo_short_extension"] <= 0.32).astype(int)
            + (short_breadth <= 0.86).astype(int)
        )
        dataframe["bo_score"] = np.where(long_gate, long_score, short_score)
        dataframe["bo_regime"] = np.where(
            long_gate,
            dataframe["bo_regime_long"],
            dataframe["bo_regime_short"],
        )
        directional_ema55 = np.where(
            long_gate,
            dataframe["symbol_ema55_atr"],
            -dataframe["symbol_ema55_atr"],
        )

        base_risk = np.where(
            (dataframe["bo_regime"] >= 0.25) & (directional_ema55 >= 0.5),
            0.03366,
            np.where(
                dataframe["bo_regime"] < 0.15,
                0.015147 * 0.35,
                0.015147,
            ),
        )
        score = dataframe["bo_score"].astype(int)
        side_base = np.where(long_gate, 1.05, 0.90)
        confidence_factor = np.where(
            score >= 4,
            1.30,
            np.where(score <= 1, 0.45, 1.0),
        )
        short_score_factor = score.map(
            {0: 1.0, 1: 0.5, 2: 1.0, 3: 0.85, 4: 1.1, 5: 2.6}
        ).fillna(1.0)
        allocation = np.where(long_gate, 1.0, short_score_factor)
        v7_multiplier = np.minimum(side_base * confidence_factor, 2.0)
        adjusted_multiplier = np.minimum(v7_multiplier * allocation, 3.0)
        final_side_risk = np.where(long_gate, 0.90, 1.0)
        dataframe["bo_risk_pct"] = np.minimum(
            base_risk * adjusted_multiplier * final_side_risk,
            self.BO_MAX_RISK,
        )
        dataframe["bo_capture"] = (
            short_gate & score.between(3, 4)
        ).astype(int)
        dataframe["bo_long_floor"] = (
            long_gate & (score == 4)
        ).astype(int)
        dataframe["bo_entry_long"] = long_gate.astype(int)
        dataframe["bo_entry_short"] = short_gate.astype(int)
        dataframe["bo_entry"] = (
            dataframe["bo_entry_long"] | dataframe["bo_entry_short"]
        ).astype(int)
        return dataframe


class LegacyQuality(LegacyBase):

    def _populate_breakout(self, dataframe: DataFrame) -> DataFrame:
        dataframe = LegacyBase._populate_breakout(
            self, dataframe
        )
        weak = dataframe["bo_entry"].astype(bool) & (
            dataframe["bo_score"] < self.BO_MIN_SCORE
        )
        controlled_continuation = (
            dataframe["bo_entry_short"].astype(bool)
            & (dataframe["bo_score"] == 2)
            & (
                dataframe["market_efficiency"]
                <= self.BO_CONTINUATION_MARKET_EFFICIENCY_MAX
            )
            & (
                dataframe["bo_volume_ratio"]
                <= self.BO_CONTINUATION_VOLUME_MAX
            )
            & (
                -dataframe["symbol_efficiency_12h"]
            ).between(
                self.BO_CONTINUATION_EFFICIENCY_MIN,
                self.BO_CONTINUATION_EFFICIENCY_MAX,
            )
            & (
                -dataframe["symbol_ema55_atr"]
            ).between(
                self.BO_CONTINUATION_EMA55_ATR_MIN,
                self.BO_CONTINUATION_EMA55_ATR_MAX,
            )
        )
        crowded_short = (
            dataframe["bo_entry_short"].astype(bool)
            & (
                dataframe["market_efficiency"]
                > self.BO_SHORT_MARKET_EFFICIENCY_MAX
            )
            & ~controlled_continuation
        )
        rejected = weak | crowded_short
        dataframe.loc[rejected, "bo_entry_long"] = 0
        dataframe.loc[rejected, "bo_entry_short"] = 0
        dataframe.loc[rejected, "bo_entry"] = 0

        side_quality = np.where(
            dataframe["bo_entry_long"].astype(bool),
            dataframe["bo_long_quality"],
            dataframe["bo_short_quality"],
        )
        dataframe["bo_v10_rank"] = (
            dataframe["bo_range_atr"]
            - 0.08 * dataframe["bo_score"].astype(float)
            - 0.03 * pd.Series(side_quality, index=dataframe.index).astype(float)
            - 0.02 * dataframe["bo_regime"].clip(lower=-2.0, upper=2.0)
        )
        return dataframe


class LegacyBreadth(LegacyQuality):

    def _populate_breakout(self, dataframe: DataFrame) -> DataFrame:
        dataframe = super()._populate_breakout(dataframe)
        late_correlated_long = (
            dataframe["bo_entry_long"].astype(bool)
            & (dataframe["bo_score"] == 4)
            & (
                dataframe["breadth_change_4h"]
                > self.BO_LONG_BREADTH_ACCELERATION_MAX
            )
        )
        dataframe.loc[late_correlated_long, "bo_entry_long"] = 0
        dataframe.loc[late_correlated_long, "bo_entry"] = 0
        return dataframe


class LegacyLate(LegacyBreadth):

    @staticmethod
    def _consecutive_bars(condition: pd.Series) -> pd.Series:
        enabled = condition.fillna(False).astype(bool)
        groups = (~enabled).cumsum()
        return enabled.astype(int).groupby(groups).cumsum().astype(int)


    def _apply_breakout_quality_guard(self, dataframe: DataFrame) -> DataFrame:
        dataframe["bo_short_trend_age"] = self._consecutive_bars(
            dataframe["close"] < dataframe["fast_ema"]
        )
        dataframe["bo_directional_session_move"] = (
            dataframe["session_open"] - dataframe["close"]
        ) / dataframe["session_open"].clip(lower=1e-12)
        late_thin_score_two_short = (
            dataframe["bo_entry_short"].astype(bool)
            & (dataframe["bo_score"] == 2)
            & (
                dataframe["bo_short_trend_age"]
                >= self.BO_LATE_SHORT_MIN_TREND_AGE
            )
            & (
                dataframe["bo_directional_session_move"]
                >= self.BO_LATE_SHORT_MIN_SESSION_MOVE
            )
            & (
                dataframe["bo_volume_ratio"]
                <= self.BO_LATE_SHORT_MAX_VOLUME_RATIO
            )
            & (
                dataframe["bo_short_quality"]
                <= self.BO_LATE_SHORT_MAX_QUALITY
            )
        )
        dataframe["bo_v11_late_short_rejected"] = (
            late_thin_score_two_short.astype(int)
        )
        dataframe.loc[late_thin_score_two_short, "bo_entry_short"] = 0
        dataframe.loc[late_thin_score_two_short, "bo_entry"] = 0
        return dataframe


    def _populate_breakout(self, dataframe: DataFrame) -> DataFrame:
        dataframe = super()._populate_breakout(dataframe)
        return self._apply_breakout_quality_guard(dataframe)


class LegacyExtreme(LegacyLate):

    def _apply_breakout_quality_guard(
        self, dataframe: DataFrame
    ) -> DataFrame:
        dataframe = super()._apply_breakout_quality_guard(dataframe)
        extreme_score_two_short = (
            dataframe["bo_entry_short"].astype(bool)
            & (dataframe["bo_score"] == 2)
            & (
                dataframe["bo_directional_session_move"]
                >= self.BO_EXTREME_SHORT_MIN_SESSION_MOVE
            )
        )
        dataframe["bo_v11_extreme_short_rejected"] = (
            extreme_score_two_short.astype(int)
        )
        dataframe.loc[extreme_score_two_short, "bo_entry_short"] = 0
        dataframe.loc[extreme_score_two_short, "bo_entry"] = 0
        return dataframe


class LegacyPath(LegacyExtreme):

    @staticmethod
    def _v16_empty_columns(dataframe: DataFrame) -> DataFrame:
        defaults = {
            "v16_mtf_ready": 0,
            "v16_hour_return": np.nan,
            "v16_short_hour_directional_return": np.nan,
            "v16_long_hour_directional_return": np.nan,
            "v16_short_last15_share": np.nan,
            "v16_long_last15_share": np.nan,
            "v16_last15_volume_share": np.nan,
            "v16_short_last15_rejection": np.nan,
            "v16_long_last15_rejection": np.nan,
            "v16_short_close_from_extreme": np.nan,
            "v16_long_close_from_extreme": np.nan,
            "v16_short_directional_quarters": np.nan,
            "v16_long_directional_quarters": np.nan,
            "v16_short_first30_return": np.nan,
            "v16_short_last30_return": np.nan,
            "v16_long_first30_return": np.nan,
            "v16_long_last30_return": np.nan,
            "v16_short_exhaustion": 0,
            "v16_no_follow_watch": 0,
        }
        for column, value in defaults.items():
            if column not in dataframe.columns:
                dataframe[column] = value
        return dataframe


    @staticmethod
    def _v16_quarter_frame(raw: DataFrame) -> DataFrame:
        if raw is None or raw.empty:
            return DataFrame()
        source = raw[["date", "open", "high", "low", "close", "volume"]].copy()
        source["date"] = pd.to_datetime(source["date"], utc=True)
        source = source.sort_values("date").drop_duplicates("date", keep="last")
        source = source.loc[
            source["date"].dt.minute.isin((0, 15, 30, 45))
            & source["date"].dt.second.eq(0)
        ].copy()
        source["v16_hour"] = source["date"].dt.floor("h")
        source["v16_quarter"] = source["date"].dt.minute.floordiv(15) + 1

        pieces: list[DataFrame] = []
        for quarter in range(1, 5):
            piece = source.loc[source["v16_quarter"] == quarter].copy()
            piece = piece.rename(
                columns={
                    value: f"v16_q{quarter}_{value}"
                    for value in ("open", "high", "low", "close", "volume")
                }
            )
            pieces.append(
                piece[
                    ["v16_hour"]
                    + [
                        f"v16_q{quarter}_{value}"
                        for value in ("open", "high", "low", "close", "volume")
                    ]
                ]
            )

        merged = pieces[0]
        for piece in pieces[1:]:
            merged = merged.merge(piece, on="v16_hour", how="inner", validate="one_to_one")
        if merged.empty:
            return merged

        q_close = [merged[f"v16_q{q}_close"] for q in range(1, 5)]
        q_open = [merged[f"v16_q{q}_open"] for q in range(1, 5)]
        quarter_returns = [close / open_.clip(lower=1e-12) - 1.0 for close, open_ in zip(q_close, q_open)]
        progress = [
            q_close[0] / q_open[0].clip(lower=1e-12) - 1.0,
            q_close[1] / q_close[0].clip(lower=1e-12) - 1.0,
            q_close[2] / q_close[1].clip(lower=1e-12) - 1.0,
            q_close[3] / q_close[2].clip(lower=1e-12) - 1.0,
        ]
        absolute_quarter_return = sum(value.abs() for value in quarter_returns).clip(
            lower=1e-12
        )
        total_volume = sum(
            merged[f"v16_q{q}_volume"] for q in range(1, 5)
        ).clip(lower=1e-12)
        hour_high = pd.concat(
            [merged[f"v16_q{q}_high"] for q in range(1, 5)], axis=1
        ).max(axis=1)
        hour_low = pd.concat(
            [merged[f"v16_q{q}_low"] for q in range(1, 5)], axis=1
        ).min(axis=1)
        hour_range = (hour_high - hour_low).clip(lower=1e-12)
        q4_range = (
            merged["v16_q4_high"] - merged["v16_q4_low"]
        ).clip(lower=1e-12)
        hour_return = (
            merged["v16_q4_close"]
            / merged["v16_q1_open"].clip(lower=1e-12)
            - 1.0
        )

        result = DataFrame({"date": merged["v16_hour"]})
        result["v16_mtf_ready"] = 1
        result["v16_hour_return"] = hour_return
        result["v16_short_hour_directional_return"] = -hour_return
        result["v16_long_hour_directional_return"] = hour_return
        result["v16_short_last15_share"] = (
            -quarter_returns[3] / absolute_quarter_return
        )
        result["v16_long_last15_share"] = (
            quarter_returns[3] / absolute_quarter_return
        )
        result["v16_last15_volume_share"] = (
            merged["v16_q4_volume"] / total_volume
        )
        result["v16_short_last15_rejection"] = (
            merged["v16_q4_close"] - merged["v16_q4_low"]
        ) / q4_range
        result["v16_long_last15_rejection"] = (
            merged["v16_q4_high"] - merged["v16_q4_close"]
        ) / q4_range
        result["v16_short_close_from_extreme"] = (
            merged["v16_q4_close"] - hour_low
        ) / hour_range
        result["v16_long_close_from_extreme"] = (
            hour_high - merged["v16_q4_close"]
        ) / hour_range
        result["v16_short_directional_quarters"] = sum(
            (value < 0.0).astype(int) for value in progress
        )
        result["v16_long_directional_quarters"] = sum(
            (value > 0.0).astype(int) for value in progress
        )
        result["v16_short_first30_return"] = -(
            merged["v16_q2_close"]
            / merged["v16_q1_open"].clip(lower=1e-12)
            - 1.0
        )
        result["v16_short_last30_return"] = -(
            merged["v16_q4_close"]
            / merged["v16_q3_open"].clip(lower=1e-12)
            - 1.0
        )
        result["v16_long_first30_return"] = -result[
            "v16_short_first30_return"
        ]
        result["v16_long_last30_return"] = -result[
            "v16_short_last30_return"
        ]
        return result


    def _v16_mark_path_states(self, dataframe: DataFrame) -> DataFrame:
        ready = dataframe["v16_mtf_ready"].fillna(0).astype(int).eq(1)
        short = dataframe["bo_entry_short"].astype(bool)
        exhaustion = (
            short
            & ready
            & (
                dataframe["v16_short_last15_rejection"]
                <= float(self.V16_SHORT_REJECTION_MAX)
            )
            & (
                dataframe["v16_short_last15_share"]
                >= float(self.V16_SHORT_LAST15_SHARE_MIN)
            )
            & (
                dataframe["v16_short_close_from_extreme"]
                <= float(self.V16_SHORT_CLOSE_FROM_EXTREME_MAX)
            )
        )
        watch = (
            short
            & ready
            & (
                dataframe["v16_short_hour_directional_return"]
                <= float(self.V16_WATCH_HOUR_DIRECTIONAL_RETURN_MAX)
            )
            & (
                dataframe["v16_short_close_from_extreme"]
                <= float(self.V16_WATCH_CLOSE_FROM_EXTREME_MAX)
            )
            & (
                dataframe["v16_short_directional_quarters"]
                >= int(self.V16_WATCH_MIN_DIRECTIONAL_QUARTERS)
            )
        )
        dataframe["v16_short_exhaustion"] = exhaustion.astype(int)
        dataframe["v16_no_follow_watch"] = watch.astype(int)
        if self.V16_REJECT_SHORT_EXHAUSTION:
            dataframe.loc[exhaustion, "bo_entry_short"] = 0
            dataframe["bo_entry"] = (
                dataframe["bo_entry_long"].astype(bool)
                | dataframe["bo_entry_short"].astype(bool)
            ).astype(int)
        return dataframe


class LegacyImpulse(LegacyPath):

    def _v16_mark_path_states(self, dataframe: DataFrame) -> DataFrame:
        dataframe = super()._v16_mark_path_states(dataframe)
        rejected_scores = tuple(
            int(value) for value in self.V17_WATCH_REJECT_SCORES
        )
        rejected = (
            dataframe["bo_entry_short"].astype(bool)
            & dataframe["v16_no_follow_watch"].fillna(0).astype(int).eq(1)
            & dataframe["bo_score"].fillna(0).astype(int).isin(rejected_scores)
        )
        dataframe["v17_watch_rejected"] = rejected.astype(int)
        dataframe.loc[rejected, "bo_entry_short"] = 0
        dataframe["bo_entry"] = (
            dataframe["bo_entry_long"].astype(bool)
            | dataframe["bo_entry_short"].astype(bool)
        ).astype(int)
        return dataframe

