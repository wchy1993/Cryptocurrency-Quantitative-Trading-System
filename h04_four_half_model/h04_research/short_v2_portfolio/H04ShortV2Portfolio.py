"""Historical four-slot H04 portfolio with the frozen V2 short occupying the rotation slot."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from freqtrade.configuration import TimeRange
from freqtrade.data.history import load_pair_history
from freqtrade.enums import CandleType
from freqtrade.persistence import Trade

from H04RankingResearch import H04RankingResearch
from WeaknessRetestShort import BTC, WeaknessRetestShort, plan, read_plan
from h04_priority_four.legacy.QualityRotationRuntime import QualityRotationRuntime
from h04_priority_four.legacy.quantity_precision import representable_stake


def is_v2(tag):
    return isinstance(tag, str) and tag.startswith('cs1|')


class BenchmarkHistory:
    def __init__(self, frame):
        self.frame = frame

    def get_pair_dataframe(self, pair, timeframe, candle_type):
        if (pair, timeframe, candle_type) != (BTC, '1h', CandleType.FUTURES):
            raise ValueError('Unexpected informative market')
        return self.frame


class ShortSlot(QualityRotationRuntime):
    """Expose V2's closed signals to the existing same-coin merge and Recovery watchlist."""
    def __init__(self, owner):
        super().__init__(owner)
        self.strategy = WeaknessRetestShort(dict(owner.config))
        self.strategy.wallets = owner.wallets
        self.period = TimeRange.parse_timerange(owner.config['timerange'])
        benchmark = self.hourly(BTC)
        self.strategy.dp = BenchmarkHistory(benchmark)
        self.index = pd.DatetimeIndex(benchmark.date)
        self.book = {'times': self.index.as_unit('s').asi8}
        self.signals = {'entry_short': np.zeros((len(self.index), len(self.pairs)), dtype=bool)}
        self.selected = {}
        self.raw_folder = owner.study_output / 'short_v2_signals'
        self.raw_folder.mkdir(exist_ok=True)

    def hourly(self, pair):
        return load_pair_history(pair=pair, timeframe='1h', datadir=Path(self.owner.config['datadir']),
                                 data_format='feather', candle_type=CandleType.FUTURES, timerange=self.period,
                                 startup_candles=self.strategy.startup_candle_count)

    def populate_entry_trend(self, dataframe, metadata):
        pair = metadata['pair']
        raw = self.hourly(pair)
        features = self.strategy.populate_indicators(raw, metadata)
        entries = self.strategy.populate_entry_trend(features, metadata)
        offers = entries.loc[entries.enter_short.eq(1), ['date', 'enter_tag']]
        if offers.date.duplicated().any() or not offers.enter_tag.map(is_v2).all():
            raise ValueError('Invalid short signal book')
        stem = pair.replace('/', '_').replace(':', '_')
        offers.reset_index(drop=True).to_feather(self.raw_folder / (stem + '.feather'))
        rows = self.index.get_indexer(pd.DatetimeIndex(offers.date))
        if (rows < 0).any():
            raise ValueError('Missing BTC closed bar for a V2 offer')
        self.signals['entry_short'][rows, self.assets[pair]] = True
        frame = dataframe.copy()
        frame['enter_tag'] = frame.date.map(offers.set_index('date').enter_tag)
        frame['enter_long'] = 0
        frame['enter_short'] = frame.enter_tag.notna().astype(int)
        for row in frame.loc[frame.enter_short.eq(1)].itertuples():
            self.candidates.setdefault(int(row.date.timestamp()) + 3600, {})[pair] = row.enter_tag
        return frame

    def order_filled(self, pair, trade, order, current_time, **kwargs):
        if order.ft_order_side != trade.entry_side:
            return
        distance, _, _, _ = plan(read_plan(trade.enter_tag)[0])
        stop = trade.open_rate * (1 + distance)
        self.owner._arm_absolute_stop_on_filled_trade(trade, stop)
        trade.set_custom_data('rotation_initial_stop', stop)
        stamp, chosen = self.selected[pair]
        if stamp != int(current_time.timestamp()):
            raise ValueError('V2 fill has no current approval')
        with (self.owner.study_output / 'short_v2_fills.jsonl').open('a', encoding='utf-8') as stream:
            fields = dict(time=current_time.isoformat(), pair=pair, tag=trade.enter_tag, price=order.safe_price,
                          quantity=order.safe_amount, leverage=trade.leverage, stop=trade.stop_loss, **chosen)
            stream.write(json.dumps(fields, allow_nan=False) + '\n')

    def custom_stoploss(self, *args, **kwargs):
        return self.strategy.custom_stoploss(*args, **kwargs)

    def custom_exit(self, *args, **kwargs):
        return self.strategy.custom_exit(*args, **kwargs)


class H04ShortV2Portfolio(H04RankingResearch):
    def bot_start(self, **kwargs):
        super().bot_start(**kwargs)
        self.rotation = ShortSlot(self)

    def _component(self, tag):
        return 'rotation' if is_v2(tag) else super()._component(tag)

    def leverage(self, pair, current_time, current_rate, proposed_leverage, max_leverage, entry_tag, side, **kwargs):
        if not is_v2(entry_tag):
            return super().leverage(pair, current_time, current_rate, proposed_leverage, max_leverage, entry_tag, side, **kwargs)
        value = self.rotation.strategy.leverage(pair, current_time, current_rate, proposed_leverage, max_leverage, entry_tag, side, **kwargs)
        self._entry_leverages[(pair, int(current_time.timestamp()))] = value
        return value

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, min_stake, max_stake,
                            leverage, entry_tag, side, **kwargs):
        if not is_v2(entry_tag):
            return super().custom_stake_amount(pair, current_time, current_rate, proposed_stake, min_stake,
                                               max_stake, leverage, entry_tag, side, **kwargs)
        stamp = int(current_time.timestamp())
        slot = self.rotation
        if slot.candidates.get(stamp, {}).get(pair) != entry_tag or side != 'short':
            return 0.
        opened = Trade.get_trades_proxy(is_open=True)
        if len(opened) >= self.MAX_OPEN_TRADES or any(t.pair == pair or self._component(t.enter_tag) == 'rotation' for t in opened):
            return 0.
        # Preserve both the frozen V2 budget and the outer wallet's margin/quantity limits.
        shared_cap = self._capacity('rotation', current_time, leverage, pair, current_rate, initial=True)
        headroom = self._headroom_remaining(pair)
        maximum = min(max_stake, shared_cap, headroom * current_rate / leverage)
        raw = slot.strategy.custom_stake_amount(pair, current_time, current_rate, proposed_stake,
                                                min_stake, maximum, leverage, entry_tag, side, **kwargs)
        precision = lambda q: self.dp._exchange.amount_to_contract_precision(pair, q)
        stake, qty = representable_stake(min(headroom, raw * leverage / current_rate), current_rate, leverage,
                                         min_stake or 0., maximum, precision)
        if not stake:
            return 0.
        distance, _, atr, _ = plan(read_plan(entry_tag)[0])
        slot.plans[pair] = (current_rate * (1 + distance), atr, distance)
        slot.selected[pair] = (stamp, dict(pair_id=pair, amount=qty, side=-1, tradable_equity=self.wallets.get_total_stake_amount(),
                                           margin_cap=shared_cap, qty_headroom=headroom))
        return stake

    def _rotation_choice(self, current_time, requested_pair, current_rate):
        stamp, selected = self.rotation.selected.get(requested_pair, (None, None))
        if stamp == int(current_time.timestamp()):
            return dict(selected, pair=requested_pair)
        return None

    def confirm_trade_entry(self, pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side, **kwargs):
        if is_v2(entry_tag) and not self.rotation.strategy.confirm_trade_entry(
                pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side, **kwargs):
            return False
        return super().confirm_trade_entry(pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side, **kwargs)

    def min_roi_reached_entry(self, trade, trade_dur, current_time):
        if is_v2(trade.enter_tag):
            return self.rotation.strategy.min_roi_reached_entry(trade, trade_dur, current_time)
        return super().min_roi_reached_entry(trade, trade_dur, current_time)
