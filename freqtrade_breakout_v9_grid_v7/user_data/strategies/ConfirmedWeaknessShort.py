"""Independent short-only Binance USD-M strategy. All entry inputs are completed candles."""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from freqtrade.enums import CandleType
from freqtrade.data.history import load_pair_history
from freqtrade.strategy import IStrategy, stoploss_from_absolute

BTC = 'BTC/USDT:USDT'
MARKET_SETUPS = {'down_break', 'bear_retest', 'impulse_break'}


def fresh_break(close, low, hours):
    boundary = low.shift().rolling(hours).min()
    below = close < boundary
    return below & ~below.shift(fill_value=False)


def entry_signal(frame, setup, benchmark=None, funding=None):
    c, h, l, v = (frame[k] for k in ('close', 'high', 'low', 'volume'))
    previous = c.shift()
    tr = pd.concat([h-l, (h-previous).abs(), (l-previous).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/24, adjust=False, min_periods=24).mean()
    dollar = c*v
    day = dollar.rolling(24).sum()
    location = (c-l)/(h-l).replace(0, np.nan)
    slow, fast = c.rolling(168).mean(), c.rolling(48).mean()
    if setup in MARKET_SETUPS:
        index = pd.DatetimeIndex(frame.date)
        market = benchmark.drop_duplicates('date').set_index('date').close.sort_index()
        weak_btc = pd.Series((market < market.rolling(168).mean()).reindex(index).to_numpy(), index=frame.index).eq(True)
    if setup == 'failed_high':
        peak = h.shift().rolling(72).max()
        offer = ((h>peak) & (c<peak) & (c<frame.open) & (location<=.4)
                 & (h-l.shift().rolling(24).min() >= 4*atr.shift()))
    elif setup == 'pump_unwind':
        impulse = h.shift().rolling(12).max()/l.shift().rolling(72).min()-1
        offer = (impulse>=.12) & fresh_break(c,l,6)
    elif setup == 'crowded_unwind':
        times = pd.DataFrame({'end': pd.DatetimeIndex(frame.date).as_unit('ns') + pd.Timedelta(hours=1)})
        recorded = funding[['date','open']].dropna().drop_duplicates('date').sort_values('date').copy()
        recorded['date'] = pd.DatetimeIndex(recorded.date).as_unit('ns')
        recent = pd.merge_asof(times, recorded, left_on='end', right_on='date', direction='backward',
                               allow_exact_matches=False, tolerance=pd.Timedelta(hours=12))
        offer = fresh_break(c,l,6) & (recent.open.to_numpy()>=.0005)
    elif setup == 'bear_retest':
        touched = (h>=fast).shift(fill_value=False).rolling(8).max().eq(1)
        offer = weak_btc & (fast<slow) & touched & fresh_break(c,l,3)
    elif setup == 'down_break':
        offer = weak_btc & (c<slow) & fresh_break(c,l,24)
    elif setup == 'compression':
        width = (h.rolling(24).max()-l.rolling(24).min()) / c
        coiled = width.shift() <= .8*width.shift().rolling(168).median()
        offer = coiled & (fast<slow) & fresh_break(c,l,24) & (v>=1.25*v.shift().rolling(24).median())
    elif setup == 'impulse_break':
        relative = pd.Series(market.pct_change(24).reindex(index).to_numpy(),index=frame.index)
        offer = (fresh_break(c,l,168) & (v>=2*v.shift().rolling(24).median()) & (location<=.25)
                 & (c.pct_change(24)<relative))
    else:
        raise ValueError(f'Unknown short setup {setup}')
    history = c.notna().rolling(720, min_periods=720).sum().eq(720)
    eligible = history & (day>=5e6) & (v>0) & (atr>0) & (c>0)
    capacity = np.minimum(.05*day/1440, .025*dollar/60)
    return offer.fillna(False) & eligible, atr, capacity


@lru_cache(maxsize=4096)
def plan(tag):
    if not tag or not tag.startswith('cs1|'):
        return None
    try:
        _, distance, close, atr, capacity = tag.split('|')
        values = tuple(map(float,(distance,close,atr,capacity)))
    except (TypeError, ValueError):
        return None
    if not all(np.isfinite(x) and x>0 for x in values) or not .012<=values[0]<=.06:
        return None
    return values


class ConfirmedWeaknessShort(IStrategy):
    INTERFACE_VERSION = 3
    can_short = True
    timeframe = '1h'
    startup_candle_count = 720
    process_only_new_candles = True
    stoploss = -.65
    use_custom_stoploss = True
    minimal_roi = {}
    use_custom_roi = True
    use_exit_signal = True
    position_adjustment_enable = False
    trailing_stop = False
    ignore_buying_expired_candle_after = 30
    order_types = {'entry':'market', 'exit':'market', 'stoploss':'market',
                   'stoploss_on_exchange':True, 'stoploss_on_exchange_interval':60}

    def __init__(self, config):
        super().__init__(config)
        mode = getattr(config.get('runmode'), 'value', config.get('runmode'))
        self.historical = mode == 'backtest'
        trial = config.get('short_research_trial')
        if trial and not self.historical:
            raise ValueError('Research variants require backtest mode')
        rule = trial or json.loads(Path(__file__).with_name('confirmed_short_rule.json').read_bytes())
        self.setup, self.exit_rule = rule['setup'], rule['exit']
        if self.exit_rule not in ('bracket','channel'):
            raise ValueError('Unknown short exit rule')
        self.top_n = int(config.get('short_pool_size',0))
        self.ranks = None
        self.funding_cache = {}
        self.members, self.ranked_day, self.last_attempt = set(), None, None
        if self.top_n and self.historical:
            self.ranks = pd.read_parquet(config['short_rank_file'])
        if self.top_n and not self.historical and config['exchange']['name']!='binance':
            raise ValueError('Daily quote turnover is defined for Binance USD-M')
        self.blocked = [(pd.Timestamp(x['start_utc']),pd.Timestamp(x['end_utc'])) for x in
                        config.get('research_live_conditions',{}).get('blocked_entry_intervals',[])]

    def informative_pairs(self):
        return [(BTC,'1h',CandleType.FUTURES)] if self.setup in MARKET_SETUPS else []

    def _funding(self,pair,decision):
        if self.historical:
            return load_pair_history(pair=pair,timeframe='1h',datadir=Path(self.config['datadir']),
                    data_format=self.config.get('dataformat_ohlcv','feather'),candle_type=CandleType.FUNDING_RATE,
                    fill_up_missing=False)
        cached=self.funding_cache.get(pair)
        if cached is None or cached[0]!=decision:
            end=int(pd.Timestamp(decision).timestamp()*1000)-1
            empty=pd.DataFrame({'date':pd.DatetimeIndex([],tz='UTC'),'open':pd.Series(dtype=float)})
            try:
                response=requests.get('https://fapi.binance.com/fapi/v1/fundingRate',params=dict(
                    symbol=self.dp.market(pair)['id'],startTime=end-24*3600_000+1,endTime=end,limit=100),timeout=8)
                response.raise_for_status()
                rows=response.json()
                frame=pd.DataFrame({'date':pd.to_datetime([x['fundingTime'] for x in rows],unit='ms',utc=True).floor('h'),
                                    'open':[float(x['fundingRate']) for x in rows]}) if rows else empty
            except (requests.RequestException,ValueError,KeyError,TypeError):
                return empty
            self.funding_cache[pair]=(decision,frame)
        return self.funding_cache[pair][1]

    def bot_loop_start(self, current_time, **kwargs):
        if self.historical or not self.top_n:
            return
        day = pd.Timestamp(current_time).floor('D')
        if self.ranked_day == day or (self.last_attempt and current_time-self.last_attempt<timedelta(minutes=1)):
            return
        self.last_attempt = current_time
        previous = day - pd.Timedelta(days=1)
        start_ms, end_ms = int(previous.timestamp()*1000), int(day.timestamp()*1000)-1
        def one(pair):
            market = self.dp.market(pair)
            if int(market['info']['onboardDate'])>start_ms:
                return pair, 0.
            response=requests.get('https://fapi.binance.com/fapi/v1/klines',params=dict(symbol=market['id'],
                                  interval='1d',startTime=start_ms,endTime=end_ms,limit=1),timeout=8)
            response.raise_for_status()
            rows=response.json()
            if not rows:
                return pair,0.
            bar=rows[0]
            if int(bar[0])!=start_ms or int(bar[6])!=end_ms:
                raise ValueError(f'Partial daily turnover for {pair}')
            return pair,float(bar[7])
        try:
            with ThreadPoolExecutor(max_workers=6) as pool:
                quotes = list(pool.map(one,self.dp.current_whitelist()))
        except (requests.RequestException, ValueError, KeyError, TypeError):
            return  # All fresh entries require ranked_day to match the current UTC date.
        ranked = sorted(((p,q) for p,q in quotes if np.isfinite(q) and q>0),key=lambda x:(-x[1],x[0]))
        self.members = {p for p,_ in ranked[:self.top_n]}
        self.ranked_day = day

    def populate_indicators(self, dataframe, metadata):
        pair = metadata['pair']
        benchmark = self.dp.get_pair_dataframe(pair=BTC, timeframe='1h', candle_type=CandleType.FUTURES) if self.setup in MARKET_SETUPS else None
        funding = self._funding(pair,dataframe.date.iloc[-1]+pd.Timedelta(hours=1)) if self.setup=='crowded_unwind' else None
        signal, atr, capacity = entry_signal(dataframe, self.setup, benchmark, funding)
        if self.ranks is not None:
            days = (pd.DatetimeIndex(dataframe.date) + pd.Timedelta(hours=1)).floor('D')
            signal &= self.ranks[pair].reindex(days).le(self.top_n).to_numpy()
        dataframe['short_offer'] = signal
        dataframe['entry_plan'] = None
        for ix,c,a,cap in zip(dataframe.index[signal],dataframe.close[signal],atr[signal],capacity[signal]):
            distance = np.clip(2.5*a/c,.012,.06)
            dataframe.at[ix,'entry_plan'] = f'cs1|{distance:.11g}|{c:.11g}|{a:.11g}|{cap:.11g}'
        dataframe['cover_channel'] = dataframe.close > dataframe.high.shift().rolling(24).max()
        return dataframe

    def populate_entry_trend(self, dataframe, metadata):
        dataframe['enter_long'] = 0
        dataframe['enter_short'] = dataframe.short_offer.astype(int)
        dataframe['enter_tag'] = dataframe.entry_plan
        return dataframe

    def populate_exit_trend(self, dataframe, metadata):
        dataframe['exit_long'] = 0
        dataframe['exit_short'] = dataframe.cover_channel.astype(int) if self.exit_rule=='channel' else 0
        return dataframe

    def leverage(self, pair, current_time, current_rate, proposed_leverage, max_leverage, entry_tag, side, **kwargs):
        return min(10.,max_leverage)

    def _notional(self, order_plan):
        distance, _, _, capacity = order_plan
        equity = self.wallets.get_total_stake_amount()
        fee = float(self.config.get('fee',.0008))
        return min(equity, capacity, .015*equity/(distance+fee*(2+distance)))

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, min_stake, max_stake, leverage, entry_tag, side, **kwargs):
        order_plan = plan(entry_tag)
        if not order_plan or side!='short':
            return 0.
        stake=min(max_stake,self._notional(order_plan)/leverage)
        return stake if stake>=(min_stake or 0.) else 0.

    def confirm_trade_entry(self, pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side, **kwargs):
        order_plan = plan(entry_tag)
        if side!='short' or not order_plan or any(a<=current_time<b for a,b in self.blocked):
            return False
        if self.top_n and not self.historical and (self.ranked_day != pd.Timestamp(current_time).floor('D') or pair not in self.members):
            return False
        _,close,atr,_ = order_plan
        return abs(rate-close)<=.5*atr and amount*rate<=self._notional(order_plan)*(1+1e-8)

    def custom_stoploss(self, pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs):
        if not after_fill:
            return None
        info=plan(trade.enter_tag)
        if info is None:
            raise ValueError('Filled short lacks its risk plan')
        stop_price=trade.open_rate*(1+info[0])
        return stoploss_from_absolute(stop_price,current_rate,is_short=True,leverage=trade.leverage)

    def custom_roi(self, pair, trade, current_time, trade_duration, entry_tag, side, **kwargs):
        info=plan(entry_tag)
        if self.exit_rule=='bracket' and info:
            return trade.calc_profit_ratio(trade.open_rate*(1-1.5*info[0]))
        return None

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        hours=48 if self.exit_rule=='bracket' else 72
        return 'time_exit' if current_time-trade.open_date_utc>=timedelta(hours=hours) else None
