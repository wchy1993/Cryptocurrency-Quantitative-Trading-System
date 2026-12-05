"""Regression coverage for causality, one-slot minute accounting and dry-run loading."""
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from freqtrade.configuration import Configuration
from freqtrade.configuration.config_validation import validate_config_consistency
from freqtrade.persistence import LocalTrade
from freqtrade.resolvers import StrategyResolver
from ccxt import TICK_SIZE

from common import PROJECT, REFERENCE, STRATEGY, read_json
from accounting import confirm_native_stop
import sys
sys.path.insert(0,str(STRATEGY.parent))
from ConfirmedWeaknessShort import ConfirmedWeaknessShort, entry_signal, plan


def market_fixture():
    dates=pd.date_range('2023-01-01',periods=800,tz='UTC',freq='h')
    coin=pd.DataFrame(dict(date=dates,open=100.,high=101.,low=99.,close=100.,volume=20000.))
    benchmark=coin.copy()
    coin.loc[750,['open','high','low','close','volume']]=[100.,100.,95.,95.2,50000.]
    coin.loc[751,['open','high','low','close','volume']]=[95.,96.,91.,91.3,50000.]
    return coin,benchmark


def test_first_closed_break_requires_volume_and_relative_weakness():
    coin,btc=market_fixture()
    offer,atr,cap=entry_signal(coin,'impulse_break',btc)
    assert list(offer[offer].index)==[750]
    for data,col,value in [(coin,'volume',33000.),(coin,'close',98.),(btc,'close',92.)]:
        previous=data.at[750,col]
        data.at[750,col]=value
        assert not entry_signal(coin,'impulse_break',btc)[0].iat[750]
        data.at[750,col]=previous
    prefix=entry_signal(coin.iloc[:751],'impulse_break',btc.iloc[:751])
    for all_rows,sliced in zip((offer,atr,cap),prefix):
        pd.testing.assert_series_equal(all_rows.iloc[:751],sliced)
    assert not entry_signal(coin.iloc[200:],'impulse_break',btc)[0].any()


def test_budget_and_gap_at_confirmation():
    s=ConfirmedWeaknessShort({'runmode':'dry_run','fee':.0008})
    s.wallets=SimpleNamespace(get_total_stake_amount=lambda:3000.)
    tag='cs1|0.03|100|2|2000'
    now=pd.Timestamp('2025-02-01',tz='UTC')
    stake=s.custom_stake_amount('X',now,100,200,0,3000,10,tag,'short')
    assert stake==pytest.approx(.015*3000/(.03+.0008*2.03)/10)
    assert s.custom_stake_amount('X',now,100,200,0,3000,10,tag,'long')==0
    check=lambda amount,rate: s.confirm_trade_entry('X','market',amount,rate,'GTC',now,tag,'short')
    assert check(10,100.99)
    assert not check(10,101.01)
    assert not check(20,100)
    assert plan('cs1|nan|100|2|2000') is None


def test_daily_reserve_uses_complete_previous_day_and_expires(monkeypatch):
    s=ConfirmedWeaknessShort({'runmode':'dry_run','short_pool_size':1,'exchange':{'name':'binance'}})
    s.wallets=SimpleNamespace(get_total_stake_amount=lambda:3000.)
    s.dp=SimpleNamespace(current_whitelist=lambda:['A','B'],
                         market=lambda p:{'id':p,'info':{'onboardDate':'0'}})
    today=pd.Timestamp('2025-02-01',tz='UTC')
    def quotes(url,params,timeout):
        assert params['startTime']==int((today-timedelta(days=1)).timestamp()*1000)
        assert params['endTime']==int(today.timestamp()*1000)-1
        return SimpleNamespace(raise_for_status=lambda:None,
                json=lambda:[[params['startTime'],0,0,0,0,0,params['endTime'],4 if params['symbol']=='B' else 1]])
    monkeypatch.setattr('ConfirmedWeaknessShort.requests.get',quotes)
    s.bot_loop_start(today)
    def eligible(pair,day):
        return s.confirm_trade_entry(pair,'market',1,100,'GTC',day,'cs1|0.03|100|2|2000','short')
    assert eligible('B',today) and not eligible('A',today)
    tomorrow=today+timedelta(days=1)
    import requests
    def offline(*args,**kwargs):
        raise requests.ConnectionError()
    monkeypatch.setattr('ConfirmedWeaknessShort.requests.get',offline)
    s.bot_loop_start(tomorrow)
    assert not eligible('B',tomorrow)


def test_paper_config_resolves_frozen_strategy(monkeypatch):
    monkeypatch.chdir(PROJECT)
    config=Configuration.from_files(['config.confirmed-short.paper.json'])
    actual=StrategyResolver.load_strategy(config)
    validate_config_consistency(config)
    assert config['dry_run'] and config['dry_run_wallet']==3000 and config['max_open_trades']==1
    assert config['exchange']['pair_whitelist']==REFERENCE and actual.can_short
    assert config['fee']==.0008 and actual.timeframe=='1h' and config['timeframe_detail']=='1m'
    assert (actual.setup,actual.exit_rule)==tuple(read_json(STRATEGY.with_name('confirmed_short_rule.json')).values())
    with pytest.raises(ValueError,match='backtest mode'):
        ConfirmedWeaknessShort(dict(config,short_research_trial={'setup':'impulse_break','exit':'bracket'}))


def test_native_engine_persists_the_exact_post_fill_stop(monkeypatch):
    monkeypatch.chdir(PROJECT)
    config=Configuration.from_files(['config.confirmed-short.paper.json'])
    actual=StrategyResolver.load_strategy(config)
    trade=LocalTrade(pair='ETH/USDT:USDT',open_rate=100.,amount=2.,stake_amount=20.,is_short=True,
                     leverage=10.,price_precision=.01,precision_mode_price=TICK_SIZE,
                     enter_tag='cs1|0.03|100|1.2|2000',fee_open=.0008,fee_close=.0008)
    now=pd.Timestamp('2026-01-01',tz='UTC')
    trade.adjust_stop_loss(100.,actual.stoploss,initial=True)
    assert trade.stop_loss==106.5
    actual.ft_stoploss_adjust(100.,trade,now,0.,0,after_fill=True)
    assert trade.stop_loss==103.
    actual.ft_stoploss_adjust(98.,trade,now+timedelta(minutes=1),.19,0)
    assert trade.stop_loss==103.


def test_ledger_stop_rounding_and_fallback_rejection():
    ledger=SimpleNamespace(pair='SOL/USDT:USDT',open_date='2024-08-07',open_rate=153.17,stop_loss_abs=162.35)
    confirm_native_stop(ledger,153.173,.06,.01)
    ledger.stop_loss_abs=163.12
    with pytest.raises(ValueError,match='Native stop differs'):
        confirm_native_stop(ledger,153.173,.06,.01)
