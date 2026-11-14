"""Native callback-order regressions. No exchange transport or order APIs."""
from datetime import datetime, timezone
import hashlib
import ast
import json
import math
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace

import pandas as pd
import pytest
from freqtrade.enums import MarginMode, RunMode, TradingMode
from freqtrade.exchange import Exchange
from freqtrade.exchange.binance import Binance
from freqtrade.optimize.backtesting import Backtesting, DATE_IDX, OPEN_IDX
from freqtrade.freqtradebot import FreqtradeBot

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'user_data/strategies'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'user_data/strategies'))
from h04_priority_four.continuation.actual_order_sizing import (
    softened_quantity, resolve, install, bindings, ActualOrderSizingMixin)
from h04_priority_four.legacy.rotation_upgrade_leverage import safe_leverage
from h04_priority_four.continuation.pre_entry_liquidation import pre_entry_liquidation_price

META = json.loads((PROJECT / 'tests/fixtures/liquidation_market_metadata.json').read_text())
PAIR='DASH/USDT:USDT'
NOW=datetime(2026,10,7,tzinfo=timezone.utc)
RATE=55.7
STOP=57.98961180783408


class Wallet:
    def get_trade_stake_amount(self, pair, slots, update=False): return 600000.
    def get_available_stake_amount(self): return 2400000.
    def validate_stake_amount(self, pair, stake_amount, min_stake_amount, max_stake_amount, trade_amount=None):
        return min(stake_amount, max_stake_amount, self.get_available_stake_amount()) if stake_amount else 0.


class StubStrategy:
    max_open_trades=4
    stoploss=-.99
    order_types={'entry':'market'}
    def __init__(self, exchange):
        self.dp=SimpleNamespace(_exchange=exchange)
        self._entry_leverages={}; self._ru_unsafe_entries=set()
        self.rotation=SimpleNamespace(plans={PAIR:(STOP,1.,.04)})
        self.logs=[]
        self.quantity=3000.
    def _sizing_log(self, event, **values): self.logs.append((event,values))
    def is_box(self, tag): return False
    def is_recovery(self, tag): return False
    def _component(self, tag): return 'rotation'
    def custom_entry_price(self, **kwargs): return kwargs['proposed_rate']
    def leverage(self,pair,current_time,current_rate,proposed_leverage,max_leverage,entry_tag,side):
        # The old nested reference lookup also had to be corrected, not just
        # the engine's first lookup.
        maximum=min(max_leverage,self.dp._exchange.get_max_leverage(pair,1200000.))
        def boundary(value):
            margin=self.quantity*current_rate/value
            return pre_entry_liquidation_price(self.dp._exchange,pair=pair,open_rate=current_rate,
                is_short=True,amount=self.quantity,stake_amount=margin,leverage=value,
                wallet_balance=margin,open_trades=[])
        value,_=safe_leverage(10.,maximum,STOP,-1,.05,boundary)
        if value is None:self._ru_unsafe_entries.add((pair,int(current_time.timestamp())))
        return value or min(10.,maximum)
    def custom_stake_amount(self,pair,current_time,current_rate,proposed_stake,min_stake,max_stake,leverage,entry_tag,side):
        if leverage<5 or (pair,int(current_time.timestamp())) in self._ru_unsafe_entries:return 0.
        return min(self.quantity*current_rate/leverage,max_stake)


def fixture():
    exchange=SimpleNamespace(trading_mode=TradingMode.FUTURES,margin_mode=MarginMode.ISOLATED,
        _leverage_tiers=META['tiers'],_config={'dry_run':True,'runmode':RunMode.BACKTEST},
        liquidation_buffer=.1,markets=META['markets'])
    for name in ['get_max_leverage','get_maintenance_ratio_and_amt','get_liquidation_price']:
        setattr(exchange,name,MethodType(getattr(Exchange,name),exchange))
    exchange.dry_run_liquidation_price=MethodType(Binance.dry_run_liquidation_price,exchange)
    exchange.amount_to_contract_precision=lambda pair,q:math.floor(q*1000+1e-7)/1000
    exchange.get_min_pair_stake_amount=lambda pair,rate,stoploss,leverage:5./leverage
    exchange.get_max_pair_stake_amount=lambda pair,rate,leverage=1.:3000.*rate/leverage
    exchange.get_rate=lambda *args,**kwargs:RATE
    engine=SimpleNamespace(exchange=exchange,wallets=Wallet(),strategy=StubStrategy(exchange),trading_mode=TradingMode.FUTURES)
    engine.get_valid_price=lambda custom,requested:custom
    return engine


def test_dash_actual_margin_unblocks_legal_10x():
    e=fixture()
    assert e.exchange.get_max_leverage(PAIR,600000.)==3.
    result=resolve(e.strategy,e.exchange,e.wallets,PAIR,RATE,NOW,'quality_rotation_short','short',600000.,-.05)
    assert result['reason']=='accepted'
    assert result['quantity']==3000 and result['leverage']==10
    assert result['stake']==pytest.approx(16710.)
    assert result['actual_tier']>=10
    assert e.exchange.get_max_leverage(PAIR,600000.)==3.


@pytest.mark.parametrize('kind',['native','live'])
def test_both_real_engine_entry_methods_use_actual_margin(kind):
    e=fixture(); before=e.exchange.get_max_leverage
    install(e.strategy)
    if kind=='native':
        row=[0]*12;row[DATE_IDX]=pd.Timestamp(NOW);row[OPEN_IDX]=RATE
        result=Backtesting.get_valid_entry_price_and_stake(e,PAIR,row,RATE,0.,'short',NOW,
                    'quality_rotation_short',None,'market',.01,4)
    else:
        result=FreqtradeBot.get_valid_enter_price_and_stake(e,PAIR,RATE,600000.,'short',
                    'quality_rotation_short',None,'initial',None)
    assert result[:3]==pytest.approx((RATE,16710.,10.))
    assert e.exchange.get_max_leverage==before
    assert 'leverage' not in vars(e.strategy) and 'custom_stake_amount' not in vars(e.strategy)


def test_real_tier_below_required_5x_still_denies():
    e=fixture()
    real=e.exchange.get_max_leverage
    # Simulates an actual-order tier violation, not a large unused wallet.
    e.exchange.get_max_leverage=lambda pair,stake:75. if stake==0 else 3.
    result=resolve(e.strategy,e.exchange,e.wallets,PAIR,RATE,NOW,'quality_rotation_short','short',600000.,-.05)
    assert result['stake']==0 and result['reason']=='strategy_denied'
    assert len(result['trials'])==2


def test_validation_error_restores_bindings():
    e=fixture();before=e.exchange.get_max_leverage
    e.strategy.custom_stake_amount=lambda **kwargs:float('nan')
    result=resolve(e.strategy,e.exchange,e.wallets,PAIR,RATE,NOW,'quality_rotation_short','short',600000.,-.05)
    assert result['stake']==0
    assert e.exchange.get_max_leverage==before
    with pytest.raises(RuntimeError):
        with bindings(e.exchange,get_max_leverage=lambda *a:999.):raise RuntimeError('test')
    assert e.exchange.get_max_leverage==before


def test_soft_headroom_preserves_small_orders_and_is_monotonic():
    policy=dict(mode='soft_headroom',soft_start=.5,soft_ceiling=.9)
    values=[softened_quantity(q,100.,policy) for q in range(1001)]
    assert values[:51]==list(range(51))
    assert all(a<=b for a,b in zip(values,values[1:]))
    assert all(value<=q and value<90. for q,value in enumerate(values))
    assert softened_quantity(100.,100.,policy)==pytest.approx(78.5398081256)


def test_soft_choice_only_reduces_quantity_and_actual_risk():
    s=SimpleNamespace(_sizing_policy=lambda:dict(mode='soft_headroom',soft_start=.5,soft_ceiling=.9),
        dp=SimpleNamespace(market=lambda p:META['markets'][PAIR],_exchange=fixture().exchange),
        _sizing_log=lambda *a,**k:None)
    chosen=dict(pair=PAIR,amount=3000.,actual_stop_risk=6000.,risk_budget=7000.)
    result=ActualOrderSizingMixin._soft_choice(s,chosen,NOW)
    assert 0<result['amount']<2700
    assert result['actual_stop_risk']==2*result['amount']
    assert result['risk_budget']==7000
    assert ActualOrderSizingMixin._soft_choice(s,result,NOW)==result




@pytest.mark.parametrize('kind',['native','live'])
def test_native_stake_fallback_cannot_expand_planned_risk(kind,monkeypatch):
    e=fixture();install(e.strategy)
    # Native wallet validation is intentionally corrupted to simulate a
    # callback fallback or minimum-stake increase. The outer guard must deny.
    e.wallets.validate_stake_amount=lambda **kwargs:600000.
    if kind=='native':
        row=[0]*12;row[DATE_IDX]=pd.Timestamp(NOW);row[OPEN_IDX]=RATE
        result=Backtesting.get_valid_entry_price_and_stake(e,PAIR,row,RATE,0.,'short',NOW,
                    'quality_rotation_short',None,'market',.01,4)
    else:
        result=FreqtradeBot.get_valid_enter_price_and_stake(e,PAIR,RATE,600000.,'short',
                    'quality_rotation_short',None,'initial',None)
    assert result[1]==0.
    assert e.exchange.get_max_leverage(PAIR,600000.)==3.


def test_no_force_leverage_bypass_in_live_adapter():
    e=fixture();install(e.strategy)
    result=FreqtradeBot.get_valid_enter_price_and_stake(e,PAIR,RATE,600000.,'short',
                    'quality_rotation_short',None,'initial',50.)
    assert result[1]==0.


def test_original_defensive_5x_rule_re_evaluates_actual_ceiling():
    e=fixture()
    # Synthetic strategy uses the original Breakout conditional rule. Stop
    # storage stays on the rotation fixture purely to exercise the resolver.
    def leverage(**kwargs):
        return 5. if kwargs['max_leverage']<=10. else 10.
    e.strategy.leverage=leverage
    result=resolve(e.strategy,e.exchange,e.wallets,PAIR,RATE,NOW,'quality_rotation_short','short',600000.,-.05)
    assert result['reason']=='accepted' and result['leverage']==5.
    assert result['stake']==pytest.approx(33420.)
    assert result['trials'][0]['actual_tier']==10.
    assert any(t['ceiling']==10. and t['leverage']==5. for t in result['trials'])


@pytest.mark.parametrize('kind',['native','live'])
def test_siren_preserves_risk_quantity_before_selecting_legal_leverage(kind):
    e=fixture();pair='SIREN/USDT:USDT';rate=.11468;quantity=1883337.
    # Real frozen Binance tiers: at 5x the notional limit is 60,000 U;
    # the intended 215,981.08716 U order fits the 3x bracket.
    for name in ['get_max_pair_stake_amount','_get_stake_amount_limit',
                 '_get_max_notional_from_tiers','_get_stake_amount_considering_leverage']:
        setattr(e.exchange,name,MethodType(getattr(Exchange,name),e.exchange))
    e.exchange._contracts_to_amount=lambda pair,value:float(value)
    e.exchange.amount_to_contract_precision=lambda pair,value:float(math.floor(value+1e-7))
    e.strategy._component=lambda tag:'breakout'
    e.strategy._latest_signal_row=lambda *args:dict(atr=.003)
    e.strategy._market_stop_plan=lambda *args:SimpleNamespace(hard_stop=.105)
    e.strategy.leverage=lambda **kwargs:min(5.,kwargs['max_leverage'])
    e.strategy.custom_stake_amount=lambda **kwargs:min(
        quantity*kwargs['current_rate']/kwargs['leverage'],kwargs['max_stake'])
    install(e.strategy)
    if kind=='native':
        row=[0]*12;row[DATE_IDX]=pd.Timestamp(NOW);row[OPEN_IDX]=rate
        result=Backtesting.get_valid_entry_price_and_stake(e,pair,row,rate,0.,'long',NOW,
                    'bo_risk_quantity_regression',None,'market',.00001,4)
    else:
        result=FreqtradeBot.get_valid_enter_price_and_stake(e,pair,rate,600000.,'long',
                    'bo_risk_quantity_regression',None,'initial',None)
    assert result[2]==3.
    assert e.exchange.amount_to_contract_precision(pair,result[1]/rate*result[2])==quantity
    assert result[1]<=e.exchange.get_max_pair_stake_amount(pair,rate,result[2])
    accepted=[record for event,record in e.strategy.logs if event=='resolved'][-1]
    assert accepted['trials'][0]['stake']>accepted['trials'][0]['maximum']
    assert accepted['trials'][-1]['stake']<=accepted['trials'][-1]['maximum']


@pytest.mark.parametrize('kind',['native','live'])
def test_final_original_maximum_cannot_be_bypassed(kind):
    e=fixture()
    e.exchange.get_max_pair_stake_amount=lambda *args,**kwargs:100.
    install(e.strategy)
    if kind=='native':
        row=[0]*12;row[DATE_IDX]=pd.Timestamp(NOW);row[OPEN_IDX]=RATE
        result=Backtesting.get_valid_entry_price_and_stake(e,PAIR,row,RATE,0.,'short',NOW,
                    'quality_rotation_short',None,'market',.01,4)
    else:
        result=FreqtradeBot.get_valid_enter_price_and_stake(e,PAIR,RATE,600000.,'short',
                    'quality_rotation_short',None,'initial',None)
    assert result[1]==0.
