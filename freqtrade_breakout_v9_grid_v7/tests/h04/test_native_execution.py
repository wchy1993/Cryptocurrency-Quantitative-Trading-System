"""Real Freqtrade Trade/Order, execute_entry and fill reconciliation; fake transport only."""
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace,MethodType
import copy
import math
import sys
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_runtime import config,PAIR,NOW,StructuralRuntime
from freqtrade.persistence import init_db,Trade,PairLocks
from freqtrade.freqtradebot import FreqtradeBot
from freqtrade.enums import TradingMode,MarginMode
from freqtrade.exchange import Exchange
from h04_priority_four.continuation import execution

class FrozenClock(datetime):
    instant=NOW
    @classmethod
    def now(cls,tz=None):return cls.instant

@pytest.fixture
def native(tmp_path,monkeypatch):
    c=config(tmp_path)
    init_db(c['db_url']);Trade.use_db=True;PairLocks.use_db=True
    s=StructuralRuntime(c)
    market=dict(precision={'price':.01,'amount':.01},limits={'amount':{'min':.01,'max':1000.},
        'market':{'min':.01,'max':1000.},'cost':{'min':5.}})
    rows={};calls=[]
    ex=SimpleNamespace(id='binance',name='Binance',precisionMode=4,precision_mode_price=4,
        markets={PAIR:market},amount_to_contract_precision=lambda p,q:math.floor(q*100+1e-8)/100,
        _get_params=lambda *a,**kw:{},get_fee=lambda **kw:.0008,
        get_pair_base_currency=lambda p:'BTC',get_precision_amount=lambda p:.01,
        get_precision_price=lambda p:.01,get_contract_size=lambda p:1.,get_funding_fees=lambda **kw:0.,
        get_rate=lambda *a,**kw:100.02,get_max_pair_stake_amount=lambda *a:100000.,
        get_max_leverage=lambda *a:10.,get_min_pair_stake_amount=lambda *a:.5,
        check_order_canceled_empty=lambda order:Exchange.check_order_canceled_empty(None,order),
        fetch_order=lambda oid,p:copy.deepcopy(rows[oid]),_order_contracts_to_amount=lambda r:r)
    ex.next_status='closed';ex.fill_fraction=1.;ex.fill_price=100.02;ex.timeout_once=False
    def create(**kw):
        params=ex._get_params(kw['side'],kw['ordertype'],kw['leverage'],kw['reduceOnly'],kw['time_in_force'])
        identity=str(len(rows)+1);amount=ex.amount_to_contract_precision(kw['pair'],kw['amount'])
        filled=ex.amount_to_contract_precision(kw['pair'],amount*ex.fill_fraction)
        row=dict(id=identity,clientOrderId=params.get('newClientOrderId'),symbol=kw['pair'],type='market',side=kw['side'],
            amount=amount,filled=filled,remaining=amount-filled,price=kw['rate'],average=ex.fill_price,
            cost=filled*ex.fill_price,status=ex.next_status,reduceOnly=False,
            timestamp=int(FrozenClock.now().timestamp()*1000),datetime=FrozenClock.now().isoformat(),fee=None)
        rows[identity]=row;calls.append(copy.deepcopy(row))
        if ex.timeout_once:ex.timeout_once=False;raise TimeoutError('Accepted order; response lost')
        return copy.deepcopy(row)
    def cancel(oid,*a):rows[oid]['status']='canceled';return copy.deepcopy(rows[oid])
    ex.create_order=create;ex.cancel_order_with_result=cancel
    ex._api=SimpleNamespace(fetch_order=lambda identity,p,params:next(copy.deepcopy(r) for r in rows.values() if r['clientOrderId']==params['origClientOrderId']))
    s.dp=SimpleNamespace(_exchange=ex,market=lambda p:market,get_pair_dataframe=lambda **kw:pd.DataFrame())
    s.wallets=SimpleNamespace(get_total_stake_amount=lambda:3000.,get_available_stake_amount=lambda:3000.,update=lambda:None)
    frame=pd.DataFrame([dict(date=pd.Timestamp(NOW).floor('h')-pd.Timedelta(hours=1),family=1,close=100.,atr=1.,
        entry_stop_distance=.85,entry_score=2.6,body_atr=3.,volume_ratio=3.,upper_band=99.,lower_band=95.,
        bo_risk_pct=.03366,bo_score=4,bo_capture=False,bo_long_floor=True,btc_roc4=.01,ema21=99.,atr4=2.,trend_broken4=0)])
    hour=int(NOW.timestamp())//3600*3600
    s._frames[PAIR]=([hour],frame);s._ready_hour=hour
    s._events[hour]=[dict(pair=PAIR,tag='bo_rebuild_impulse_long',side='long',score=2.6,available=hour)]
    e=FreqtradeBot.__new__(FreqtradeBot);e.config=c;e.strategy=s;e.exchange=ex;e.wallets=s.wallets
    e.trading_mode=TradingMode.FUTURES;e.margin_mode=MarginMode.ISOLATED
    e._notify_enter=lambda *a,**kw:None;e.order_close_notify=lambda *a,**kw:None
    e.handle_order_fee=lambda *a,**kw:None;e.handle_similar_open_order=lambda *a,**kw:False
    def sized(pair,price,stake,side,tag,trade,mode,lev):
        if trade:return price,stake,trade.leverage
        value=s.custom_stake_amount(pair,FrozenClock.now(),price,stake,.5,3000.,10.,tag,side)
        return price,value,10.
    e.get_valid_enter_price_and_stake=sized
    FrozenClock.instant=NOW
    monkeypatch.setattr('freqtrade.freqtradebot.datetime',FrozenClock)
    monkeypatch.setattr(execution,'datetime',FrozenClock)
    # Liquidation tier mathematics is covered separately against native Binance.
    monkeypatch.setattr('freqtrade.freqtradebot.update_liquidation_prices',lambda *a,**kw:None)
    execution.install(s)
    yield e,rows,calls
    s._lock.close();Trade.session.remove();Trade.session.get_bind().dispose()

def enter(e):
    return e.execute_entry(PAIR,3000.,100.,enter_tag='bo_rebuild_impulse_long')

@pytest.mark.parametrize('delayed_phase',['approved','submitting'])
def test_journal_delay_cannot_send_expired_entry(native,delayed_phase):
    e,rows,calls=native;s=e.strategy;save=s._save_journal
    def delayed_save():
        save()
        if s.journal['orders'] and s.journal['orders'][-1]['phase']==delayed_phase:
            FrozenClock.instant=NOW.replace(second=30,microsecond=1000)
    s._save_journal=delayed_save
    assert not enter(e)
    assert calls==[] and not Trade.get_trades_proxy(is_open=True)
    assert not s.unresolved()
    assert s.journal['orders'][-1]['phase']=='rejected'
    assert s.journal['orders'][-1]['request_sent'] is False

def test_native_full_fill_and_duplicate_callback(native):
    e,rows,calls=native
    assert enter(e)
    t=Trade.get_trades_proxy(is_open=True)[0]
    assert t.open_rate==pytest.approx(100.02)
    assert t.amount==pytest.approx(calls[0]['filled'])
    assert t.get_custom_data('rebuild_plan')['anchor']==pytest.approx(t.open_rate)
    assert t.get_custom_data('rebuild_plan')['stop']==pytest.approx(99.15)
    assert not t.get_custom_data('structural_execution_fault')
    e.update_trade_state(t,'1',rows['1']);assert len(calls)==1
    assert len(t.get_custom_data('structural_processed_fills'))==1
    assert not enter(e) and len(calls)==1

def test_native_partial_fill_uses_terminal_quantity(native):
    e,rows,calls=native;e.exchange.next_status='open';e.exchange.fill_fraction=.4
    assert enter(e)
    t=Trade.get_trades_proxy(is_open=True)[0]
    assert rows['1']['status']=='canceled' and not t.has_open_orders
    assert t.amount==pytest.approx(calls[0]['filled'])
    assert t.get_custom_data('rebuild_filled_risk')==pytest.approx(t.amount*t.get_custom_data('rebuild_plan')['unit'])
    assert not t.get_custom_data('structural_execution_fault')

def test_native_short_fill_keeps_correct_stop_direction(native):
    e,rows,calls=native;s=e.strategy;hour=int(NOW.timestamp())//3600*3600
    s._frames[PAIR][1].loc[0,['family','volume_ratio']]=[-1,1.5]
    s._events[hour]=[dict(pair=PAIR,tag='bo_rebuild_impulse_short',side='short',score=2.6,available=hour)]
    assert e.execute_entry(PAIR,3000.,100.,is_short=True,enter_tag='bo_rebuild_impulse_short')
    t=Trade.get_trades_proxy(is_open=True)[0];plan=t.get_custom_data('rebuild_plan')
    assert t.is_short and calls[0]['side']=='sell'
    assert plan['stop']==pytest.approx(100.85) and t.stop_loss>t.open_rate
    assert plan['anchor']==pytest.approx(t.open_rate) and plan['unit']>0
    assert not t.get_custom_data('structural_execution_fault')

@pytest.mark.parametrize('partial',[False,True])
def test_native_addition_keeps_original_budget_and_cannot_repeat(native,partial):
    e,rows,calls=native
    assert enter(e)
    t=Trade.get_trades_proxy(is_open=True)[0];s=e.strategy
    budget=t.get_custom_data('rebuild_plan')['budget'];held=t.amount
    FrozenClock.instant=NOW.replace(minute=5,second=17)
    minute=pd.Timestamp(FrozenClock.now()).floor('min')
    f=pd.DataFrame([dict(date=minute-pd.Timedelta(minutes=i),open=101.5,high=102.,low=101.,close=101.5,volume=1.) for i in [3,2,1,0]])
    s.dp.get_pair_dataframe=lambda **kw:f
    e.exchange.get_rate=lambda *a,**kw:101.5;e.exchange.fill_price=101.5
    e.exchange.fill_fraction=.5 if partial else 1.;e.exchange.next_status='open' if partial else 'closed'
    add=s.adjust_trade_position(t,FrozenClock.now(),101.5,0.,.5,3000.,101.5,101.5,0.,0.)
    assert add
    assert e.execute_entry(PAIR,add[0],101.5,trade=t,mode='pos_adjust',enter_tag='rebuild_confirmed')
    plan=t.get_custom_data('rebuild_plan')
    assert plan['added'] and plan['budget']==budget and t.amount>held
    actual=t.amount*(s._filled_average(t)-plan['stop']+.0008*(s._filled_average(t)+plan['stop']))
    assert actual<=budget+1e-6
    assert not t.has_open_orders and not t.get_custom_data('structural_execution_fault')
    assert len(calls)==2
    assert not e.execute_entry(PAIR,add[0],101.5,trade=t,mode='pos_adjust',enter_tag='rebuild_confirmed')
    assert len(calls)==2

def test_live_preentry_liquidation_never_fetches_absent_position(native):
    # Full actual-tier resolver has separate native/live regression tests.
    from h04_priority_four.continuation.pre_entry_liquidation import pre_entry_liquidation_price
    from freqtrade.exchange.binance import Binance
    from pathlib import Path
    import json
    meta=json.loads((Path(__file__).resolve().parents[2]/'tests/fixtures/liquidation_market_metadata.json').read_text())
    pair='DASH/USDT:USDT';e,_,_=native
    x=SimpleNamespace(trading_mode=TradingMode.FUTURES,margin_mode=MarginMode.ISOLATED,
        _leverage_tiers=meta['tiers'],_config={'dry_run':False},liquidation_buffer=.1,markets=meta['markets'],
        exchange_has=lambda name:True)
    x.get_maintenance_ratio_and_amt=MethodType(Exchange.get_maintenance_ratio_and_amt,x)
    x.dry_run_liquidation_price=MethodType(Binance.dry_run_liquidation_price,x)
    x.get_liquidation_price=lambda **kw:(_ for _ in ()).throw(AssertionError('No position exists yet'))
    result=pre_entry_liquidation_price(x,pair=pair,open_rate=55.7,is_short=True,amount=3000.,
        stake_amount=16710.,leverage=10.,wallet_balance=16710.,open_trades=[])
    assert result>57.98

def test_response_loss_recovers_exact_order_after_restart(native):
    e,rows,calls=native;e.exchange.timeout_once=True
    with pytest.raises(TimeoutError):enter(e)
    assert not Trade.get_trades_proxy(is_open=True)
    assert e.strategy.unresolved()[0]['phase']=='uncertain'
    old=e.strategy;old._lock.close()
    restored=StructuralRuntime(old.config);restored.dp=old.dp;restored.wallets=old.wallets
    e.strategy=restored;restored.config['dry_run']=False;e.config['dry_run']=False
    # Fake exchange ACKs only; no production account/transport involved.
    from h04_priority_four.continuation import stop_sync
    original=stop_sync.ensure;stop_sync.ensure=lambda *a,**kw:True
    try:
        assert execution.recover(e)
        assert execution.recover(e)
        t=Trade.get_trades_proxy(is_open=True)[0]
        assert t.amount==pytest.approx(calls[0]['filled']) and len(calls)==1
        assert t.get_custom_data('rebuild_plan')['stop']==pytest.approx(99.15)
        assert not restored.unresolved()
    finally:stop_sync.ensure=original;restored._lock.close()
