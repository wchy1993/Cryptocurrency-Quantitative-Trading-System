from datetime import datetime,timezone,timedelta
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import math
import sys
import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'user_data/strategies'))
from freqtrade.enums import RunMode
from freqtrade.persistence import Trade,PairLocks
from h04_priority_four.continuation.runtime import StructuralRuntime,FAULT
from h04_priority_four.continuation.data import normalize,ClosedHistory,atomic_json
from h04_priority_four.continuation import execution,stop_sync

PAIR='BTC/USDT:USDT'
NOW=datetime(2026,11,11,12,0,8,tzinfo=timezone.utc)

class Position:
    def __init__(self,orders,plan=None):
        self.id=1;self.pair=PAIR;self.enter_tag='bo_rebuild_impulse_long';self.is_short=False
        self.entry_side='buy';self.exit_side='sell';self.leverage=10.;self.is_open=True
        self.open_date_utc=NOW;self.orders=orders;self.has_open_orders=False
        self.nr_of_successful_entries=len(orders);self.nr_of_successful_exits=0
        self.amount=sum(o.safe_filled for o in orders);self.stake_amount=self.amount*100/10
        self.open_rate=sum(o.safe_filled*o.safe_price for o in orders)/self.amount
        self.data={'rebuild_plan':plan} if plan else {};self.stop_loss=90.
    def get_custom_data(self,key,default=None):return self.data.get(key,default)
    def set_custom_data(self,key,value):self.data[key]=value
    def select_filled_orders(self,side):return self.orders
    def adjust_stop_loss(self,rate,ratio,**kwargs):self.stop_loss=rate*(1+ratio/self.leverage)

def config(tmp):
    p=ROOT/'user_data/strategies/h04_priority_four/continuation/profile.json'
    u=json.loads((ROOT/'user_data/strategies/h04_priority_four/continuation/universe.json').read_text())
    return dict(runmode=RunMode.DRY_RUN,dry_run=True,dry_run_wallet=3000.,stake_currency='USDT',stake_amount='unlimited',
        timeframe='1h',max_open_trades=4,trading_mode='futures',margin_mode='isolated',fee=.0008,tradable_balance_ratio=1.,
        db_url='sqlite:///'+str(tmp/'trades.sqlite'),structural_output=str(tmp/'output'),structural_state_dir=str(tmp/'state'),
        structural_profile_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        structural_release_sha256=hashlib.sha256((ROOT/'user_data/strategies/h04_priority_four/MANIFEST.json').read_bytes()).hexdigest(),
        exchange={'pair_whitelist':json.loads((ROOT/'user_data/strategies/h04_priority_four/continuation/fixed_pairs.json').read_text())})

@pytest.fixture
def strategy(tmp_path,monkeypatch):
    monkeypatch.setattr(Trade,'get_trades_proxy',staticmethod(lambda **kw:[]))
    monkeypatch.setattr(Trade,'commit',staticmethod(lambda:None))
    monkeypatch.setattr(PairLocks,'is_pair_locked',staticmethod(lambda *a,**kw:False))
    s=StructuralRuntime(config(tmp_path))
    market=dict(precision={'price':.01,'amount':.01},limits={'amount':{'min':.01,'max':1000.},'market':{'min':.01,'max':1000.},'cost':{'min':5.}})
    exchange=SimpleNamespace(precisionMode=4,amount_to_contract_precision=lambda p,q:math.floor(q*100+1e-8)/100,
        get_max_pair_stake_amount=lambda *args:100000.,get_max_leverage=lambda *args:10.)
    s.dp=SimpleNamespace(_exchange=exchange,market=lambda p:market,get_pair_dataframe=lambda **kw:pd.DataFrame())
    s.wallets=SimpleNamespace(get_total_stake_amount=lambda:3000.,get_available_stake_amount=lambda:3000.)
    row=dict(date=pd.Timestamp(NOW).floor('h')-pd.Timedelta(hours=1),family=1,close=100.,atr=1.,entry_stop_distance=.85,
        entry_score=2.6,body_atr=3.,volume_ratio=3.,upper_band=99.,lower_band=95.,bo_risk_pct=.03366,
        bo_score=4,bo_capture=False,bo_long_floor=True,btc_roc4=.01,ema21=99.,atr4=2.,trend_broken4=0)
    frame=pd.DataFrame([row]);hour=int(NOW.timestamp())//3600*3600
    s._frames[PAIR]=(np.array([hour]),frame);s._ready_hour=hour
    s._events[hour]=[dict(pair=PAIR,tag='bo_rebuild_impulse_long',side='long',score=2.6,available=hour)]
    yield s
    s._lock.close()

def prepare(s,now=NOW,rate=100.):
    stake=s.custom_stake_amount(PAIR,now,rate,3000.,.5,3000.,10.,'bo_rebuild_impulse_long','long')
    amount=stake*10/rate
    return stake,amount

def fill(s,amount,price=100.,requested=None):
    assert s.confirm_trade_entry(PAIR,'market',amount,100.,'GTC',NOW,'bo_rebuild_impulse_long','long')
    r=s.journal['orders'][-1];r.update(phase='acknowledged',exchange_order_id='o1');s._save_journal()
    o=SimpleNamespace(order_id='o1',ft_order_side='buy',safe_filled=amount,safe_amount=requested or amount,safe_price=price,ft_is_open=False)
    t=Position([o]);s.order_filled(PAIR,t,o,NOW)
    return t,o

def test_native_fallback_cannot_expand_probe(strategy):
    _,qty=prepare(strategy)
    assert strategy._entry_plans[(PAIR,False)]['fraction']==.25
    assert not strategy.confirm_trade_entry(PAIR,'market',qty*2,100.,'GTC',NOW,'bo_rebuild_impulse_long','long')
    assert strategy.confirm_trade_entry(PAIR,'market',qty,100.,'GTC',NOW,'bo_rebuild_impulse_long','long')

def test_fill_slippage_partial_and_duplicate_are_persistent(strategy):
    _,qty=prepare(strategy)
    t,o=fill(strategy,qty/2,100.02,requested=qty)
    plan=t.get_custom_data('rebuild_plan')
    assert plan['anchor']==100.02 and plan['stop']==99.15
    assert StructuralRuntime._filled_average(t)==100.02
    assert t.get_custom_data('rebuild_filled_risk')==pytest.approx(qty/2*plan['unit'])
    before=json.dumps(t.data,sort_keys=True)
    strategy.order_filled(PAIR,t,o,NOW+timedelta(seconds=5))
    assert json.dumps(t.data,sort_keys=True)==before
    saved=json.loads(strategy.journal_path.read_text())
    assert saved['orders'][-1]['phase']=='filled'

def test_bad_fill_requests_exit_but_keeps_protective_plan(strategy):
    _,qty=prepare(strategy);t,o=fill(strategy,qty,104.)
    assert t.get_custom_data(FAULT)
    assert t.get_custom_data('rebuild_plan')['stop']==99.15
    assert strategy.journal['orders'][-1]['phase']=='filled_guarded'
    assert not strategy.unresolved()
    assert t.get_custom_data('rebuild_filled_risk')>0
    assert strategy.custom_exit(PAIR,t,NOW,104.,0.)=='structural_execution_guard'

def test_nonzero_second_addition_uses_only_completed_minutes(strategy):
    _,qty=prepare(strategy);t,o=fill(strategy,qty)
    now=NOW.replace(minute=5,second=17)
    minutes=pd.DataFrame([dict(date=pd.Timestamp(now).floor('min')-pd.Timedelta(minutes=i),open=101.5,high=102.,low=101.,close=101.5,volume=1.) for i in [3,2,1,0]])
    strategy.dp.get_pair_dataframe=lambda **kw:minutes
    result=strategy.adjust_trade_position(t,now,101.5,0.,.5,3000.,101.5,101.5,0.,0.)
    assert result and result[1]=='rebuild_confirmed'
    amount=result[0]*10/101.5;plan=t.get_custom_data('rebuild_plan')
    risk=t.amount*plan['unit']+amount*(101.5-plan['stop']+.0008*(101.5+plan['stop']))
    assert risk<=plan['budget']+1e-8
    # The incomplete current minute is never consulted, even if its values change.
    minutes.loc[minutes.index[-1],['open','high','low','close']]=[200.,201.,199.,200.]
    again=strategy.adjust_trade_position(t,now,101.5,0.,.5,3000.,101.5,101.5,0.,0.)
    assert again==result

def test_missing_minute_blocks_addition_without_disabling_exit(strategy):
    _,qty=prepare(strategy);t,o=fill(strategy,qty)
    assert strategy.adjust_trade_position(t,NOW+timedelta(minutes=5),101.5,0.,.5,3000.,101.5,101.5,0.,0.) is None
    assert strategy.custom_exit(PAIR,t,NOW+timedelta(hours=21),100.,0.)=='rebuild_time'

def test_expired_or_unsynchronized_entry_is_denied(strategy):
    _,qty=prepare(strategy)
    assert not strategy.confirm_trade_entry(PAIR,'market',qty,100.,'GTC',NOW+timedelta(seconds=40),'bo_rebuild_impulse_long','long')
    strategy._ready_hour=None
    assert not strategy.confirm_trade_entry(PAIR,'market',qty,100.,'GTC',NOW,'bo_rebuild_impulse_long','long')

def test_priority_deadline_keeps_subsecond_precision(strategy):
    assert strategy.priority_target(NOW.replace(second=30,microsecond=0))
    assert strategy.priority_target(NOW.replace(second=30,microsecond=1)) is None

def test_state_lock_and_profile_identity(strategy):
    with pytest.raises(BlockingIOError):StructuralRuntime(strategy.config)
    assert json.loads(strategy.journal_path.read_text())['identity']['profile_sha256']==strategy.contract

def test_wrong_order_recovery_does_not_resend(strategy):
    _,qty=prepare(strategy)
    assert strategy.confirm_trade_entry(PAIR,'market',qty,100.,'GTC',NOW,'bo_rebuild_impulse_long','long')
    r=strategy.journal['orders'][-1];r.update(phase='uncertain',submitted_ms=int(NOW.timestamp()*1000));strategy._save_journal()
    api=SimpleNamespace(fetch_order=lambda *a,**kw:dict(id='wrong',symbol=PAIR,side='sell',type='market',amount=qty,
        clientOrderId=r['client_id'],timestamp=r['submitted_ms'],status='closed'))
    exchange=SimpleNamespace(_api=api,_order_contracts_to_amount=lambda x:x)
    engine=SimpleNamespace(strategy=strategy,config={'dry_run':False},exchange=exchange)
    assert not execution.recover(engine)
    assert r['phase']=='uncertain' and strategy.priority_target(NOW) is None

@pytest.mark.parametrize('ack_ok',[True,False])
def test_stop_replacement_ack_precedes_old_stop_retirement(strategy,monkeypatch,ack_ok):
    _,qty=prepare(strategy);t,o=fill(strategy,qty)
    t.stoploss_or_liquidation=t.get_custom_data('rebuild_plan')['stop']
    old=dict(id='old',status='open',side='sell',type='stop_market',reduceOnly=True,filled=0,amount=t.amount,stopPrice=98.)
    new=dict(old,id='new',stopPrice=t.stoploss_or_liquidation)
    calls=[]
    def create(**kw):calls.append('create');return new
    def fetch(identity,*args):calls.append('ack');return dict(new,amount=t.amount if ack_ok else t.amount/2)
    def cancel(identity,*args):calls.append('cancel_old');return dict(old,status='canceled')
    ex=SimpleNamespace(fetch_positions=lambda p:[dict(symbol=PAIR,side='long',contracts=t.amount,contractSize=1)],
        price_to_precision=lambda p,v,**kw:v,get_rate=lambda *a,**kw:100.,
        _api=SimpleNamespace(fetch_open_orders=lambda *a,**kw:[old]),create_stoploss=create,
        fetch_stoploss_order=fetch,cancel_stoploss_order_with_result=cancel)
    engine=SimpleNamespace(strategy=strategy,exchange=ex,config={'dry_run':False},update_trade_state=lambda *a,**kw:None)
    monkeypatch.setattr(stop_sync,'register_order',lambda *a:None)
    ok=stop_sync.ensure(engine,t,[old])
    if ack_ok:assert ok and calls==['create','ack','cancel_old']
    else:assert not ok and 'cancel_old' not in calls and t.get_custom_data(FAULT)

def test_history_filters_incomplete_and_rejects_internal_bridge(tmp_path):
    f=pd.DataFrame([dict(date=pd.Timestamp(NOW).floor('h')-pd.Timedelta(hours=i),open=1.,high=2.,low=.5,close=1.,volume=1.) for i in [1,0]])
    assert len(normalize(f,3600,NOW))==1
    h=ClosedHistory.__new__(ClosedHistory);h.cache=tmp_path;h.frames={'BTC_USDT_USDT-1h-futures.feather':f.iloc[:1].copy()}
    future=f.iloc[:1].copy();future.date+=pd.Timedelta(hours=3)
    with pytest.raises(ValueError,match='Missing closed history'):
        h.merge(PAIR,'1h',future,NOW+timedelta(hours=5))
