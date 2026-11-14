"""H04-specific portfolio routing, shared slots and frozen business logic."""
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
import ast
import json
import math
import time
import pandas as pd
import pytest
from freqtrade.persistence import Trade
from h04_priority_four.adapter import H04LiveAdapter
from h04_priority_four.composition import H04PortfolioMixin
from h04_priority_four.legacy_runtime import AdaptivePriorityFourLiveFreqtrade
from test_runtime import strategy, prepare, NOW, PAIR, config

ROOT=Path(__file__).resolve().parents[2]
PROJECT=ROOT
STAGE=PROJECT/'tests/fixtures/h04_frozen'
PACKAGE=ROOT/'user_data/strategies/h04_priority_four'


def held(tag, pair='ETH/USDT:USDT', ident=1):
    return SimpleNamespace(id=ident,pair=pair,enter_tag=tag,open_date_utc=NOW,
                           has_open_orders=False,is_open=True)


def owner(delegate):
    s=H04LiveAdapter.__new__(H04LiveAdapter)
    s._cs08=delegate;s._legacy_callback=False;s.original_impulse_core=True
    s.original_impulse_scope='both';s._sizing_routes={}
    s.config=delegate.config;s.study_output=delegate.study_output
    return s


@pytest.mark.parametrize('tags,allowed',[
    (['recovery_short'],True),
    (['recovery_short','rotation_short','grid_long'],True),
    (['recovery_short','rotation_short','grid_long','grid_long'],False),
    (['bo_v9_s4'],False),(['bo_rebuild_continuation_long'],False)])
def test_c_entry_uses_shared_global4_and_one_breakout_slot(strategy,monkeypatch,tags,allowed):
    _,qty=prepare(strategy)
    opened=[held(t,ident=i) for i,t in enumerate(tags)]
    monkeypatch.setattr(Trade,'get_trades_proxy',staticmethod(lambda **kw:[t for t in opened
        if kw.get('is_open') and ('pair' not in kw or t.pair==kw['pair'])]))
    assert strategy.confirm_trade_entry(PAIR,'market',qty,100.,'GTC',NOW,
                                       'bo_rebuild_impulse_long','long') is allowed


def test_c_cannot_overlap_auxiliary_same_pair(strategy,monkeypatch):
    _,qty=prepare(strategy)
    monkeypatch.setattr(Trade,'get_trades_proxy',staticmethod(lambda **kw:[held('recovery_short',PAIR)] if kw.get('is_open') else []))
    assert not strategy.confirm_trade_entry(PAIR,'market',qty,100.,'GTC',NOW,'bo_rebuild_impulse_long','long')


def test_original_impulse_wins_and_original_trade_cannot_yield(strategy,monkeypatch):
    s=owner(strategy)
    target=dict(pair='SOL/USDT:USDT',tag='bo_v9_s4',side='long',rank=-4)
    monkeypatch.setattr(AdaptivePriorityFourLiveFreqtrade,'priority_target',lambda self,now:target)
    assert s.priority_target(NOW)==target
    assert not s.rebuild_can_yield(held('bo_v9_s3'),target,NOW)
    s._cs08._ready_hour=None
    assert s.priority_target(NOW) is None


def test_continuation_yields_even_with_free_global_slots(strategy,monkeypatch):
    s=owner(strategy)
    target=dict(pair='SOL/USDT:USDT',tag='bo_v9_s4',side='long',rank=-4)
    continuation=held('bo_rebuild_continuation_long')
    monkeypatch.setattr(s,'priority_target',lambda now:target)
    monkeypatch.setattr(s,'rebuild_can_yield',lambda t,target,now:True)
    monkeypatch.setattr(Trade,'get_trades_proxy',staticmethod(lambda **kw:[continuation]))
    choice,victims=s._priority_victims(NOW)
    assert choice==target and victims==[continuation]
    # A partially exited C trade still occupies the slot.
    assert s.custom_stake_amount('SOL/USDT:USDT',NOW,100.,3000.,.5,3000.,10.,
                                'bo_v9_s4','long')==0.


def test_legacy_component_history_excludes_c_only_during_legacy_callback(strategy):
    s=owner(strategy)
    assert s._component('bo_rebuild_continuation_long')=='breakout'
    s._legacy_callback=True
    assert s._component('bo_rebuild_continuation_long') is None
    assert s._component('bo_v9_s4')=='breakout'


def test_partial_fill_probe_evidence_counts_fills_not_request(strategy):
    s=owner(strategy)
    data={'rebuild_plan':{'unit':2.},'rebuild_filled_risk':14.}
    trade=held('bo_rebuild_continuation_long')
    trade.get_custom_data=lambda k,default=None:data.get(k,default)
    orders=[SimpleNamespace(safe_amount=10.,safe_filled=4.),SimpleNamespace(safe_amount=5.,safe_filled=3.)]
    assert s._probe_evidence_risk(trade,orders)==14.


def test_unknown_c_order_blocks_aux_entries_without_routing_them(strategy):
    s=owner(strategy)
    strategy.journal['orders'].append({'phase':'uncertain'})
    assert not s.confirm_trade_entry(PAIR,'market',1.,100.,'GTC',NOW,'recovery_short','short')


def test_confirmed_market_data_revision_blocks_all_new_entries(strategy):
    s=owner(strategy)
    s.dp=SimpleNamespace(_exchange=SimpleNamespace(_h04_closed_stream=SimpleNamespace(fault='conflicting close')))
    assert s.priority_target(NOW) is None
    assert not s.confirm_trade_entry(PAIR,'market',1.,100.,'GTC',NOW,'recovery_short','short')
    assert not s.confirm_trade_entry(PAIR,'market',1.,100.,'GTC',NOW,'bo_rebuild_continuation_long','long')


@pytest.mark.parametrize('tag',['bo_v9_s4','bo_rebuild_impulse_short','bo_rebuild_continuation_long','recovery_short'])
def test_h04_admission_deadline_applies_to_original_and_continuation_routes(strategy,monkeypatch,tag):
    s=owner(strategy);hour=NOW.replace(minute=0,second=0,microsecond=0)
    strategy._ready_hour=int(hour.timestamp())
    monkeypatch.setattr(H04PortfolioMixin,'confirm_trade_entry',lambda *args,**kwargs:True)
    assert s.confirm_trade_entry(PAIR,'market',1.,100.,'GTC',hour+timedelta(seconds=30),tag,'long')
    assert s.confirm_trade_entry(PAIR,'market',1.,100.,'GTC',hour+timedelta(seconds=30,microseconds=1),tag,'long') is (tag=='recovery_short')


def test_batch_failure_revokes_entry_readiness_and_preserves_exit_owner(strategy,monkeypatch):
    s=owner(strategy);logs=[]
    monkeypatch.setattr(s,'_profiled_analyze',lambda pairs:(_ for _ in ()).throw(ValueError('missing candle')))
    monkeypatch.setattr(s,'_four_log',lambda *args,**kw:logs.append(kw))
    s.analyze([PAIR]);s.analyze([PAIR])
    assert s._cs08._ready_hour is None and s._live_context_applied_at is None
    assert len(logs)==1 and logs[0]['entries_blocked']
    assert not s.confirm_trade_entry(PAIR,'market',1.,100.,'GTC',NOW,'recovery_short','short')


def test_retry_rebuilds_candidates_without_duplicate_publication(strategy,monkeypatch):
    s=owner(strategy);c=strategy
    c._pending_hour=int(NOW.timestamp())//3600*3600
    target=pd.Timestamp(c._pending_hour-3600,unit='s',tz='UTC')
    c._pending_began=time.monotonic();c._pending_input=NOW.isoformat();c._batch={}
    monkeypatch.setattr(c,'prepare_batch',lambda pairs:True)
    monkeypatch.setattr(s,'_prime_auxiliary_context',lambda pairs,now:target)
    monkeypatch.setattr(c,'log',lambda *a,**kw:None)
    def publish(owner,pairs):
        assert not c._events
        c._events[c._pending_hour].append({'pair':PAIR})
        owner._live_context_applied_at=target
    monkeypatch.setattr(AdaptivePriorityFourLiveFreqtrade,'analyze',publish)
    for attempt in range(2):
        c._ready_hour=None
        s._analyze_closed_market([])
        assert len(c._events[c._pending_hour])==1


def functions(path):
    tree=ast.parse(path.read_text())
    return {n.name:ast.dump(n,include_attributes=False)
            for c in tree.body if isinstance(c,ast.ClassDef)
            for n in c.body if isinstance(n,ast.FunctionDef)}


def test_frozen_h04_core_and_profile_identity():
    expected=functions(STAGE/'BreakoutRebuildResearchFreqtrade.py')
    actual=functions(PACKAGE/'continuation/core.py')
    changed=[n for n in expected if expected[n]!=actual.get(n)]
    assert changed==['__init__']
    assert json.loads((STAGE/'CS08_PROFILE.json').read_text())==json.loads((PACKAGE/'continuation/profile.json').read_text())
    assert (STAGE/'rebuild_risk.py').read_bytes()==(PACKAGE/'continuation/risk.py').read_bytes()


def test_frozen_h04_composition_economics_identity():
    expected=functions(STAGE/'CS08PortfolioResearchFreqtrade.py')
    actual=functions(PACKAGE/'composition.py')
    for name in expected.keys()-{'__init__','bot_start','_component'}:
        assert expected[name]==actual[name],name


def test_full_owner_constructor_and_frozen_parameter_guard(tmp_path):
    c=config(tmp_path)
    c.pop('tradable_balance_ratio')
    s=H04LiveAdapter(c)
    try:
        assert s.original_impulse_scope=='both' and s.max_open_trades==4
        assert s._cs08.profile['name']=='h04_original_short_requalification'
        assert s.config['long_max_positions']==2
        assert not s.journal['orders']
    finally:s._cs08._lock.close()
    c=config(tmp_path);c['rebuild_profile']={'risk_fraction':.1}
    with pytest.raises(ValueError,match='economic profile'):
        H04LiveAdapter(c)
