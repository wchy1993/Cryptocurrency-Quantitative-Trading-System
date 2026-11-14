"""Real native Trade/Order lifecycle with the four-strategy owner; transport is fake."""
from types import SimpleNamespace
import pytest
from freqtrade.persistence import Trade
from test_native_execution import native
from test_runtime import NOW, PAIR
from test_portfolio import owner
from h04_priority_four.legacy_runtime import AdaptivePriorityFourLiveFreqtrade


def bind_owner(engine, monkeypatch):
    delegate=engine.strategy
    s=owner(delegate)
    s.dp=delegate.dp;s.wallets=delegate.wallets
    s.structural_execution_enabled=True
    engine.strategy=s
    monkeypatch.setattr(AdaptivePriorityFourLiveFreqtrade,'priority_target',lambda self,now:None)
    return s,delegate


def test_native_c_fill_is_owned_by_portfolio_and_journal(native,monkeypatch):
    e,rows,calls=native;s,c=bind_owner(e,monkeypatch)
    assert e.execute_entry(PAIR,3000.,100.,enter_tag='bo_rebuild_impulse_long')
    trade=Trade.get_trades_proxy(is_open=True)[0]
    assert trade.strategy=='H04LiveAdapter'
    assert trade.get_custom_data('rebuild_plan')
    assert s.journal is c.journal and s.journal['orders'][-1]['phase']=='filled'
    assert calls[0]['clientOrderId']==s.journal['orders'][-1]['client_id']
    # No second H04 trade can be opened before this trade has actually closed.
    assert not e.execute_entry(PAIR,3000.,100.,enter_tag='bo_rebuild_impulse_long')
    assert len(calls)==1


def test_c_order_with_legacy_probe_hooks_active_uses_only_c_journal(native,monkeypatch):
    from h04_priority_four.legacy.probe_live import install
    e,rows,calls=native;s,c=bind_owner(e,monkeypatch)
    s._probe_durable={'admissions':[],'legacy_trade_ids':[]}
    install(s)
    assert e.execute_entry(PAIR,3000.,100.,enter_tag='bo_rebuild_impulse_long')
    assert len(calls)==1
    assert len(c.journal['orders'])==1
    assert not s._probe_durable['admissions']
    trade=Trade.get_trades_proxy(is_open=True)[0]
    assert trade.get_custom_data('structural_stop_sync_v1')['phase']=='dry_run_simulated'
    assert trade.get_custom_data('live_probe_stop_sync_r2') is None


@pytest.mark.parametrize('tag',['bo_v9_s4','recovery_short','rotation_short','grid_long'])
def test_other_components_pass_through_c_transport_without_c_client_id(native,monkeypatch,tag):
    e,rows,calls=native;s,c=bind_owner(e,monkeypatch)
    routed=[]
    def parent(name,*args,**kwargs):
        routed.append(name)
        if name=='confirm_trade_entry':return True
        return None
    monkeypatch.setattr(s,'_parent_call',parent)
    e.get_valid_enter_price_and_stake=lambda pair,price,stake,side,tag,trade,mode,lev:(price,10.,10.)
    assert e.execute_entry(PAIR,10.,100.,enter_tag=tag)
    assert len(calls)==1 and calls[0]['clientOrderId'] is None
    assert 'order_filled' in routed and 'confirm_trade_entry' in routed
    assert not c.journal['orders']
