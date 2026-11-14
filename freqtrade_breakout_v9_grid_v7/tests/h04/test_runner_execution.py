from datetime import timedelta
from types import SimpleNamespace
import pytest
from test_runtime import strategy,config,StructuralRuntime,NOW,PAIR
from h04_priority_four.continuation.core import StructuralBreakoutCore
from test_native_execution import native

class Held:
 def __init__(self,opened,family=-1):
  self.enter_tag='bo_rebuild_impulse_short' if family==-1 else 'bo_rebuild_impulse_long'
  self.plan=dict(family=family,opened=opened.timestamp(),extended_runner=True)
 def get_custom_data(self,key,default=None):return self.plan if key=='rebuild_plan' else default


def test_extension_yields_only_after_original_horizon(strategy):
 target=dict(pair='ETH/USDT:USDT',tag='bo_rebuild_impulse_long',side='long',score=3.)
 held=Held(NOW-timedelta(hours=20))
 assert not strategy.rebuild_can_yield(held,target,NOW-timedelta(seconds=1))
 assert strategy.rebuild_can_yield(held,target,NOW)
 assert strategy.rebuild_can_yield(held,dict(target,tag='bo_rebuild_impulse_short'),NOW)
 assert not strategy.rebuild_can_yield(held,dict(target,tag='bo_rebuild_continuation_long'),NOW)
 assert not strategy.rebuild_can_yield(Held(NOW-timedelta(hours=21),1),target,NOW)


def test_live_constructor_is_explicit_and_does_not_submit_orders(tmp_path):
 from freqtrade.enums import RunMode
 c=config(tmp_path);c.update(dry_run=False,runmode=RunMode.LIVE)
 s=StructuralRuntime(c)
 try:
  assert not s.config['dry_run']
  assert not s.journal['orders']
  assert getattr(s,'dp',None) is None
 finally:s._lock.close()


def test_native_runner_decision_survives_database_reload(native,monkeypatch):
 from freqtrade.persistence import Trade
 import pandas as pd
 e,rows,calls=native;s=e.strategy;hour=int(NOW.timestamp())//3600*3600
 s._frames[PAIR][1].loc[0,['family','volume_ratio']]=[-1,1.5]
 s._events[hour]=[dict(pair=PAIR,tag='bo_rebuild_impulse_short',side='short',score=2.6,available=hour)]
 assert e.execute_entry(PAIR,3000.,100.,is_short=True,enter_tag='bo_rebuild_impulse_short')
 trade=Trade.get_trades_proxy(is_open=True)[0];later=NOW+timedelta(hours=20)
 row=dict(s._frames[PAIR][1].iloc[0]);row.update(date=pd.Timestamp(later).floor('h')-pd.Timedelta(hours=1),
     close=97.,ema21=99.,ema55=100.,atr=1.,roc4=-.03,roc8_runner=-.06,breadth=.2,
     market_efficiency=.5,btc_trend=-1.,slow_breadth=.2,short_turnup=False)
 s._frames[PAIR]=([int(later.timestamp())//3600*3600],pd.DataFrame([row]))
 s._hour_rows.clear()  # Runtime.analyze clears this cache on each new hourly batch.
 monkeypatch.setattr(s,'_protection',lambda pair,held,now:held.get_custom_data('rebuild_plan'))
 assert s.custom_exit(PAIR,trade,later,97.,.2) is None
 assert trade.get_custom_data('rebuild_plan')['extended_runner'] is True
 trade_id=trade.id;Trade.commit();Trade.session.expunge_all()
 restored=Trade.session.query(Trade).filter(Trade.id==trade_id).one()
 assert restored.get_custom_data('rebuild_plan')['extended_runner'] is True
 # A later missing market row must not silently erase the already stored
 # one-time qualification during an engine restart.
 s._frames[PAIR]=([int(NOW.timestamp())//3600*3600],pd.DataFrame([row]))
 assert s.custom_exit(PAIR,restored,later+timedelta(minutes=1),97.,.2) is None
