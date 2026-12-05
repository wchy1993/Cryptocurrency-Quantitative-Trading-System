"""Regression checks for thin-minute entries, delayed stops, and shared minute volume."""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
from paths_v3 import HERE
from execution import CapacityReplay, DetailReplay


def engine_with_tape(monkeypatch):
    engine=object.__new__(CapacityReplay)
    now=pd.Timestamp('2026-01-01',tz='UTC')
    times=np.arange(now.timestamp(),now.timestamp()+120,60,dtype='int64')
    bars=np.array([[100.,101.,99.,100.,100.],[104.,106.,103.,105.,300.]])
    engine.minutes=SimpleNamespace(arrays=lambda pair:(times,bars))
    engine.used,engine.waiting,engine.stats={}, {}, Counter()
    engine.max_delay=0
    engine.fee=.0013
    def finish(self,order,trade,current_date,row):
        assert row[3]<=order.ft_price<=row[2]
        return True
    monkeypatch.setattr(DetailReplay,'_try_close_open_order',finish)
    return engine,now


def trade_and_order(now,direction,quantity,key):
    order=SimpleNamespace(id=key,ft_order_side=direction,ft_price=100.,price=100.,average=100.,cost=100.*quantity,
                          safe_amount=quantity,order_date_utc=now,ft_is_open=True)
    trade=SimpleNamespace(pair='TEST',entry_side='sell',exit_side='buy',orders=[order])
    return trade,order


def test_thin_entry_reserves_slot_then_expires(monkeypatch):
    sim,now=engine_with_tape(monkeypatch)
    trade,order=trade_and_order(now,'sell',6.,1)
    row=(now,100.,101.,99.,100.)
    assert not sim._try_close_open_order(order,trade,now,row)
    assert not sim.manage_open_orders(trade,now,row)
    assert sim.manage_open_orders(trade,now+pd.Timedelta(minutes=1),row)
    assert sim.stats=={'thin_entry_attempts':1,'unfilled_entries_expired':1}
    assert not sim.used


def test_thin_cover_reprices_when_it_can_fill(monkeypatch):
    sim,now=engine_with_tape(monkeypatch)
    trade,order=trade_and_order(now,'buy',6.,2)
    assert not sim._try_close_open_order(order,trade,now,(now,100.,101.,99.,100.))
    later=now+pd.Timedelta(minutes=1)
    assert sim._try_close_open_order(order,trade,later,(later,104.,106.,103.,105.))
    assert order.ft_price==104.
    assert sim.max_delay==1 and sim.stats=={'deferred_exit_orders':1}
    assert not sim.waiting


def test_same_minute_orders_share_capacity(monkeypatch):
    sim,now=engine_with_tape(monkeypatch)
    trade,order=trade_and_order(now,'sell',4.,3)
    assert sim._try_close_open_order(order,trade,now,(now,100.,101.,99.,100.))
    second,cover=trade_and_order(now,'buy',2.,4)
    assert not sim._try_close_open_order(cover,second,now,(now,100.,101.,99.,100.))
    assert sim.used['TEST',int(now.timestamp())]==4.
