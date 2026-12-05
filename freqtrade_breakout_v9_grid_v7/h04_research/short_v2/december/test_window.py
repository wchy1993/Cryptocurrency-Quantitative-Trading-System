"""Regression checks for a replay ending partway through an exchange hour."""
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
from freqtrade.optimize.backtesting import Backtesting
from replay_window import WindowReplay


def test_partial_hour_only_uses_minutes_closed_at_snapshot():
    hour=pd.Timestamp('2026-12-05T12:00:00Z')
    owner=object.__new__(WindowReplay)
    owner.cutoff=hour+timedelta(minutes=3)
    owner.timeframe_detail_td=timedelta(minutes=1)
    stamps=np.arange(int(hour.timestamp()),int(hour.timestamp())+300,60)
    bars=np.array([[1.,2.,.5,1.,100.]]*3+[[400.,500.,399.,401.,2.]]*2)
    owner.strategy=SimpleNamespace(minutes=SimpleNamespace(arrays=lambda _: (stamps,bars)))
    data=owner.get_detail_data('BTC/USDT:USDT',[hour,1.,2.,.5,1.,0,0,1,0,'tag',None])
    assert [r[0] for r in data]==[hour+timedelta(minutes=i) for i in range(3)]
    assert [r[4] for r in data]==[1.]*3
    assert [r[0] for r in owner._time_generator_det(hour,hour+timedelta(hours=1))]==[r[0] for r in data]


def test_last_observed_hour_can_enter_on_preceding_closed_signal(monkeypatch):
    hour=pd.Timestamp('2026-12-05T12:00:00Z')
    owner=object.__new__(WindowReplay)
    owner.cutoff=hour+timedelta(minutes=3)
    def capture(_self,begin,end,pairs,data):
        yield begin,end
    monkeypatch.setattr(Backtesting,'time_pair_generator',capture)
    begin,end=list(owner.time_pair_generator(hour-timedelta(hours=2),hour,[],{}))[0]
    assert begin==hour-timedelta(hours=2)
    assert hour<end<owner.cutoff
