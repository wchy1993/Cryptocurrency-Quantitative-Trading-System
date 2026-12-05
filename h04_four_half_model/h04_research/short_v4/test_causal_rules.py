"""Regress minute grace, persistent short stops, and cross-sleeve plan routing."""
from types import SimpleNamespace
import pandas as pd
import pytest

from locations import *
from rotation_short_exit_v4 import ExitRule, ShortExitV4Mixin, advance, observation_time
from QualityModelSlot import QualityModelSlot

RULE=ExitRule('lock_cap',5,1.5,.5,4,0,0,0,0)
NOW=pd.Timestamp('2025-04-01T00:00:00Z')


class Position:
    id=7
    open_rate=100.
    open_date_utc=NOW
    pair='TEST/USDT:USDT'
    is_short=True
    def __init__(self):self.data={}
    def get_custom_data(self,k,default=None):return self.data.get(k,default)
    def set_custom_data(self,k,value):self.data[k]=value


def runtime(prices,shift=0):
    owner=object.__new__(ShortExitV4Mixin)
    owner.v4_rule=RULE
    owner._v4_cache={}
    owner.rotation=SimpleNamespace(_state=lambda t:{'atr':1})
    def candle(pair,end):
        when=pd.Timestamp(end)-pd.Timedelta(minutes=1)
        return dict(date=when+pd.Timedelta(seconds=shift),close=prices[when.minute])
    owner._latest_completed_precision_candle=candle
    return owner


def test_grace_and_persisted_floor():
    t=Position()
    owner=runtime({4:98,9:97.5,14:96})
    assert owner._v4_state(t,NOW+pd.Timedelta(minutes=5,seconds=59)) is None
    armed=owner._v4_state(t,NOW+pd.Timedelta(minutes=6))
    assert 98<armed['stop']<100
    restart=runtime({4:98,9:97.5,14:96})
    resumed=restart._v4_state(t,NOW+pd.Timedelta(minutes=11))
    assert resumed['stop']<armed['stop']
    assert resumed['exit'] is None
    assert restart._v4_state(t,NOW+pd.Timedelta(minutes=15,seconds=59))['exit'] is None
    assert restart._v4_state(t,NOW+pd.Timedelta(minutes=16))['exit']=='rotation_v4_target'


def test_incomplete_minute_is_ignored():
    t=Position()
    owner=runtime({4:95},shift=60)
    assert owner._v4_state(t,NOW+pd.Timedelta(minutes=6))['exit'] is None
    assert 'short_exit_v4' not in t.data
    assert observation_time(359,5)==0
    assert observation_time(360,5)==300
    assert advance(RULE,100,1,99.9,97,1,False)[1] is None


def test_model_routing_restores_native_owner_after_failure():
    x=object.__new__(QualityModelSlot)
    incumbent=object()
    x.rotation=incumbent
    x.model_slot=object()
    with pytest.raises(ArithmeticError):
        with x._model_context():
            assert x.rotation is x.model_slot
            raise ArithmeticError()
    assert x.rotation is incumbent
