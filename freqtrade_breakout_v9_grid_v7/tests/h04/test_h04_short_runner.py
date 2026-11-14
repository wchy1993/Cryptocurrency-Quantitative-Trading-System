import ast,json,sys
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime,timedelta,timezone
import pandas as pd
import pytest
R=Path(__file__).resolve().parents[2]/'user_data/strategies/h04_priority_four'
from h04_priority_four.hybrid_short_runner import qualify
BASE=dict(close=95,ema21=96,ema55=98,atr=1,roc4=-.03,roc8_runner=-.04,breadth=.2,market_efficiency=.6,btc_trend=-1,slow_breadth=.4)
@pytest.mark.parametrize('change',[dict(btc_trend=1),dict(slow_breadth=.6),dict(roc8_runner=.04),dict(atr=float('nan'))])
def test_reversal_or_missing_evidence_does_not_extend(change):
    okay,evidence=qualify(4,100,1,.0008,96,dict(BASE,**change));assert not okay
    json.dumps(evidence,allow_nan=False)
def test_same_frozen_strong_market_rule():
    assert qualify(4,100,1,.0008,96,BASE)[0]
    assert not qualify(3,100,1,.0008,96,BASE)[0]
    assert not qualify(4,100,1,.0008,98,BASE)[0]

source=ast.parse((R/'composition.py').read_text());cls=next(n for n in source.body if isinstance(n,ast.ClassDef));method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='custom_exit')
node=ast.ClassDef(name='Subject',bases=[],keywords=[],body=[method],decorator_list=[])
ns=dict(pd=pd,json=json,is_cs08=lambda tag:str(tag).startswith('bo_rebuild_'),qualify_original_short=qualify)
exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'<short-exit>','exec'),ns)
def setup(tmp_path,changes=None):
    opened=datetime(2022,1,1,tzinfo=timezone.utc);data={'initial_unit_risk':1.,'bo_score':4}
    trade=SimpleNamespace(id=1,is_short=True,enter_tag='bo_v9_s4',get_custom_data=lambda k,d=None:data.get(k,d),set_custom_data=lambda k,v:data.__setitem__(k,v))
    obj=ns['Subject']();obj.study_output=tmp_path;obj.config={'rebuild_profile':{'hybrid_short_runner':True},'fee':.0008};obj._parent_call=lambda *a,**k:None
    obj._trade_open_time=lambda t:opened;obj._probe_exit_view=lambda t:SimpleNamespace(open_rate=100.)
    obj._cs08=SimpleNamespace(_row=lambda pair,now:pd.Series(dict(BASE,**(changes or {}),date=now-timedelta(hours=1))))
    return obj,trade,opened,data

def test_twenty_hour_check_and_hard_thirty_six_hour_cap(tmp_path):
    obj,t,opened,data=setup(tmp_path)
    assert obj.custom_exit('TEST',t,opened+timedelta(hours=19),96,0) is None
    assert 'hybrid_short_runner_decision' not in data
    assert obj.custom_exit('TEST',t,opened+timedelta(hours=20),96,0) is None
    assert data['hybrid_short_runner_decision']['eligible']
    assert obj.custom_exit('TEST',t,opened+timedelta(hours=36),96,0)=='hybrid_short_max_36h'

def test_market_turnup_exits_at_twenty_hours(tmp_path):
    obj,t,opened,data=setup(tmp_path,{'btc_trend':1})
    assert obj.custom_exit('TEST',t,opened+timedelta(hours=20),96,0)=='hybrid_short_expired_20h'

def test_inherited_earlier_exit_is_preserved(tmp_path):
    obj,t,opened,data=setup(tmp_path);obj._parent_call=lambda *a,**k:'inherited_exit'
    assert obj.custom_exit('TEST',t,opened+timedelta(hours=10),96,0)=='inherited_exit'
    assert 'hybrid_short_runner_decision' not in data
