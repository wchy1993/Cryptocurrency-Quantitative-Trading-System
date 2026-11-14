from copy import deepcopy
import asyncio
from types import SimpleNamespace
import pandas as pd
import pytest
from freqtrade.enums import CandleType
from h04_priority_four.closed_stream import ClosedCandleStream,response,DURATIONS


PAIR='BTC/USDT:USDT'


def setup(tf='1h'):
    d=DURATIONS[tf];start=1794675600000//d*d
    msg=dict(e='kline',E=start+d,s='BTCUSDT',k=dict(
        t=start,T=start+d-1,s='BTCUSDT',i=tf,x=True,o='10',h='12',l='9',c='11',v='15'))
    events=[];stream=ClosedCandleStream([PAIR],lambda event,**kw:events.append((event,kw)))
    old=pd.DataFrame(dict(date=pd.date_range(pd.Timestamp(start,unit='ms',tz='UTC')-pd.Timedelta(milliseconds=2*d),periods=2,freq=pd.Timedelta(milliseconds=d)),
                          open=10.,high=12.,low=9.,close=11.,volume=15.))
    return stream,msg,old,start+d+1000,events


@pytest.mark.parametrize('tf',['1h','15m'])
def test_only_explicit_exchange_close_can_extend_native_cache(tf):
    s,m,old,now,events=setup(tf)
    partial=deepcopy(m);partial['k']['x']=False
    assert not s.accept(partial,now)
    assert s.complete_suffix(PAIR,tf,old,now) is None
    assert s.accept(m,now)
    rows=s.complete_suffix(PAIR,tf,old,now)
    assert len(rows)==3 and rows[-1]==[m['k']['t'],10.,12.,9.,11.,15.]
    assert len(events)==1 and events[0][0]=='public_kline_closed'
    x=SimpleNamespace(_h04_closed_stream=s,_klines={(PAIR,tf,CandleType.FUTURES):old})
    assert response(x,PAIR,tf,CandleType.FUTURES,now)==(PAIR,tf,CandleType.FUTURES,rows,False)
    assert response(x,PAIR,'1m',CandleType.FUTURES,now) is None
    assert response(x,PAIR,tf,CandleType.MARK,now) is None


def test_duplicate_closed_event_is_idempotent_but_revision_latches_fault():
    s,m,old,now,events=setup();assert s.accept(m,now);assert not s.accept(m,now)
    m['k']['v']='16'
    with pytest.raises(ValueError,match='Conflicting'):s.accept(m,now)
    assert s.fault and s.complete_suffix(PAIR,'1h',old,now) is None


def test_gap_and_missing_current_close_fall_back_to_rest():
    s,m,old,now,events=setup();s.accept(m,now)
    assert s.complete_suffix(PAIR,'1h',old.iloc[:1],now) is None
    assert s.complete_suffix(PAIR,'1h',old,now+DURATIONS['1h']) is None
    assert s.complete_suffix(PAIR,'1h',old.iloc[:0],now) is None


def test_overlap_disagreement_blocks_entries_instead_of_replacing_data():
    s,m,old,now,events=setup();s.accept(m,now)
    overlap=pd.DataFrame(dict(date=[pd.Timestamp(m['k']['t'],unit='ms',tz='UTC')],open=10.,high=12.,low=9.,close=10.9,volume=15.))
    with pytest.raises(ValueError,match='REST/confirmed'):s.complete_suffix(PAIR,'1h',overlap,now)
    assert s.fault


@pytest.mark.parametrize('change',[{'t':1794675600001},{'T':1794675600000},{'h':'8'},{'v':'-1'},{'o':'nan'}])
def test_malformed_closed_ohlcv_is_never_published(change):
    s,m,old,now,events=setup();m['k'].update(change)
    with pytest.raises(ValueError):s.accept(m,now)
    assert not s.rows and not events


def test_unknown_symbol_and_wrong_contract_type_are_rejected():
    s,m,old,now,events=setup()
    m['st']=2;assert not s.accept(m,now)
    m.pop('st');m['s']='ETHUSDT';assert not s.accept(m,now)
    assert not s.rows


@pytest.mark.parametrize('tf',['1h','15m'])
@pytest.mark.parametrize('lead',[50,2275,10000,3600000])
def test_server_clock_lead_is_buffered_without_publishing_future_candle(tf,lead):
    s,m,old,now,events=setup(tf)
    early=m['k']['T']-lead
    assert s.accept(m,early)
    assert s.complete_suffix(PAIR,tf,old,early) is None
    assert s.complete_suffix(PAIR,tf,old,m['k']['T']) is None
    assert s.complete_suffix(PAIR,tf,old,m['k']['T']+1)[-1][0]==m['k']['t']
    assert events[0][1]['pending_local_close_ms']==lead+1


def test_exchange_event_before_declared_close_is_rejected():
    s,m,old,now,events=setup();m['E']=m['k']['T']-1
    with pytest.raises(ValueError):s.accept(m,now)
    assert not s.rows


def test_past_closed_event_does_not_remove_latest_suffix():
    s,m,old,now,events=setup();s.accept(m,now)
    older=deepcopy(m);older['k']['t']-=3600000;older['k']['T']-=3600000;older['E']-=3600000
    s.accept(older,now)
    assert s.complete_suffix(PAIR,'1h',old,now)[-1][0]==m['k']['t']


def test_bounded_async_wait_returns_explicit_close_arriving_in_flight(monkeypatch):
    from h04_priority_four import closed_stream as module
    s,m,old,now,events=setup();s.connected=True
    x=SimpleNamespace(_h04_closed_stream=s,_klines={(PAIR,'1h',CandleType.FUTURES):old})
    clock=[now/1000];calls=[]
    monkeypatch.setattr(module,'time',SimpleNamespace(time=lambda:clock[0]))
    async def advance(seconds):
        clock[0]+=seconds;calls.append(seconds)
        if len(calls)==2:s.accept(m,int(clock[0]*1000))
    monkeypatch.setattr(module.asyncio,'sleep',advance)
    result=asyncio.run(module.ready_response(x,PAIR,'1h',CandleType.FUTURES))
    assert result[-1] is False and result[3][-1][0]==m['k']['t'] and len(calls)==2


def test_bounded_async_wait_expires_and_never_delays_minute_or_mark_data(monkeypatch):
    from h04_priority_four import closed_stream as module
    s,m,old,now,events=setup();s.connected=True
    x=SimpleNamespace(_h04_closed_stream=s,_klines={(PAIR,'1h',CandleType.FUTURES):old})
    clock=[now/1000];calls=[]
    monkeypatch.setattr(module,'time',SimpleNamespace(time=lambda:clock[0]))
    async def advance(seconds):clock[0]+=seconds;calls.append(seconds)
    monkeypatch.setattr(module.asyncio,'sleep',advance)
    assert asyncio.run(module.ready_response(x,PAIR,'1m',CandleType.FUTURES)) is None
    assert asyncio.run(module.ready_response(x,PAIR,'1h',CandleType.MARK)) is None
    assert not calls
    assert asyncio.run(module.ready_response(x,PAIR,'1h',CandleType.FUTURES)) is None
    assert 2.49<clock[0]-now/1000<2.55
