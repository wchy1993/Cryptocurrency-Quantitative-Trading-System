from copy import deepcopy
from types import SimpleNamespace
import pandas as pd
import pytest
from freqtrade.enums import CandleType
from freqtrade.exchange import Exchange
from h04_priority_four import closed_stream as module
from h04_priority_four.continuation.public_feed import install, restore
from test_closed_stream import setup, PAIR
from test_public_feed import fixture
import asyncio


def native(old, tf):
    key=(PAIR,tf,CandleType.FUTURES)
    return SimpleNamespace(_klines={key:old},_pairs_last_refresh_time={},
        _config={'candle_type_def':CandleType.FUTURES},_startup_candle_count=96,
        ohlcv_candle_limit=lambda *args:99)


@pytest.mark.parametrize('tf',['1h','15m'])
@pytest.mark.parametrize('unit',['ms','us','ns'])
@pytest.mark.parametrize('length',[2,99])
def test_verified_suffix_matches_native_aggregation_exactly(monkeypatch,tf,unit,length):
    stream,msg,old,now,_=setup(tf)
    d=module.DURATIONS[tf]
    old=pd.DataFrame(dict(date=pd.date_range(
        pd.Timestamp(msg['k']['t']-length*d,unit='ms',tz='UTC'),
        periods=length,freq=pd.Timedelta(milliseconds=d)),
        open=10.,high=12.,low=9.,close=11.,volume=15.))
    old['date']=old.date.dt.as_unit(unit)
    stream.accept(msg,now)
    # Tolerated REST/stream rounding must still use native first/max/min/last.
    overlap=deepcopy(msg)
    overlap['k'].update(t=msg['k']['t']-d,T=msg['k']['T']-d,
        o='10.00000001',h='11.99999999',l='9.00000001',c='11.00000001',v='14.99999999')
    overlap['E']-=d
    stream.accept(overlap,now)
    ticks=stream.complete_suffix(PAIR,tf,old,now)
    expected_exchange=native(old.copy(),tf)
    expected=Exchange._process_ohlcv_df(expected_exchange,PAIR,tf,CandleType.FUTURES,
        ticks,True,False).tail(99).reset_index(drop=True)
    actual_exchange=native(old,tf)
    monkeypatch.setattr(module,'time',SimpleNamespace(time=lambda:now/1000))
    actual=module.apply_confirmed_cache(actual_exchange,PAIR,tf,CandleType.FUTURES,ticks,True,False)
    pd.testing.assert_frame_equal(actual,expected,check_exact=True)
    assert actual_exchange._pairs_last_refresh_time==expected_exchange._pairs_last_refresh_time
    assert actual_exchange._klines[(PAIR,tf,CandleType.FUTURES)] is actual


@pytest.mark.parametrize('mutation',['replace_cache','modify_cache','modify_ticks','modify_prepared','clock_early','clock_late'])
def test_stale_or_changed_proof_falls_back_without_touching_cache(monkeypatch,mutation):
    stream,msg,old,now,_=setup();stream.accept(msg,now)
    ticks=stream.complete_suffix(PAIR,'1h',old,now)
    exchange=native(old,'1h');key=(PAIR,'1h',CandleType.FUTURES)
    if mutation=='replace_cache':exchange._klines[key]=old.copy()
    if mutation=='modify_cache':old.loc[0,'volume']+=1
    if mutation=='modify_ticks':ticks[-1][-1]+=1
    if mutation=='modify_prepared':ticks.prepared_frame.loc[0,'volume']+=1
    if mutation=='clock_early':now-=module.DURATIONS['1h']
    if mutation=='clock_late':now+=module.DURATIONS['1h']
    before=exchange._klines[key].copy()
    monkeypatch.setattr(module,'time',SimpleNamespace(time=lambda:now/1000))
    assert module.apply_confirmed_cache(exchange,PAIR,'1h',CandleType.FUTURES,ticks,True,False) is None
    pd.testing.assert_frame_equal(exchange._klines[key],before)
    assert not exchange._pairs_last_refresh_time


@pytest.mark.parametrize('kind,tf,cache,drop,plain',[
    (CandleType.FUTURES,'1h',False,False,False),
    (CandleType.FUTURES,'1h',True,True,False),
    (CandleType.FUTURES,'1h',True,False,True),
    (CandleType.FUTURES,'1m',True,False,False),
    (CandleType.MARK,'1h',True,False,False),
    (CandleType.FUNDING_RATE,'1h',True,False,False),
])
def test_rest_minute_and_nonmarket_paths_keep_native_converter(kind,tf,cache,drop,plain):
    stream,msg,old,now,_=setup();stream.accept(msg,now)
    ticks=stream.complete_suffix(PAIR,'1h',old,now)
    if plain:ticks=list(ticks)
    exchange=native(old,'1h')
    assert module.apply_confirmed_cache(exchange,PAIR,tf,kind,ticks,cache,drop) is None
    assert not exchange._pairs_last_refresh_time


@pytest.mark.parametrize('invalid',['duplicate','unsorted'])
def test_noncanonical_source_never_gets_fast_path_proof(invalid):
    stream,msg,old,now,_=setup();stream.accept(msg,now)
    old=pd.concat([old,old.iloc[-1:]]) if invalid=='duplicate' else old.iloc[::-1]
    assert stream.complete_suffix(PAIR,'1h',old,now) is None


@pytest.mark.parametrize('tf',['1h','15m'])
def test_native_download_to_cache_hook_uses_proof_and_rest_still_uses_original(monkeypatch,tf):
    stream,msg,old,now,_=setup(tf);stream.accept(msg,now)
    x,rest_calls=fixture();key=(PAIR,tf,CandleType.FUTURES)
    x._h04_closed_stream=stream;x._klines={key:old}
    x._pairs_last_refresh_time={};x._startup_candle_count=96
    x._config={'candle_type_def':CandleType.FUTURES}
    native_calls=[]
    def process(*args,**kwargs):
        native_calls.append(True)
        return Exchange._process_ohlcv_df(x,*args,**kwargs)
    x._process_ohlcv_df=process
    monkeypatch.setattr(module,'time',SimpleNamespace(time=lambda:now/1000))
    install(x,96)
    pair,period,kind,ticks,drop=asyncio.run(x._async_get_candle_history(PAIR,tf,CandleType.FUTURES))
    assert not rest_calls and type(ticks) is module.ConfirmedRows
    result=x._process_ohlcv_df(pair,period,kind,ticks,True,drop)
    assert not native_calls
    reference=Exchange._process_ohlcv_df(native(old.copy(),tf),pair,period,kind,list(ticks),True,False)
    pd.testing.assert_frame_equal(result,reference,check_exact=True)
    fallback=x._process_ohlcv_df(pair,period,kind,list(ticks),True,False)
    assert len(native_calls)==1
    pd.testing.assert_frame_equal(fallback,result,check_exact=True)
    restore(x);assert x._process_ohlcv_df is process
