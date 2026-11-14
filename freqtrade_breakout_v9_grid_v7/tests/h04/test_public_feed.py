import asyncio
from types import SimpleNamespace,MethodType
import pytest
from freqtrade.enums import CandleType
from freqtrade.exchange import Exchange
from h04_priority_four.continuation.public_feed import install,restore
from h04_priority_four.public_candles import completed_hint


def fixture():
    calls=[]
    async def fetch(pair,**kwargs):
        calls.append(kwargs)
        return [[100000,1,1,1,1,1]]
    x=SimpleNamespace(name='Binance',_ft_has={'ohlcv_candle_limit':499,'funding_fee_candle_limit':1000},
        features=lambda *a:500,_api_async=SimpleNamespace(fetch_ohlcv=fetch),
        _ohlcv_partial_candle=True,verify_candle_type_support=lambda t:None)
    x.ohlcv_candle_limit=MethodType(Exchange.ohlcv_candle_limit,x)
    x._async_get_candle_history=MethodType(Exchange._async_get_candle_history,x)
    return x,calls


def test_native_public_request_size_and_restoration():
    x,calls=fixture();original=x.ohlcv_candle_limit
    install(x,96)
    for tf in ['1h','15m','1m']:
        asyncio.run(x._async_get_candle_history('BTC/USDT:USDT',tf,CandleType.FUTURES))
    asyncio.run(x._async_get_candle_history('BTC/USDT:USDT','1h',CandleType.MARK))
    assert [c['limit'] for c in calls]==[99,99,499,499]
    assert all(c['params']['endTime']>0 for c in calls[:2])
    assert all('endTime' not in c['params'] for c in calls[2:])
    asyncio.run(x._async_get_candle_history('BTC/USDT:USDT','1h',CandleType.FUTURES,since_ms=100000))
    assert 'endTime' not in calls[-1]['params']
    assert x.ohlcv_candle_limit('1h',CandleType.FUNDING_RATE)==1000
    with pytest.raises(ValueError):install(x,96)
    restore(x)
    assert x.ohlcv_candle_limit==original
    assert x.ohlcv_candle_limit('1h',CandleType.FUTURES)==499


def test_overlap_cannot_silently_shorten_required_warmup():
    x,_=fixture();original=x.ohlcv_candle_limit
    with pytest.raises(ValueError):install(x,1440)
    assert x.ohlcv_candle_limit==original


@pytest.mark.parametrize('timeframe,duration',[('1h',3600000),('15m',900000)])
def test_elapsed_final_rest_candle_is_still_provisional_without_successor(timeframe,duration):
    start=1800000000000//duration*duration
    response=('BTC/USDT:USDT',timeframe,CandleType.FUTURES,[[start,1,1,1,1,1]],True)
    assert completed_hint(response,start+duration-1)[-1] is True
    assert completed_hint(response,start+duration)[-1] is True
    assert completed_hint(response,start+duration+1000)[-1] is True
    current=(*response[:3],[[start,1,1,1,1,1],[start+duration,1,1,1,1,1]],True)
    assert completed_hint(current,start+duration+1000)[-1] is True


def test_public_feed_wrapper_is_fully_restored():
    x,_=fixture();original=x._async_get_candle_history
    original_api=x._api_async.fetch_ohlcv
    install(x,96);assert x._async_get_candle_history!=original
    restore(x);assert x._async_get_candle_history==original
    assert x._api_async.fetch_ohlcv==original_api


def test_exchange_confirmed_stream_skips_rest_without_dropping_the_closed_row(monkeypatch):
    from h04_priority_four import closed_stream
    x,calls=fixture();install(x,96)
    expected=('BTC/USDT:USDT','1h',CandleType.FUTURES,[[3600000,10.,12.,9.,11.,15.]],False)
    monkeypatch.setattr(closed_stream,'response',lambda *args:expected)
    result=asyncio.run(x._async_get_candle_history('BTC/USDT:USDT','1h',CandleType.FUTURES))
    assert result==expected and not calls
    restore(x)


def test_native_overlap_remains_bounded_without_shortening_minute_exits():
    x,_=fixture();x._klines={};x._pairs_last_refresh_time={}
    x._config={'candle_type_def':CandleType.FUTURES};x._startup_candle_count=96
    x._process_ohlcv_df=MethodType(Exchange._process_ohlcv_df,x)
    original=x._process_ohlcv_df;install(x,96)
    for tf,interval,expected in [('1h',3600000,99),('15m',900000,99),('1m',60000,200)]:
        ticks=[[1794000000000//interval*interval+i*interval,1.,1.,1.,1.,1.] for i in range(200)]
        frame=x._process_ohlcv_df('BTC/USDT:USDT',tf,CandleType.FUTURES,ticks,True,False)
        assert len(frame)==expected
        assert len(x._klines[('BTC/USDT:USDT',tf,CandleType.FUTURES)])==expected
    restore(x);assert x._process_ohlcv_df==original
