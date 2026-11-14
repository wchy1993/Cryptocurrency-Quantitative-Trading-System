"""Request only the recent overlap; recursive indicators use full local history."""
import time
from freqtrade.enums import CandleType
from ..public_candles import completed_hint
from ..public_budget import PublicCandleBudget


def install(exchange, startup_candles):
    if not 0 <= startup_candles < 98:
        raise ValueError('99-candle overlap cannot satisfy this startup requirement')
    if hasattr(exchange, '_structural_original_candle_limit'):
        raise ValueError('Public feed overlap already installed')
    original=exchange.ohlcv_candle_limit

    def limit(timeframe, candle_type, since_ms=None):
        value=original(timeframe,candle_type,since_ms)
        if candle_type==CandleType.FUTURES and timeframe in {'1h','15m'}:
            return min(value,99)
        return value

    exchange._structural_original_candle_limit=original
    exchange.ohlcv_candle_limit=limit
    api=getattr(exchange,'_api_async',None)
    candle_fetch=getattr(api,'fetch_ohlcv',None)
    if candle_fetch is not None:
        async def fresh_candles(symbol,timeframe='1m',since=None,limit=None,params=None):
            params=dict(params or {})
            if since is None and timeframe in {'1h','15m'} and ':USDT' in symbol and not params.get('price'):
                params.setdefault('endTime',int(time.time()*1000))
            return await candle_fetch(symbol,timeframe=timeframe,since=since,limit=limit,params=params)
        exchange._h04_original_api_candles=candle_fetch
        api.fetch_ohlcv=fresh_candles
    fetch=getattr(exchange,'_async_get_candle_history',None)
    if fetch is not None:
        budget=PublicCandleBudget()
        async def recent(pair,timeframe,candle_type,since_ms=None):
            if since_ms is None:
                from ..closed_stream import ready_response
                confirmed=await ready_response(exchange,pair,timeframe,candle_type)
                if confirmed is not None:return confirmed
            weight=1 if candle_type==CandleType.FUTURES and timeframe in {'1h','15m'} else 10
            response=await budget.fetch(lambda:fetch(pair,timeframe,candle_type,since_ms=since_ms),weight)
            return completed_hint(response,int(time.time()*1000)) if since_ms is None else response
        exchange._h04_original_public_history=fetch
        exchange._async_get_candle_history=recent
    process=getattr(exchange,'_process_ohlcv_df',None)
    if process is not None:
        def bounded(pair,timeframe,c_type,ticks,cache,drop_incomplete):
            from ..closed_stream import apply_confirmed_cache
            confirmed=apply_confirmed_cache(exchange,pair,timeframe,c_type,ticks,cache,drop_incomplete)
            if confirmed is not None:return confirmed
            frame=process(pair,timeframe,c_type,ticks,cache,drop_incomplete)
            if c_type==CandleType.FUTURES and timeframe in {'1h','15m'}:
                frame=frame.tail(99).reset_index(drop=True)
                if cache:exchange._klines[(pair,timeframe,c_type)]=frame
            return frame
        exchange._h04_original_public_process=process
        exchange._process_ohlcv_df=bounded


def restore(exchange):
    original=getattr(exchange,'_structural_original_candle_limit',None)
    if original is not None:
        exchange.ohlcv_candle_limit=original
        del exchange._structural_original_candle_limit

    fetch=getattr(exchange,'_h04_original_public_history',None)
    if fetch is not None:
        exchange._async_get_candle_history=fetch
        del exchange._h04_original_public_history

    process=getattr(exchange,'_h04_original_public_process',None)
    if process is not None:
        exchange._process_ohlcv_df=process
        del exchange._h04_original_public_process

    candles=getattr(exchange,'_h04_original_api_candles',None)
    if candles is not None:
        exchange._api_async.fetch_ohlcv=candles
        del exchange._h04_original_api_candles
