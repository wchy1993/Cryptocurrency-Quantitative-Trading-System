"""Public Binance kline closes; no keys, accounts, trading or synthetic candles.

Only exchange messages with x=true are retained. REST remains the fallback
when the closed suffix is missing, disconnected, stale or non-contiguous.
"""
import json
import asyncio
import math
import threading
import time


DURATIONS={'1h':3_600_000,'15m':900_000}
ENDPOINT='wss://fstream.binance.com/market/stream?streams='


class ConfirmedRows(list):
    """Internal proof of a complete validated suffix; never a REST marker."""
    def __init__(self,rows,canonical,pair,timeframe,source):
        super().__init__(rows)
        self.original_rows=tuple(map(tuple,rows))
        self.canonical=tuple(map(tuple,canonical))
        self.pair=pair;self.timeframe=timeframe
        self.source=source;self.source_snapshot=source.copy(deep=True)
        # Prepare each already-closed symbol while slower symbols are still
        # arriving. Native cache publication remains on its owner thread,
        # after ALL original cache/time/proof checks below.
        import pandas as pd
        columns=['date','open','high','low','close','volume']
        frame=pd.DataFrame(self.canonical,columns=columns)
        frame['date']=pd.to_datetime(frame.date,unit='ms',utc=True)
        if source.date.dt.unit in ('us','ns'):
            frame['date']=frame.date.dt.as_unit(source.date.dt.unit)
        self.prepared_frame=frame.astype({c:float for c in columns[1:]})
        self.prepared_snapshot=self.prepared_frame.copy(deep=True)


class ClosedCandleStream:
    def __init__(self,pairs,log):
        self.symbols={p.replace('/','').split(':')[0]:p for p in pairs}
        self.log=log
        self.rows={}
        self.fault=None
        self.connected=False
        self._mutex=threading.Lock()
        self._stop=threading.Event()
        self._thread=None

    def accept(self,message,now_ms=None):
        data=message.get('data',message)
        k=data.get('k',{})
        if data.get('e')!='kline' or k.get('x') is not True:return False
        pair=self.symbols.get(data.get('s'))
        tf=k.get('i');duration=DURATIONS.get(tf)
        if pair is None or duration is None or k.get('s')!=data.get('s'):return False
        if data.get('st',1)!=1:return False
        now=int(time.time()*1000) if now_ms is None else now_ms
        start=int(k['t']);end=int(k['T']);event=int(data['E'])
        values=tuple(float(k[c]) for c in ['o','h','l','c','v'])
        o,h,l,c,v=values
        # The authoritative x=true close must be internally time-consistent.
        # Host clock skew is not malformed OHLCV: retain the bounded message
        # history, then let complete_suffix enforce the LOCAL closed-bar fence.
        # Even a host clock an hour behind cannot publish a future local bar.
        if (start%duration or end!=start+duration-1 or event<end
                or not all(math.isfinite(x) for x in values)
                or min(o,h,l,c)<=0 or v<0 or h<max(o,l,c) or l>min(o,h,c)):
            raise ValueError('Invalid explicitly closed public kline: '+str((pair,tf,start,end,event,now)))
        row=(start,*values);key=(pair,tf)
        with self._mutex:
            rows=self.rows.setdefault(key,{})
            if start in rows:
                if rows[start]!=row:
                    self.fault='Conflicting exchange-confirmed close: '+pair+' '+tf+' '+str(start)
                    raise ValueError(self.fault)
                return False
            rows[start]=row
            self.rows[key]={t:rows[t] for t in sorted(rows)[-100:]}
        self.log('public_kline_closed',pair=pair,timeframe=tf,row=row,
                 exchange_event_ms=event,received_ms=now,
                 pending_local_close_ms=max(0,end+1-now))
        return True

    def complete_suffix(self,pair,tf,old,now_ms):
        duration=DURATIONS.get(tf)
        if duration is None or old is None or old.empty:return None
        if not old.date.is_unique or not old.date.is_monotonic_increasing:return None
        target=now_ms//duration*duration-duration
        with self._mutex:
            if self.fault:return None
            received=dict(self.rows.get((pair,tf),{}))
        if target not in received:return None
        # The old native cache contains only confirmed REST/stream rows. This
        # function adds actual closed events, never invented zero-volume bars.
        rows={int(r.date.timestamp()*1000):(int(r.date.timestamp()*1000),r.open,r.high,r.low,r.close,r.volume)
              for r in old.itertuples(index=False)}
        canonical=dict(rows)
        for stamp,row in received.items():
            if stamp>target:continue
            if stamp in rows and any(not math.isclose(float(a),float(b),rel_tol=1e-8,abs_tol=1e-10)
                                     for a,b in zip(rows[stamp][1:],row[1:])):
                with self._mutex:self.fault='REST/confirmed-stream revision: '+pair+' '+tf+' '+str(stamp)
                raise ValueError(self.fault)
            rows[stamp]=row
            previous=canonical.get(stamp)
            # Match native concat/groupby exactly, even for tolerated tiny
            # REST/stream rounding differences: first open, max high/volume,
            # min low, last close. No second aggregation/resampling is needed.
            canonical[stamp]=(row if previous is None else
                (stamp,previous[1],max(previous[2],row[2]),min(previous[3],row[3]),row[4],max(previous[5],row[5])))
        stamps=sorted(t for t in rows if t<=target)[-99:]
        if not stamps or stamps[-1]!=target or any(b-a!=duration for a,b in zip(stamps,stamps[1:])):
            return None
        return ConfirmedRows([list(rows[t]) for t in stamps],
            [canonical[t] for t in stamps],pair,tf,old)

    def start(self):
        if self._thread is not None:raise ValueError('Public stream already started')
        self._thread=threading.Thread(target=self._run,name='h04-public-closed-klines',daemon=True)
        self._thread.start()

    def _run(self):
        from websockets.sync.client import connect
        streams=[s.lower()+'@kline_'+tf for s in self.symbols for tf in DURATIONS]
        delay=1
        while not self._stop.is_set():
            try:
                with connect(ENDPOINT+'/'.join(streams),open_timeout=8,close_timeout=2,
                             ping_interval=20,ping_timeout=20,max_queue=512) as socket:
                    self.connected=True
                    self.log('public_stream_connected',streams=len(streams),read_only=True)
                    delay=1
                    while not self._stop.is_set():
                        try:message=socket.recv(timeout=1)
                        except TimeoutError:continue
                        self.accept(json.loads(message))
            except Exception as error:
                self.log('public_stream_unavailable',error=repr(error),rest_fallback=True)
            finally:self.connected=False
            if self.fault:break
            self._stop.wait(delay);delay=min(delay*2,30)

    def stop(self):
        self._stop.set()
        if self._thread is not None:self._thread.join(timeout=4)


def response(exchange,pair,timeframe,kind,now_ms):
    from freqtrade.enums import CandleType
    stream=getattr(exchange,'_h04_closed_stream',None)
    if stream is None or kind!=CandleType.FUTURES or timeframe not in DURATIONS:return None
    old=getattr(exchange,'_klines',{}).get((pair,timeframe,kind))
    rows=stream.complete_suffix(pair,timeframe,old,now_ms)
    return (pair,timeframe,kind,rows,False) if rows is not None else None


def apply_confirmed_cache(exchange,pair,timeframe,kind,ticks,cache,drop_incomplete):
    """Native-equivalent cache update only for this stream's verified suffix.

    REST, one-off reads, minute/mark/funding candles and changed cache inputs
    continue through the original native converter. The fast path skips only
    duplicate grouping/resampling of data already proved unique/continuous.
    """
    from freqtrade.enums import CandleType
    if (type(ticks) is not ConfirmedRows or not cache or drop_incomplete
            or kind!=CandleType.FUTURES or timeframe not in DURATIONS
            or (pair,timeframe)!=(ticks.pair,ticks.timeframe)):
        return None
    key=(pair,timeframe,kind)
    source=getattr(exchange,'_klines',{}).get(key)
    if (source is not ticks.source or not source.equals(ticks.source_snapshot)
            or tuple(map(tuple,ticks))!=ticks.original_rows
            or not ticks.prepared_frame.equals(ticks.prepared_snapshot)):
        return None
    target=int(time.time()*1000)//DURATIONS[timeframe]*DURATIONS[timeframe]-DURATIONS[timeframe]
    if not ticks.canonical or ticks.canonical[-1][0]!=target:return None
    frame=ticks.prepared_frame
    exchange._pairs_last_refresh_time[key]=ticks[-1][0]
    exchange._klines[key]=frame
    return frame


async def ready_response(exchange,pair,timeframe,kind):
    from freqtrade.enums import CandleType
    if kind!=CandleType.FUTURES or timeframe not in DURATIONS:return None
    now_ms=int(time.time()*1000)
    result=response(exchange,pair,timeframe,kind,now_ms)
    stream=getattr(exchange,'_h04_closed_stream',None)
    duration=DURATIONS.get(timeframe)
    if result is not None or stream is None or not duration or not stream.connected:return result
    # A short bounded wait avoids starting a five-second native loop delay
    # while the last close in the same market batch is already in flight.
    # After3.5s use normal REST. Never wait mid-candle, on minute exits, or on
    # account/order operations. All completeness checks remain unchanged.
    deadline=(now_ms//duration*duration+3500)/1000
    while result is None and time.time()<deadline and not stream.fault:
        await asyncio.sleep(.02)
        result=response(exchange,pair,timeframe,kind,int(time.time()*1000))
    return result
