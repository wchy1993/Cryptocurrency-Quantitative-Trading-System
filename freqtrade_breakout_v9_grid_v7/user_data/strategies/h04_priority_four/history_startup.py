"""Fetch missing completed public candles on restart, never account endpoints."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import pandas as pd
import requests
from .continuation.data import OHLCV, normalize


def bridge_public_gaps(history, pairs, logger, now=None):
    now=pd.Timestamp(now or datetime.now(timezone.utc))
    end=int(now.timestamp()*1000)
    jobs=[]
    for pair in pairs:
        for tf,seconds in [('1h',3600),('15m',900)]:
            old=history.get(pair,tf)
            latest=pd.Timestamp(old.date.iloc[-1])
            # Native overlap is 96 candles. Leave a four-candle safety overlap.
            if (now-latest).total_seconds()>92*seconds:
                jobs.append((pair,tf,seconds,latest))
    def fetch(job):
        pair,tf,seconds,latest=job
        start=int(latest.timestamp()*1000)
        rows=[];session=requests.Session()
        while start+seconds*1000<=end:
            result=session.get('https://fapi.binance.com/fapi/v1/klines',params={
                'symbol':pair.split(':')[0].replace('/',''),'interval':tf,
                'startTime':start,'endTime':end-1,'limit':1000},timeout=30)
            result.raise_for_status();batch=result.json()
            if not batch:raise ValueError('Public history ended before completed target: '+pair)
            rows.extend(batch)
            following=int(batch[-1][0])+seconds*1000
            if following<=start:raise ValueError('Nonadvancing public history')
            start=following
        fresh=pd.DataFrame([[pd.Timestamp(r[0],unit='ms',tz='UTC'),*[float(v) for v in r[1:6]]]
                            for r in rows[:-1]],columns=OHLCV)
        fresh=normalize(fresh,seconds,now)
        merged=history.merge(pair,tf,fresh,now)
        target=now.floor('1h' if tf=='1h' else '15min')-pd.Timedelta(seconds=seconds)
        # The final REST row has no successor confirmation, even at an elapsed
        # boundary. Leave at most one closed row for the native overlap to fill.
        if not target-pd.Timedelta(seconds=seconds)<=merged.date.iloc[-1]<=target:
            raise ValueError('Startup history gap remains: '+pair)
        return dict(pair=pair,timeframe=tf,rows=len(fresh),latest=str(merged.date.iloc[-1]))
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending=[pool.submit(fetch,j) for j in jobs]
        for job in as_completed(pending):
            logger('startup_public_gap_filled',**job.result())
    return len(jobs)
