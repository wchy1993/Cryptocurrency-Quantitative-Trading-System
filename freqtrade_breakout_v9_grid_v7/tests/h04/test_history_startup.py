from types import SimpleNamespace
import pandas as pd
import pytest
from h04_priority_four.history_startup import bridge_public_gaps
from h04_priority_four.continuation.data import OHLCV


@pytest.mark.parametrize('successor_present',[True,False])
def test_startup_only_fetches_missing_closed_public_history(monkeypatch,successor_present):
    now=pd.Timestamp('2026-11-14T14:10:00Z');pair='BTC/USDT:USDT'
    frames={'1h':pd.DataFrame([[now.floor('h')-pd.Timedelta(hours=1),1.,2.,.5,1.,3.]],columns=OHLCV),
            '15m':pd.DataFrame([[now.floor('h')-pd.Timedelta(hours=30),1.,2.,.5,1.,3.]],columns=OHLCV)}
    history=SimpleNamespace(get=lambda p,tf:frames[tf])
    def merge(p,tf,fresh,asof):
        assert tf=='15m' and (fresh.date+pd.Timedelta(minutes=15)<=asof).all()
        frames[tf]=fresh
        return fresh
    history.merge=merge;calls=[]
    def get(url,params,timeout):
        assert url=='https://fapi.binance.com/fapi/v1/klines'
        assert params['symbol']=='BTCUSDT' and params['interval']=='15m'
        assert set(params)=={'symbol','interval','startTime','endTime','limit'}
        calls.append(params)
        dates=pd.date_range(pd.Timestamp(params['startTime'],unit='ms',tz='UTC'),now.floor('15min'),freq='15min')
        if not successor_present:dates=dates[:-1]
        return SimpleNamespace(raise_for_status=lambda:None,json=lambda:[[int(t.timestamp()*1000),1,2,.5,1,3] for t in dates])
    monkeypatch.setattr('h04_priority_four.history_startup.requests.Session',lambda:SimpleNamespace(get=get))
    logs=[]
    assert bridge_public_gaps(history,[pair],lambda event,**kw:logs.append((event,kw)),now)==1
    assert len(calls)==1 and logs[0][0]=='startup_public_gap_filled'
    expected='2026-11-14T13:45:00Z' if successor_present else '2026-11-14T13:30:00Z'
    assert frames['15m'].date.iloc[-1]==pd.Timestamp(expected)
