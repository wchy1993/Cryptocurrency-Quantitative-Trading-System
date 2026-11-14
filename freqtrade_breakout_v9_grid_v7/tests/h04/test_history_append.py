from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from h04_priority_four.continuation.data import ClosedHistory,normalize,filename

def history(tmp_path,n=4000):
 raw=pd.DataFrame(dict(date=pd.date_range('2025-01-01',periods=n,freq='15min',tz='UTC'),open=100.,high=102.,low=98.,close=101.,volume=20.))
 h=ClosedHistory.__new__(ClosedHistory);h.cache=tmp_path;h.frames={filename('BTC/USDT:USDT','15m'):raw.iloc[:-3].copy()}
 return h,raw

def test_append_preserves_full_normalize_semantics_and_no_future(tmp_path):
 h,raw=history(tmp_path);fresh=raw.iloc[-96:].copy();asof=raw.date.iloc[-1]+pd.Timedelta(minutes=15)
 future=pd.DataFrame([dict(date=asof,open=100.,high=102.,low=98.,close=101.,volume=20.)])
 expected=normalize(pd.concat([h.get('BTC/USDT:USDT','15m'),fresh,future],ignore_index=True),900,asof)
 actual=h.merge('BTC/USDT:USDT','15m',pd.concat([fresh,future],ignore_index=True),asof)
 pd.testing.assert_frame_equal(actual,expected)
 previous=actual
 assert h.merge('BTC/USDT:USDT','15m',fresh,asof) is previous

def test_append_still_rejects_revision_and_internal_gap(tmp_path):
 h,raw=history(tmp_path);fresh=raw.iloc[-96:].copy();asof=raw.date.iloc[-1]+pd.Timedelta(minutes=15)
 bad=fresh.copy();bad.loc[bad.index[0],'close']=100.5
 with pytest.raises(ValueError,match='revision'):h.merge('BTC/USDT:USDT','15m',bad,asof)
 # Fresh data overlaps history but omits the first newly required candle.
 gap=fresh.drop(index=raw.index[-3])
 with pytest.raises(ValueError,match='Missing appended'):h.merge('BTC/USDT:USDT','15m',gap,asof)

@pytest.mark.parametrize('timeframe,minutes',[('1h',60),('15m',15)])
def test_missing_middle_new_candle_is_rejected_before_persisting(tmp_path,timeframe,minutes):
 pair='BTC/USDT:USDT'
 raw=pd.DataFrame(dict(date=pd.date_range('2026-11-12',periods=5,freq=f'{minutes}min',tz='UTC'),
                      open=100.,high=102.,low=98.,close=101.,volume=20.))
 h=ClosedHistory.__new__(ClosedHistory);h.cache=tmp_path
 h.frames={filename(pair,timeframe):raw.iloc[:2].copy()}
 before=h.get(pair,timeframe).copy()
 # First new candle is consecutive; only the middle new candle is missing.
 fresh=raw.drop(index=3)
 with pytest.raises(ValueError,match='Missing internal appended'):
  h.merge(pair,timeframe,fresh,raw.date.iloc[-1]+pd.Timedelta(minutes=minutes))
 pd.testing.assert_frame_equal(h.get(pair,timeframe),before)
 assert not (tmp_path/filename(pair,timeframe)).exists()
