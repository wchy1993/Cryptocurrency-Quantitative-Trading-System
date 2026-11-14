import pandas as pd
import pytest
from h04_priority_four.legacy.realtime_data import ClosedHistory, normalized


@pytest.mark.parametrize('shape',['append','revise','sparse','duplicate'])
def test_legacy_overlap_optimization_matches_original_normalization(tmp_path,shape):
    raw=pd.DataFrame(dict(date=pd.date_range('2025-01-01',periods=5001,freq='h',tz='UTC'),
                         open=100.,high=102.,low=98.,close=101.,volume=20.))
    pair='BTC/USDT:USDT';old=raw.iloc[:5000].copy()
    fresh=raw.iloc[-99:].copy()
    if shape=='revise':fresh.loc[fresh.index[4],'close']=100.5
    if shape=='sparse':fresh=fresh.iloc[::2]
    if shape=='duplicate':fresh=pd.concat([fresh,fresh.iloc[-2:]])
    now=raw.date.iloc[-1]+pd.Timedelta(hours=1)
    h=ClosedHistory.__new__(ClosedHistory);h.frames={pair:old};h.cache=tmp_path
    expected=normalized(pd.concat([old,fresh],ignore_index=True),now)
    pd.testing.assert_frame_equal(h.merge(pair,fresh,now),expected,check_exact=True)
