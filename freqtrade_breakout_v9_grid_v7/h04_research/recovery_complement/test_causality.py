import numpy as np
import pandas as pd

from wallet import native  # Load the frozen strategy package and native research paths.
from DualOnly import DualOnly
from ProtectedContinuation import protected_stop
from basis import still_dislocated
from h04_priority_four.legacy.recovery_math import Parameters
from quarter import features
from quiet import QuietClock


def test_simultaneous_primary_open_is_not_visible_early():
    idx = pd.to_datetime(['2024-01-01 01:00', '2024-01-01 02:00'], utc=True)
    clock = QuietClock(pd.DataFrame(dict(entries=[1,0], exits=[0,1]), index=idx))
    now = int(idx[0].timestamp())
    assert clock.allowed(now) and not clock.allowed(now+60)
    assert clock.positions_before(now+3600)==1 and clock.positions_before(now+3660)==0
    assert not clock.allowed(now+6*3600-60) and clock.allowed(now+6*3600)


def test_protection_waits_for_a_real_close_and_never_loosens():
    assert protected_stop(100,2,93,1,102.99,1)==93
    assert np.isclose(protected_stop(100,2,93,1,103,1),102.2)
    assert protected_stop(100,2,104,1,101,1)==104
    assert np.isclose(protected_stop(100,2,108,-1,97,2),97.8)
    assert protected_stop(100,2,96,-1,100.5,2)==96
    assert not still_dislocated(99.85,100,1,.003)
    assert still_dislocated(99.6,100,1,.003) and still_dislocated(100.4,100,-1,.003)


def test_dual_risk_depends_on_funded_signal_and_entry_quote():
    original=Parameters(stop_atr=3.5,target_atr=1.5,direction_overrides={'short':{'stop_atr':4.}})
    setup=pd.Series(dict(fb_tier='dislocation',close=99.6,basis_mark=100.,basis_valid=True,
                         basis_atr=1.,fb_valid=True,recovery_atr=.5))
    spread=DualOnly._parameters(original,'dislocation')
    assert spread.hold_hours==3 and spread.stop_atr==spread.target_atr==2.
    assert DualOnly._entry_plan(setup,99.8,1,spread) is None
    assert np.isclose(DualOnly._entry_plan(setup,99.6,1,spread)['stop'],97.6)
    assert setup.recovery_atr==.5
    setup['fb_tier']='short'
    original_short=DualOnly._parameters(original,'short')
    plan=DualOnly._entry_plan(setup,99.6,-1,original_short)
    assert np.isclose(plan['stop'],101.6) and np.isclose(plan['target'],98.85)


def test_quarter_uses_only_synchronized_closed_mark_and_hour(tmp_path):
    idx = pd.date_range('2023-10-01',periods=730*4,freq='15min',tz='UTC')
    base = pd.DataFrame(dict(date=idx,open=100.,high=100.5,low=99.5,close=100.,volume=100_000.))
    hourly = base.iloc[::4].copy()
    stem='BTC_USDT_USDT'
    hourly.to_feather(tmp_path/(stem+'-1h-futures.feather'))
    base.to_feather(tmp_path/(stem+'-15m-futures.feather'))
    mark=pd.Series(100.5,index=idx,name='mark').to_frame()
    mark.to_parquet(tmp_path/(stem+'.parquet'))
    times=idx.as_unit('s').asi8+840
    prices=np.repeat(np.array([[100.,100.5,99.5,100.,100_000.]]),len(times),axis=0)
    class Tape:
        def arrays(self,pair):
            return times,prices
    def run(until=None):
        return features(tmp_path,tmp_path,'BTC/USDT:USDT',Tape(),.003,until=until)
    full=run()
    t=idx[-12]
    assert full.loc[t,'fb_long'] and not full.loc[t,'fb_short']
    prefix=run(t+pd.Timedelta(minutes=15))
    pd.testing.assert_frame_equal(full.loc[:t],prefix)
    hourly.loc[hourly.date>=t,'high']=160.
    hourly.to_feather(tmp_path/(stem+'-1h-futures.feather'))
    assert run().at[t,'recovery_atr']==full.at[t,'recovery_atr']
    prices[-12,3]=96.
    assert not run().at[t,'fb_valid']
