"""The gate can only use a completed hour, including the market reference."""
import numpy as np
import pandas as pd
from expected_short_edge import EdgeGate,FEATURES,features,needed,predict

def test_future_bars_cannot_change_observed_features():
    rng=np.random.default_rng(805)
    dates=pd.date_range('2022-03-01',periods=350,freq='h',tz='UTC')
    price=100*np.exp(rng.normal(0,.01,len(dates)).cumsum())
    bars=pd.DataFrame(dict(date=dates,close=price,high=price*1.02,low=price*.98,volume=np.arange(len(dates))+1000.))
    benchmark=bars[['date','close']].copy()
    original=features(bars,benchmark)
    cutoff=dates[249]
    bars.loc[bars.date>cutoff,['close','high','low','volume']]*=20.
    benchmark.loc[benchmark.date>cutoff,'close']/=7.
    revised=features(bars,benchmark)
    pd.testing.assert_frame_equal(revised.loc[:cutoff],original.loc[:cutoff])
    assert original.loc[cutoff].notna().all()
    weights=dict(center=[0.]*7,scale=[1.]*7,lower=[-50.]*7,upper=[50.]*7,coef=[0.]*7,intercept=.15)
    assert predict(revised.loc[cutoff],False,weights)==.15
    assert predict(original.iloc[0],True,weights)==-np.inf
    assert 0<needed(.02)<needed(.01)

def test_order_callback_reads_previous_hour():
    class Router:
        def custom_stake_amount(self,*args,**kw):
            return 30.
    class Strategy(EdgeGate,Router):
        def _edge_inputs(self,pair):
            return inputs
    times=pd.date_range('2022-04-01',periods=3,freq='h',tz='UTC')
    inputs=pd.DataFrame({k:[0.,0.,0.] for k in FEATURES[1:]},index=times)
    inputs['close']=100.
    inputs['atr']=1.
    inputs['relative_week']=[1.,-1.,1.]
    rules=Strategy()
    rules.edge=dict(center=[0.]*7,scale=[1.]*7,lower=[-5.]*7,upper=[5.]*7,coef=[0.]*6+[1.],intercept=0.)
    args=('X',100.,20.,None,100.,1.,'quality_rotation','short')
    def sized(t):return rules.custom_stake_amount(args[0],t,*args[1:])
    assert sized(times[1]+pd.Timedelta(minutes=17))==30.
    assert sized(times[2])==0.
    assert sized(times[0])==0.
