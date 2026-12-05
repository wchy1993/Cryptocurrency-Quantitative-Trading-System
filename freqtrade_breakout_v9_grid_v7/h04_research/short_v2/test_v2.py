"""Check closed-bar causality, input isolation and V2 stop/target wiring."""
import sys
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from ccxt import TICK_SIZE
from freqtrade.configuration import Configuration
from freqtrade.configuration.config_validation import validate_config_consistency
from freqtrade.persistence import LocalTrade
from freqtrade.resolvers import StrategyResolver

from paths import CHOICE,MODEL,PROJECT,RESULTS,STRATEGY,read_json
sys.path.insert(0,str(STRATEGY.parent))
import WeaknessRetestShort as impl


def candles(seed,n=1200):
    rng=np.random.default_rng(seed)
    close=100*np.exp(np.cumsum(rng.normal(0,.01,n)))
    opening=np.r_[close[0],close[:-1]]
    return pd.DataFrame(dict(date=pd.date_range('2022-01-01',periods=n,freq='h',tz='UTC'),open=opening,close=close,
        high=np.maximum(opening,close)*1.005,low=np.minimum(opening,close)*.995,volume=rng.uniform(1e5,5e5,n)))


def test_strict_features_and_warmup():
    coin,btc=candles(7),candles(13)
    a=impl.candidates(coin,btc)
    b=impl.candidates(coin.iloc[:940],btc.iloc[:940])
    assert not a[0].iloc[:719].any(axis=None)
    assert a[0].iloc[719:].any(axis=None)
    for full,cut in zip(a,b):
        np.testing.assert_allclose(full.iloc[:940],cut,equal_nan=True)
    illiquid=coin.assign(volume=1.)
    assert not impl.candidates(illiquid,btc)[0].any(axis=None)


def test_frozen_network_scores_live_batches_identically():
    x=impl.candidates(candles(7),candles(13))[1].dropna().tail(18)
    m=read_json(MODEL)
    np.testing.assert_allclose(impl.predict(x,m),np.vstack([impl.predict(x.iloc[[i]],m) for i in range(len(x))]),atol=1e-12)
    assert all(len(net)==3 for net in m['networks'])


def test_gate_and_exit_attribution(monkeypatch):
    signals=pd.DataFrame({'break':[True,True,False],'retest':[False,False,True],'rejection':[False]*3})
    features=pd.DataFrame(index=range(3))
    m={'thresholds':{'break':{'model_selective':.1}}}
    monkeypatch.setattr(impl,'predict',lambda x,m:np.array([[.09,.08],[.01,.24]]))
    assert impl.decide(signals,features,'break','model_selective',m).tolist()==['','W','']
    assert impl.decide(signals,features,'break','rule_quick',None).tolist()==['Q','Q','']


def test_training_and_external_reserves_are_disjoint():
    trained=read_json(RESULTS/'training.json')
    groups=read_json(RESULTS/'external_members.json')['baskets']
    a,b=map(set,(groups['outside_a'],groups['outside_b']))
    assert len(a)==len(b)==20 and not a & b and not (a|b)&set(trained['pairs'])
    assert pd.Timestamp(trained['train_dates'][1])+timedelta(hours=72)<pd.Timestamp('2023-06-01',tz='UTC')
    assert pd.Timestamp(trained['calibration_dates'][1])+timedelta(hours=72)<pd.Timestamp('2023-12-01',tz='UTC')


@pytest.mark.parametrize('suffix,target,hours',[('Q',97.6,36),('W',95.5,48)])
def test_paper_load_and_native_stops(monkeypatch,suffix,target,hours):
    monkeypatch.chdir(PROJECT)
    cfg=Configuration.from_files(['config.weakness-v2.paper.json'])
    actual=StrategyResolver.load_strategy(cfg)
    validate_config_consistency(cfg)
    assert cfg['dry_run'] and cfg['max_open_trades']==1 and cfg['dry_run_wallet']==3000
    assert (actual.scope,actual.profile)==tuple(read_json(CHOICE)[k] for k in ('scope','profile'))
    tag='cs1|0.03|100|1.2|2000|'+suffix
    now=pd.Timestamp('2026-01-01',tz='UTC')
    trade=LocalTrade(pair='ETH/USDT:USDT',open_rate=100.,amount=2.,stake_amount=20.,is_short=True,open_date=now,
                     leverage=10.,price_precision=.01,precision_mode_price=TICK_SIZE,enter_tag=tag,fee_open=.0008,fee_close=.0008)
    trade.recalc_open_trade_value()
    trade.adjust_stop_loss(100.,actual.stoploss,initial=True)
    actual.ft_stoploss_adjust(100.,trade,now,0.,0,after_fill=True)
    assert trade.stop_loss==103.
    assert actual.custom_roi(trade.pair,trade,now,0,tag,'short')==pytest.approx(trade.calc_profit_ratio(target))
    assert actual.custom_exit(trade.pair,trade,now+timedelta(hours=hours-1),100,0) is None
    assert actual.custom_exit(trade.pair,trade,now+timedelta(hours=hours),100,0)=='time_exit'
    assert impl.read_plan('cs1|0.03|100|1.2|2000|Z') is None
    with pytest.raises(ValueError,match='backtest mode'):
        impl.WeaknessRetestShort(dict(cfg,short_v2_research={'scope':'break','profile':'rule_quick'}))
