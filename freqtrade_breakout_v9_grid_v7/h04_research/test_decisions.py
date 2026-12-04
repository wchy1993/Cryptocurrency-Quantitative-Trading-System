import json

import numpy as np
import pandas as pd
import pytest

from model import EntryGate, HOURS, SCHEMA, SEQUENCE, STATIC, examples


def book():
    n = 64
    t = np.arange(n)
    return pd.DataFrame(dict(date=pd.date_range('2025-12-30', periods=n, freq='h',tz='UTC'),
        open=100+t/10, close=100.1+t/10, roc4=t/1000, roc24=t/500, close_position=.55,
        last30_return=.001, path_efficiency=.45, eff12=.6, breadth=.61, btc_roc4=.015,
        strength_rank=.67, atr=.98+t/80, atr_slow=.9, volume_ratio=1.1, quote24=5e7,
        family=np.where(t%2==0,2,-1), entry_score=.68, entry_stop_distance=2.2,
        age=2000+t, slope4=.6, slow_breadth=.7))


def gate_path(tmp_path, scope, threshold):
    rng = np.random.default_rng(12)
    weights = {k:rng.normal(0,.1,shape).astype('float32') for k,shape in {
        'first.weight':(10,len(SEQUENCE),3), 'first.bias':(10,), 'second.weight':(10,10,3),
        'second.bias':(10,), 'hidden.weight':(10,20+len(STATIC)), 'hidden.bias':(10,),
        'output.weight':(2,10), 'output.bias':(2,)}.items()}
    meta = dict(schema=SCHEMA, hours=HOURS, sequence=SEQUENCE, static=STATIC, scope=scope,
                threshold=threshold, active_from='2026-01-01T00:00:00+00:00')
    path = tmp_path/'gate.npz'
    np.savez(path, metadata=json.dumps(meta), sequence_center=np.zeros(len(SEQUENCE)),
             sequence_scale=np.ones(len(SEQUENCE)), static_center=np.zeros(len(STATIC)),
             static_scale=np.ones(len(STATIC)), **weights)
    return path


def test_past_window_and_gaps():
    f = book()
    x, context, valid = examples(f, [50])
    truncated = examples(f.iloc[:51], [50])
    for actual, expected in zip(truncated,(x,context,valid)):
        np.testing.assert_array_equal(actual,expected)
    assert valid[0]
    f.loc[45,'date'] += pd.Timedelta(minutes=1)
    assert not examples(f,[50])[2][0]


def test_gate_acts_only_on_eligible_published_entries(tmp_path):
    f = book()
    f.loc[52,'age'] = 100
    f.loc[58,'strength_rank'] = np.nan
    original = f.copy()
    g = EntryGate(gate_path(tmp_path,'continuation',2.))
    result = g.apply(f,'BTC/USDT:USDT')
    changed = np.flatnonzero(result.family.to_numpy()!=original.family.to_numpy())
    assert changed.tolist() == [48,50,54,56]
    pd.testing.assert_frame_equal(result.drop(columns='family'), original.drop(columns='family'))
    pd.testing.assert_frame_equal(f,original)


def test_model_matches_torch(tmp_path):
    torch = pytest.importorskip('torch')
    from train import TemporalModel
    g = EntryGate(gate_path(tmp_path,'all',0.))
    t = TemporalModel().eval()
    t.load_state_dict({k:torch.from_numpy(v) for k,v in g.arrays.items()
                       if k.endswith(('.weight','.bias'))},strict=False)
    x, s, _ = examples(book(),[43,50,60])
    from model import normalize
    xx = normalize(x,g.arrays['sequence_center'],g.arrays['sequence_scale'])
    ss = normalize(s,g.arrays['static_center'],g.arrays['static_scale'])
    with torch.no_grad():
        expected = t(torch.from_numpy(xx), torch.from_numpy(ss)).numpy()
    np.testing.assert_allclose(g.outputs(x,s),expected,atol=1e-6)


def test_native_published_rows_match_full_backtest(tmp_path):
    g = EntryGate(gate_path(tmp_path,'all',2.))
    f = book()
    native = g.apply_published(f, f.iloc[48:54])
    expected = g.apply(f,'BTC/USDT:USDT').iloc[48:54]
    pd.testing.assert_frame_equal(native,expected)


def test_native_trade_index_updates_and_resets(monkeypatch):
    from freqtrade.persistence.custom_data import CustomDataWrapper as C
    from state_index import indexed_trade_state
    monkeypatch.setattr(C,'use_db',False)
    monkeypatch.setattr(C,'custom_data',[])
    previous = C.get_custom_data
    with indexed_trade_state():
        C.set_custom_data(trade_id=3,key='Plan',value={'level':1})
        assert C.get_custom_data(trade_id=3,key='plan')[0].value=={'level':1}
        C.set_custom_data(trade_id=3,key='Plan',value={'level':2})
        assert C.get_custom_data(trade_id=3)[0].value=={'level':2}
        assert C.get_custom_data(trade_id=4)==[]
        C.reset_custom_data()
        assert C.get_custom_data(trade_id=3)==[]
    assert C.get_custom_data is previous
