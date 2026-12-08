"""Check structural signal causality and settling-time coverage against the frozen inputs."""
from collections import Counter

import numpy as np
import pandas as pd

from funded import RESULTS, STORE, save_json
from h04_accepted_floor import accepted_three
from h04_breakout_structure import failed_shape, shape_frame


COLS = ['family', 'entry_stop_distance', 'entry_score', 'shape_extra', 'shape_quality', 'shape_pivot', 'shape_prev_close']


def check_causal_rows():
    counts = Counter()
    checks = []
    for path in sorted((STORE/'features').glob('*.feather')):
        source = pd.read_feather(path)
        f = source.loc[source.date < pd.Timestamp('2026-01-01', tz='UTC')].reset_index(drop=True)
        dev = (f.date.ge(pd.Timestamp('2024-01-01', tz='UTC')) & f.member.eq(True)
               & f.age.ge(1440) & f.q_ready.eq(True))
        base = shape_frame(f, 'probe')
        retest = shape_frame(f, 'retest')
        extra = shape_frame(f, 'expansion')
        fragile = dev & f.family.eq(2) & base.shape_quality.lt(.5)
        new = dev & f.family.eq(0) & retest.family.eq(2)
        added = dev & extra.shape_extra
        if (new & ~fragile.shift(fill_value=False)).any():
            raise ValueError('Delayed signal has no preceding eligible fragile event')
        if not (extra.loc[added,'entry_stop_distance'].gt(0).all() and extra.loc[added,'q_ready'].eq(True).all()):
            raise ValueError('Expansion with incomplete confirmation')
        if not (base.loc[dev,'shape_quality'].dropna().between(0,1).all() and base.family.equals(f.family)):
            raise ValueError('Probe changed admission or produced an invalid quality')
        counts.update(dict(pairs=1, impulses=int((dev & f.family.abs().eq(1)).sum()),
                           continuations=int((dev & f.family.abs().eq(2)).sum()), weak=int(fragile.sum()),
                           recovered_after_hour=int(new.sum()), new_expansion=int(added.sum())))
        if path.name.split('_')[0] not in ('BTC','ETH','SOL','DOGE','LINK','XMR'):
            continue
        events = (dev & (f.family.ne(0) | new | added)).to_numpy().nonzero()[0]
        picks = sorted(set([*events[:2], *events[len(events)//2:len(events)//2+2], *events[-2:],
                            *new.to_numpy().nonzero()[0][:1], *added.to_numpy().nonzero()[0][:1]]))
        for profile, calc in [('probe',base), ('retest',retest), ('expansion',extra)]:
            for i in picks:
                ref = calc.loc[[i], COLS]
                for left in (0, max(0,i-95)):
                    short = shape_frame(f.iloc[left:i+1], profile).loc[[i],COLS]
                    pd.testing.assert_frame_equal(ref, short, check_exact=True)
                    checks.append((path.stem, i, profile, left))
    return dict(development=dict(counts), compared_prefix_and_live_window_rows=len(checks),
                compared_pairs=sorted({c[0] for c in checks}))


def check_failure():
    verdicts = 0
    for sign in (1, -1):
        entry = pd.Timestamp('2025-02-02 12:00', tz='UTC')
        origin = dict(side=sign, entry_hour=int(entry.timestamp()), anchor=100.+sign, pivot=100., atr=2., quality=.5)
        def trial(age, close, prev, second, last, now_after_close, expected, ready=True):
            nonlocal verdicts
            d = entry + pd.Timedelta(hours=age)
            row = pd.Series(dict(date=d,close=100.+sign*close,shape_prev_close=100.+sign*prev,q_ready=ready,
                                 qclose1=100.,qclose2=100.+sign*second,qclose3=100.+sign*last))
            obs = failed_shape(origin,row,100.+sign*close,int(d.timestamp()+3600+now_after_close))
            if obs != expected:
                raise ValueError(f'Unexpected failed-structure decision at {age=}, {sign=}')
            verdicts += 1
        trial(1,-1.,1.,-1.,-1.2,0,True)
        trial(1,-.2,-1.,-1.,-1.2,0,False)
        trial(1,-1.,1.,-1.,-1.2,-1,False)
        trial(0,-1.,1.,-1.,-1.2,0,False)
        trial(2,-1.,-1.,1.,.5,0,True)
        trial(13,-1.,-1.,1.,.5,0,False)
        trial(2,2.,-1.,1.,.5,0,False)
        trial(2,-1.,-1.,1.,.5,0,False,ready=False)
    return verdicts


def fixing_coverage():
    intervals = Counter()
    pairs = 0
    for path in sorted((STORE/'data/futures').glob('*-1h-funding_rate.feather')):
        rates = pd.read_feather(path, columns=['date','open'])
        window = rates.date.between(pd.Timestamp('2024-01-01',tz='UTC'),pd.Timestamp('2026-12-01',tz='UTC'),inclusive='left')
        dates = rates.loc[window,'date']
        if dates.empty or not dates.is_monotonic_increasing or dates.duplicated().any():
            raise ValueError(f'Invalid funding dates {path.name}')
        pairs += 1
        spans = dates.diff().dropna().dt.total_seconds()/3600
        intervals.update({str(hours):int(n) for hours,n in spans.value_counts().items()})
    return dict(pairs=pairs, observed_interval_hours=dict(sorted(intervals.items(),key=lambda k:float(k[0]))))


def check_accepted_floor():
    times = np.arange(60, 361, 60)
    bars = np.zeros((len(times),5))
    bars[:,3] = [99,102,102,102,80,70]
    assert accepted_three(times, bars, 300, 120, 102)
    assert not accepted_three(times, bars, 240, 120, 102)
    assert not accepted_three(times, bars, 300, 121, 102)
    assert not accepted_three(times[[0,1,3,4,5]], bars[[0,1,3,4,5]], 300, 60, 102)
    assert not accepted_three(times, bars, 360, 120, 102)
    return 5


if __name__ == '__main__':
    result = dict(causal=check_causal_rows(), failure_directional_cases=check_failure(),
                  accepted_floor_clock_cases=check_accepted_floor(), recorded_fixings=fixing_coverage())
    save_json(RESULTS/'input_checks.json', result)
    print(result)

