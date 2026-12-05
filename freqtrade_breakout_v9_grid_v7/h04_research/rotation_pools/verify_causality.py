"""Recompute physically truncated reference books and match the native published offers."""
import numpy as np
import pandas as pd
from freqtrade.data.history import load_pair_history
from freqtrade.enums import CandleType
from inputs import ALL, DATA, HERE, PACKAGE, POOLS, REFERENCE, read_json, save_json
from reference_signals import clears_reference, reference_signals
from replay_pool import START, completed
from h04_priority_four.legacy.QualityRotationPolicy import Parameters


def check_ties():
    scores = np.array([[3.,2.,2.,2.,1.],[-np.inf,2.,-np.inf,1.,-np.inf]])
    ref = np.array([0,2,4])
    np.testing.assert_array_equal(clears_reference(scores,ref,2),
                          [[True,True,True,False,False],[False,True,False,True,False]])


def verify():
    check_ties()
    selected=read_json(HERE/'results'/'selection.json')['selected']
    params=Parameters(**read_json(PACKAGE/'legacy'/'quality_rotation_p2_extension25.json'))
    folder=completed('p60',selected)
    pairs=sorted(ALL)
    frames={p:load_pair_history(pair=p,timeframe='1h',datadir=DATA,data_format='feather',
                                candle_type=CandleType.FUTURES) for p in pairs}
    checks=[]
    for date in ('2025-04-01','2026-06-01'):
        cutoff=pd.Timestamp(date,tz='UTC')
        prefix={p:f[f.date+pd.Timedelta(hours=1)<=cutoff] for p,f in frames.items()}
        last=cutoff-pd.Timedelta(hours=1)
        book,signals,consensus=reference_signals(prefix,pairs,REFERENCE,params,selected=='anchor_rebound',end=last)
        stamps = pd.to_datetime(book['times']+3600,unit='s',utc=True)
        total=0
        for j,p in enumerate(pairs):
            source=pd.read_feather(folder/'signals'/(p.replace('/','_').replace(':','_')+'.feather'))
            clock=source.date+pd.Timedelta(hours=1)
            part=source[clock.between(START,cutoff)]
            offer_time=clock.loc[part.index]
            ix=stamps.get_indexer(offer_time)
            if (ix<0).any():
                raise ValueError('A native clock is absent in the truncated book')
            allowed=signals['entry_short'][ix,j] & offer_time.dt.hour.mod(params.rebalance_hours).eq(0).to_numpy()
            np.testing.assert_array_equal(part.enter_short.eq(1).to_numpy(),allowed)
            expected=[f'quality_rotation_q{s:.8f}' for s in signals['score_short'][ix[allowed],j]]
            assert part.loc[allowed,'enter_tag'].tolist()==expected
            total+=int(allowed.sum())
        # Add/remove both reference and non-reference tradable markets. Scoring
        # and budget weights for shared assets must stay invariant.
        small=sorted(POOLS['mix30'])
        b,s,c=reference_signals(prefix,small,REFERENCE,params,selected=='anchor_rebound',end=last)
        cols=[pairs.index(p) for p in small]
        np.testing.assert_array_equal(b['times'],book['times'])
        for key in ('entry_short','score_short','target_atr_short','regime_exit_short','rank_exit_short'):
            np.testing.assert_array_equal(s[key],signals[key][:,cols])
        np.testing.assert_array_equal(c['short']['weight'],consensus['short']['weight'][:,cols])
        checks.append(dict(last_available=str(cutoff),assets=len(pairs),hour_rows=len(stamps),verified_offers=total,
                           invariant_assets=len(small)))
        del book,signals,consensus,b,s,c
    save_json(HERE/'results'/'causality.json',dict(chosen=selected,tie_check=True,prefixes=checks))
    print(checks,flush=True)


if __name__=='__main__':
    verify()
