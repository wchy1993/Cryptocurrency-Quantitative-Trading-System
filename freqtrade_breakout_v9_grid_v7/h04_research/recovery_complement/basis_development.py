"""Fit four prespecified spread/holding choices on dated pre-2026 minute paths."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from basis import frame_for, still_dislocated
from development import EARLY, STORE, WINDOWS, PoolMinutes, MappedMinutes, simulation
from wallet import HERE, RESULTS, PROJECT, digest


def offers(root, tape, until, threshold, delays):
    directory = root/'data/futures'
    pairs = json.loads((PROJECT/'user_data/strategies/h04_priority_four/frozen_backtest_reference.json').read_bytes())['exchange']['pair_whitelist']
    result = {delay:[] for delay in delays}
    for pair in pairs:
        stem = pair.replace('/','_').replace(':','_')
        if not (directory/(stem+'-1h-futures.feather')).is_file():
            continue
        f = frame_for(directory,pair,threshold,until)
        times, bars = tape.arrays(pair)
        for side, label in ((1,'long'),(-1,'short')):
            rows = f[f['fb_'+label]]
            for delay in delays:
                stamps = rows.index.as_unit('s').asi8 + 3600 + delay*60
                idx = np.minimum(times.searchsorted(stamps), len(times)-1)
                mask = ((times[idx]==stamps) & (stamps<int(until.timestamp()))
                        & still_dislocated(bars[idx,0],rows.mark_close.to_numpy(),side,threshold))
                ok = rows[mask]
                result[delay].extend(zip(stamps[mask], -ok['fb_score_'+label], [pair]*len(ok), [side]*len(ok),
                                         ok.recovery_atr, ok.close))
    return {delay:sorted(vals) for delay,vals in result.items()}


def main():
    selected = HERE/'basis_selection.json'
    if selected.exists():
        raise ValueError('Basis nominee already frozen')
    trials={(th,hr):[] for th in (.003, .005) for hr in (1,3)}
    for root, end in ((EARLY,'2023-12-01'),(STORE,'2026-01-01')):
        tape=PoolMinutes() if root==STORE else MappedMinutes(root/'minutes')
        cutoff=pd.Timestamp(end,tz='UTC')
        for threshold in (.003,.005):
            events=offers(root,tape,cutoff,threshold,(0,1))
            for a,b,source in WINDOWS:
                if source!=root:continue
                start,end=(pd.Timestamp(v,tz='UTC') for v in (a,b))
                for hours in (1,3):
                    trials[threshold,hours].append({str(delay):simulation(rows,tape,root/'data',start,end,(2.,2.,hours))
                                                   for delay,rows in events.items()})
    def rank(folds):
        z=[f['0'] for f in folds]
        return (all(x['ret']>0 for x in z[-2:]),all(x['trades']>=96 for x in z[-2:]),
                np.median([x['payoff'] for x in z])>=.65,sum(x['ret']>0 for x in z),
                float(np.median([x['expectancy_bps'] for x in z])))
    best=max(trials,key=lambda k:rank(trials[k]))
    report=[dict(threshold=k[0],hours=k[1],folds=trials[k]) for k in sorted(trials,key=lambda k:rank(trials[k]),reverse=True)]
    (RESULTS/'basis_development.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    selected.write_text(json.dumps(dict(threshold=best[0],hours=best[1],train_end_exclusive='2026-01-01',
        validation=digest(RESULTS/'basis_development.json'), sources={f:digest(HERE/f) for f in
        ('BasisOnly.py','basis.py','basis_plan.json','basis_development.py','development.py')}),indent=2)+'\n',encoding='utf8')
    for z in report:
        print(z['threshold'],z['hours'],[[round(x['0'][k],2) for k in ('trades','ret','win','payoff')] for x in z['folds']],
              '60s delay', [round(x['1']['ret'],2) for x in z['folds']])


if __name__=='__main__':main()
