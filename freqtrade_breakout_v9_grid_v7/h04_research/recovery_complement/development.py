"""Select on four past blocks using next-minute market fills; no 2026 outcome is available here."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd

from signals import EXITS, FAMILIES, build, hourly_inputs
from wallet import HERE, PROJECT, RESULTS, digest
from inputs import PoolMinutes
from mapped_minutes import MappedMinutes
from minute_risk import fixings

STORE = PROJECT / 'research/h04_deep'
EARLY = STORE / 'standalone_short/early'
WINDOWS = [('2021-12-01','2022-12-01',EARLY), ('2022-12-01','2023-12-01',EARLY),
           ('2024-01-01','2025-01-01',STORE), ('2025-01-01','2026-01-01',STORE)]
FEE = .0013


def panel(root, stop):
    directory = root/'data/futures'
    markets = json.loads((PROJECT/'user_data/strategies/h04_priority_four/frozen_backtest_reference.json').read_bytes())['exchange']['pair_whitelist']
    btc = hourly_inputs(directory, 'BTC/USDT:USDT')[0].close.loc[lambda x:x.index<stop]
    offers = {f:[] for f in FAMILIES}
    for pair in markets:
        stem = pair.replace('/','_').replace(':','_')
        if not (directory/(stem+'-1h-futures.feather')).is_file():
            continue
        bars, rates = hourly_inputs(directory, pair)
        frame = build(bars.loc[bars.index<stop], btc, rates.loc[rates.index<stop])
        if frame.empty: continue
        for family in FAMILIES:
            for sign,side in ((1,'long'),(-1,'short')):
                sub = frame.loc[frame[family+'_'+side].notna()]
                times = sub.index.as_unit('s').asi8 + 3600
                offers[family].extend(zip(times, -sub[family+'_'+side].to_numpy(), [pair]*len(sub),
                                          [sign]*len(sub), sub.recovery_atr.to_numpy(), sub.close.to_numpy()))
    return {family:sorted(rows) for family,rows in offers.items()}


def simulation(rows, tape, data, start, end, payoff):
    stop_mult, target_mult, hours = payoff
    start, end = int(start.timestamp()), int(end.timestamp())
    capacity, capital, peak, maxdd = 3000., 3000., 3000., 0.
    busy = start - 1
    closed = {}
    pnl = []
    for stamp, _, pair, side, atr, signal_price in rows:
        if stamp<start or stamp<=busy or stamp-closed.get(pair,0)<3*3600:continue
        if stamp>=end:break
        times, bars = tape.arrays(pair)
        i = times.searchsorted(stamp)
        terminal = min(stamp+hours*3600, end-60)
        j = times.searchsorted(terminal,side='right')
        if i<20 or j<=i+1 or times[i]!=stamp or times[j-1]!=terminal or j-i!=(terminal-stamp)//60+1:continue
        opening, high, low = bars[i:j,0], bars[i:j,1], bars[i:j,2]
        price = opening[0]
        if abs(price-signal_price)>.5*atr or stop_mult*atr/price>=.12:continue
        stop = price-side*stop_mult*atr
        target = price+side*target_mult*atr
        if min(target,stop)<=0:continue
        amount = min(.99*capital*.005/(atr*stop_mult+FEE*(price+stop)), .99*capital/price,
                     .05*np.median(bars[i-20:i,4]))
        if amount*price<6 or amount>.05*bars[i,4]:continue
        hit = np.flatnonzero(low<=stop if side==1 else high>=stop)
        won = np.flatnonzero(side*(opening-target)>=0)
        stopped = len(hit) and (not len(won) or hit[0]<won[0])
        k = int(hit[0] if stopped else won[0] if len(won) else len(opening)-1)
        exit_px = (min(stop, opening[k]) if side==1 else max(stop, opening[k])) if stopped else opening[k]
        release = int(times[i+k])
        ft, fx = fixings(str(data),pair)
        a,b = ft.searchsorted([stamp,release])
        net = amount*(side*(exit_px-price) - FEE*(price+exit_px) - side*fx[a:b].sum())
        pnl.append(net/capital)
        capital += net
        peak=max(peak,capital)
        maxdd=max(maxdd,1-capital/peak)
        busy=closed[pair]=release
    outcomes=np.array(pnl)
    wins, losses=outcomes[outcomes>0], -outcomes[outcomes<0]
    return dict(trades=len(outcomes),ret=100*(capital/capacity-1),win=100*len(wins)/max(1,len(outcomes)),
                payoff=float(wins.mean()/losses.mean()) if len(wins) and len(losses) else 0.,
                expectancy_bps=float(outcomes.mean()*10000) if len(outcomes) else 0.,dd=100*maxdd)


def main():
    if (HERE/'selection.json').exists():raise ValueError('A candidate is already frozen')
    RESULTS.mkdir(exist_ok=True)
    trials={(family,ex):[] for family in FAMILIES for ex in EXITS}
    for root,limit in ((EARLY,'2023-12-01'),(STORE,'2026-01-01')):
        limit=pd.Timestamp(limit,tz='UTC')
        events=panel(root,limit)
        tape=PoolMinutes() if root==STORE else MappedMinutes(root/'minutes')
        for start,end,source in WINDOWS:
            if source!=root:continue
            a,b=(pd.Timestamp(x,tz='UTC') for x in (start,end))
            assert b<=limit
            for (family,ex),folds in trials.items():
                folds.append(simulation(events[family],tape,root/'data',a,b,EXITS[ex]))
            print('Completed development minute paths through',end,flush=True)
    def rank(folds):
        # Favor post-cost gains across regimes and typical normalized net expectancy.
        # Require useful frequency on both recent development years before optimizing win rate.
        ret=np.array([x['ret'] for x in folds])
        score=np.array([x['expectancy_bps'] for x in folds])
        return (all(x['trades']>=96 for x in folds[-2:]), all(x['ret']>0 for x in folds[-2:]),
                int((ret>0).sum()), float(np.median(score)), float(np.median([x['win'] for x in folds])))
    best=max(trials,key=lambda k:rank(trials[k]))
    results=[dict(family=k[0],exit=k[1],folds=trials[k],rank=rank(trials[k])) for k in sorted(trials,key=lambda k:rank(trials[k]),reverse=True)]
    (RESULTS/'development.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf8')
    chosen=dict(family=best[0],exit=best[1],development_end_exclusive='2026-01-01',
                files={f:digest(HERE/f) for f in ('signals.py','development.py','protocol.json','ComplementOnly.py')},
                development_sha256=digest(RESULTS/'development.json'))
    (HERE/'selection.json').write_text(json.dumps(chosen,indent=2)+'\n',encoding='utf8')
    for x in results[:6]: print(x['family'],x['exit'],[(v['trades'],round(v['ret'],1),round(v['win'],1),round(v['payoff'],2)) for v in x['folds']])


if __name__=='__main__':main()
