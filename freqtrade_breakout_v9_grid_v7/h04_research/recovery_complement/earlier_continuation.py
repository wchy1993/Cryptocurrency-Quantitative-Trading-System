"""Additional earlier-market sensitivity, using identical one-minute simulation for all arms."""
from dataclasses import replace
import json
import numpy as np
import pandas as pd

from development import EARLY, FEE, MappedMinutes, fixings
from wallet import PROJECT, RESULTS
from h04_priority_four.legacy import recovery_math


def raw_setups():
    directory = EARLY/'data/futures'
    frozen = json.loads((PROJECT/'user_data/strategies/h04_priority_four/legacy/frozen_parameters.json').read_bytes())
    p = replace(recovery_math.Parameters(), **frozen['recovery_parameters'])
    frames = {}
    for pair in frozen['pairs']:
        stem = pair.replace('/', '_').replace(':', '_')
        source = directory/f'{stem}-1h-futures.feather'
        if source.is_file():
            df = pd.read_feather(source)
            frames[pair] = df.loc[df.date < pd.Timestamp('2023-12-01T00:00Z')]
    context = recovery_math.build_context(frames, p)
    events = []
    for pair, bars in frames.items():
        f = recovery_math.features(bars, frames['BTC/USDT:USDT'], p, context, pair)
        for side, label in ((1,'long'),(-1,'short')):
            r = f.loc[f['fb_'+label]]
            stamps = pd.DatetimeIndex(r.date).as_unit('s').asi8 + 3600
            events.extend(zip(stamps, -r['fb_score_'+label], [pair]*len(r), [side]*len(r), r.recovery_atr, r.close))
    return sorted(events), len(frames)


def simulate(events, tape, start, end, trail, stall):
    closed = {}
    busy = start - 1
    equity = 3000.
    pnl = []
    for now, _, pair, side, atr, close in events:
        if now < start or now <= busy or now - closed.get(pair,0) < 10800:
            continue
        if now >= end:
            break
        times, raw = tape.arrays(pair)
        i = times.searchsorted(now)
        terminal = min(now + 36*3600, end-60)
        j = times.searchsorted(terminal, side='right')
        if i < 20 or j - i != (terminal-now)//60 + 1 or j <= i+1 or times[i]!=now or times[j-1]!=terminal:
            continue
        bars = raw[i:j]
        price = bars[0,0]
        stop_mult = 3.5 if side == 1 else 4.
        distance = stop_mult * atr
        if abs(price-close) > .5*atr or distance / price >= .12:
            continue
        initial_stop = price-side*distance
        amount = min(.99*equity*.005/(distance+FEE*(price+initial_stop)), .99*equity/price,
                     .05*np.median(raw[i-20:i,4]))
        if amount*price < 6 or amount > .05*bars[0,4]:
            continue
        prior_gain = np.r_[0., side*(bars[:-1,3]-price)/atr]
        best = np.maximum.accumulate(prior_gain)
        floor = np.full(len(bars), -stop_mult)
        if trail:
            activated = best >= 1.5
            floor[activated] = np.maximum(1.1, best[activated]-trail)
        stops = price+side*atr*floor
        hit = bars[:,2]<=stops if side==1 else bars[:,1]>=stops
        market = np.zeros(len(bars), dtype=bool)
        if not trail:
            market |= side*(bars[:,0]-price)>=1.5*atr
        if stall:
            market |= (np.arange(len(bars))>=720) & (prior_gain<=0)
        market[-1] = True
        k = np.flatnonzero(hit | market)[0]
        px = bars[k,0]
        if hit[k] and not market[k]:
            px = min(stops[k],px) if side==1 else max(stops[k],px)
        while amount > .05*bars[k,4] and k < len(bars)-1:
            k += 1
            px = bars[k,0]
        release = int(times[i+k])
        ft, fx = fixings(str(EARLY/'data'),pair)
        a,b = ft.searchsorted([now,release])
        net = amount * (side*(px-price) - FEE*(price+px) - side*fx[a:b].sum())
        pnl.append(net)
        equity += net
        busy = closed[pair] = release
    arr = np.array(pnl)
    return dict(trades=len(arr), return_pct=100*(equity/3000.-1), win_pct=100*(arr>0).mean(),
                payoff=arr[arr>0].mean()/-arr[arr<0].mean())


def main():
    events, count = raw_setups()
    tape = MappedMinutes(EARLY/'minutes')
    out = {'available_contracts':count, 'method':'Earlier one-minute comparative proxy, separate 3000 wallets; approximate sizing, no native account governor/contract rounding.', 'windows':{}}
    for a,b in (('2021-12-01','2022-12-01'),('2022-12-01','2023-12-01')):
        begin, end = (int(pd.Timestamp(x,tz='UTC').timestamp()) for x in (a,b))
        modes = [(0,False)] + [(n,s) for n in (1,2) for s in (False,True)]
        out['windows'][a] = {f'{n}_{int(s)}':simulate(events,tape,begin,end,n,s) for n,s in modes}
    (RESULTS/'earlier_continuation.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
    print(out)


if __name__ == '__main__':
    main()
