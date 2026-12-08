"""Attribute coverage of an independent market event catalogue; outcomes never enter the strategy."""
import argparse
from collections import Counter

import numpy as np
import pandas as pd

from funded import HERE, RESULTS, STORE, read_json, save_json
from assess_breakout import Wallet, minute_tape


def catalogue(start, end):
    """One fresh 24h-channel breakout per symbol/side per 24h, before observing its outcome."""
    events, raw = [], Counter()
    step, day = 60, 86400
    cut = int(end.timestamp())
    tape = minute_tape()
    for path in sorted((STORE/'features').glob('*.feather')):
        sym = path.stem.split('_')[0]
        pair = sym + '/USDT:USDT'
        bars = pd.read_feather(path,columns=['date','close','high24','low24','atr','q_ready','member','age'])
        valid = bars.q_ready.eq(True) & bars.member.eq(True) & bars.age.ge(1440) & bars.atr.gt(0)
        valid &= bars.date.diff().eq(pd.Timedelta(hours=1))
        stamps, minute = tape.arrays(pair)
        for side, col in [(1,'high24'),(-1,'low24')]:
            dist = side * (bars.close-bars[col])
            crossed = valid & dist.gt(0) & dist.shift().le(0)
            active = bars.loc[crossed, ['date','close','atr']]
            next_eligible = 0
            for bar in active.itertuples(index=False):
                t = int(bar.date.timestamp()) + 3600
                if t < next_eligible:
                    continue
                next_eligible = t + day
                if t < int(start.timestamp()) or t+day > cut:
                    continue
                raw['eligible_episode_starts'] += 1
                i,j = stamps.searchsorted([t, t+day])
                if j-i != day//step or stamps[i] != t or stamps[j-1] != t+day-step:
                    raw['incomplete_24h_minute_windows'] += 1
                    continue
                # The threshold is first reached on a minute CLOSE, not the unsequenced high/low.
                reached = np.flatnonzero(side*(minute[i:j,3]-bar.close) >= 2*bar.atr)
                if len(reached):
                    k = i+int(reached[0])
                    events.append((pair,side,t,int(stamps[k]),float(bar.close),float(bar.atr)))
    return pd.DataFrame(events, columns=['pair','side','signal_available','hit_minute','signal_close','signal_atr']), dict(raw)


def coverage(events, wallet):
    held = np.zeros(len(events),dtype=bool)
    book = wallet.book
    for (pair, sign), subset in events.groupby(['pair','side']):
        trades = book.loc[book.pair.eq(pair) & book.is_short.eq(sign == -1)]
        if trades.empty:
            continue
        for trade in trades.itertuples():
            opened = int(trade.open_date.timestamp())
            closed = int(trade.close_date.timestamp())
            # A whole first-hit minute must have been held, with the position opened
            # no later than its start and still open through that minute's close.
            hit = subset.hit_minute.to_numpy()
            held[subset.index.to_numpy()] |= (opened <= hit) & (closed >= hit+60)
    return held


def run(case):
    name = read_json(HERE/'selection.json')['profile']
    a,b = (Wallet(profile,case) for profile in ('original',name))
    events, counts = catalogue(a.start,a.end)
    ea,eb = (coverage(events,w) for w in (a,b))
    events['original_held_at_hit'], events['candidate_held_at_hit'] = ea, eb
    records = {}
    for group,mask in [('both',np.ones(len(events),bool)),('long',events.side.eq(1)),('short',events.side.eq(-1))]:
        den = int(mask.sum())
        records[group] = dict(events=den, control=int((mask & ea).sum()), candidate=int((mask & eb).sum()),
                              shared=int((mask & ea & eb).sum()), added=int((mask & ~ea & eb).sum()), missed=int((mask & ea & ~eb).sum()))
    save_json(RESULTS/'comparison'/f'big_moves_{case}.json',dict(profile=name,case=case, catalogue=counts,summary=records))
    for c in ('signal_available','hit_minute'):
        events[c] = pd.to_datetime(events[c],unit='s',utc=True)
    events.to_csv(RESULTS/'comparison'/f'big_moves_{case}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print(case, counts, records)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cases',nargs='*',default=['full','reset'])
    args = p.parse_args()
    for case in args.cases:
        run(case)

