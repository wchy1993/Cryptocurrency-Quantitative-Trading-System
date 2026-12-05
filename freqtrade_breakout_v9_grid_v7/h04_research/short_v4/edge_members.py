"""Chronologically admit new contracts using completed months without reading strategy returns."""
import hashlib
import pandas as pd
from locations import *
from common import ALL


def membership():
    trading=read_json(HOLD/'exchange_info.json')['symbols']
    excluded=set(ALL)|set(read_json(RESEARCH/'short_v2/results/external_members.json')['ranked'])
    first,end=utc('2023-11-01'),utc('2025-12-01')
    eligible=[]
    for m in trading:
        if m.get('contractType')!='PERPETUAL' or m.get('quoteAsset')!='USDT' or m.get('status')!='TRADING':continue
        pair=m['baseAsset']+'/USDT:USDT'
        file=default_source()/(stem(pair)+'-1h-futures.feather')
        if pair in excluded or not file.exists():continue
        bars=pd.read_feather(file,columns=['date','close','volume'])
        bars=bars.loc[bars.date.ge(first)&bars.date.lt(end)].set_index('date')
        if bars.empty:continue
        days=(bars.close*bars.volume).resample('D').sum(min_count=20).resample('MS')
        agg=days.agg(['count','median'])
        listed=pd.Timestamp(m['onboardDate'],unit='ms',tz='UTC')
        good=agg[(agg['count']>=28)&(agg['median']>=5e6)&(agg.index>=listed)]
        if good.empty:continue
        month=good.index[0]
        key=hashlib.sha256(('new-short-point-in-time|'+pair).encode()).hexdigest()
        eligible.append((month,key,pair))
    ranked=sorted(eligible)[:40]
    if len(ranked)!=40:raise ValueError('Insufficient independently eligible new contracts')
    pools={f'cohort_{name}':[p for m,h,p in ranked[i::2]] for i,name in enumerate(('e','f'))}
    dates={p:(m+pd.offsets.MonthBegin(1)).isoformat() for m,h,p in ranked}
    if len(set(dates))!=40 or excluded.intersection(dates):raise ValueError('Contaminated independence set')
    spec=dict(pools=pools,active_from=dates,source_json=digest(HOLD/'exchange_info.json'),exclusions=len(excluded),
              method=digest(Path(__file__)),plan=digest(HERE/'edge_plan.json'))
    save_json(RESULTS/'edge_members.json',spec)
    print({k:(len(v),min(dates[p] for p in v),max(dates[p] for p in v)) for k,v in pools.items()})


if __name__=='__main__':membership()
