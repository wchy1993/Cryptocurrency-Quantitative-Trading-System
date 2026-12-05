"""Select a small exit shortlist on matched historical incumbent entries only."""
import json
import numpy as np
import pandas as pd

from locations import *
from wallet_v3 import archived
from inputs import PoolMinutes
from mapped_minutes import MappedMinutes
from rotation_short_exit_v4 import ExitRule
from h04_research.short_v2.train import settled


def sources():
    for name,path in [('prior',PRIOR),('early',EARLY)]:
        r=read_json(RESEARCH/f'standalone_short/results/cases/{name}_fixed50_quality_published.json')
        folder=WORK.parent/'standalone_short'/r['directory']
        if digest(folder/'trades.parquet')!=r['ledger_sha256']:
            raise ValueError('Early reference ledger changed')
        yield name,'fixed50',folder,MappedMinutes(path/'minutes')
    main=PoolMinutes()
    for p in ('fixed50','daily30','daily40'):
        yield 'development',p,archived(p,'quality'),main


def alternative(rule,entry,atr,seconds,bars,prior,baseline_px,rebounds):
    # Signals formed at a close are first usable one full minute later.
    sample=(seconds-60)//(rule.minutes*60)*(rule.minutes*60)
    valid=sample>seconds[0]
    idx=np.maximum(0,(sample-seconds[0])//60-1)
    close=bars[idx,3]
    trough=np.minimum.accumulate(np.where(valid,close,entry))
    excursion=entry-trough
    stops=np.full(len(valid),np.inf)
    if rule.activate:
        keep=np.where(excursion>=rule.step_atr*atr,rule.step_keep,rule.keep) if rule.step_atr else rule.keep
        proposed=(entry*(1-.0008)-keep*excursion)/(1+.0008)
        mask=valid & (excursion>=rule.activate*atr) & (proposed>close)
        stops=np.minimum.accumulate(np.where(mask,proposed,np.inf))
    hit=bars[:,1]>=stops
    exit_=np.zeros_like(valid)
    if rule.target:
        exit_ |= valid & (close<=entry-rule.target*atr)
    if rule.fail_hours:
        age=(sample-seconds[0])/3600
        hour=(sample//3600)*3600-3600
        pos=np.searchsorted(rebounds[0],hour)
        pos=np.minimum(pos,len(rebounds[0])-1)
        bull=(rebounds[0][pos]==hour) & rebounds[1][pos]
        exit_ |= valid & (age>=rule.fail_hours) & (close>=entry+rule.fail_atr*atr) & bull
    events=np.flatnonzero(hit|exit_)
    if not len(events):
        return len(seconds)-1,baseline_px
    j=events[0]
    px=max(bars[j,0],stops[j]) if hit[j] else bars[j,0]
    return j,max(baseline_px,px) if j==len(seconds)-1 else px


def run():
    rules=[ExitRule(**s) for s in read_json(HERE/'menu.json')]
    end=utc(PLAN['cut'])
    results=[]
    for stage,pool,folder,tape in sources():
        cfg=read_json(folder/'config.json')
        data=Path(cfg['datadir'])
        fills=pd.read_json(folder/'rotation_fills.jsonl',lines=True)
        fills['when']=pd.to_datetime(fills.time,utc=True)
        initial={(r.pair,int(r.when.timestamp())):r.initial_stop for r in fills.itertuples() if r.side=='sell'}
        trades=pd.read_parquet(folder/'trades.parquet')
        trades=trades[trades.close_date.lt(end)]
        for pair,group in trades.groupby('pair'):
            stamps,prices=tape.arrays(pair)
            hour=pd.read_feather(data/'futures'/(stem(pair)+'-1h-futures.feather'))
            ht=pd.DatetimeIndex(hour.date).as_unit('s').asi8
            rebound=(ht,(hour.close.gt(hour.close.ewm(span=21,min_periods=21,adjust=False).mean()) & hour.close.gt(hour.close.shift(6))).to_numpy())
            funding_times,payments=settled(data,pair)
            for t in group.itertuples():
                entry,cover=sorted(t.orders,key=lambda o:not o['ft_is_entry'])
                a,b,gross,actual,qty=int(t.open_timestamp//1000),int(t.close_timestamp//1000),entry['safe_price'],cover['safe_price'],entry['amount']
                i,j=stamps.searchsorted([a,b])
                if j>=len(stamps) or not np.array_equal(stamps[i:j+1],np.arange(a,b+60,60)):
                    raise ValueError('Missing minute on a native development trade')
                last=ht.searchsorted(a)-1
                if ht[last]!=a-3600:
                    raise ValueError('Missing signal-hour close')
                atr=(initial[pair,a]-hour.close.iloc[last])/4
                if atr<=0:
                    raise ValueError('Invalid rotation ATR')
                risk=initial[pair,a]-gross+.0013*(initial[pair,a]+gross)
                base=t.profit_abs/qty-.0005*(gross+actual)
                sec,bars=stamps[i:j+1],prices[i:j+1]
                for rule in rules:
                    k,px=alternative(rule,t.open_rate,atr,sec,bars,hour.close.iloc[last],actual,rebound)
                    if k==len(sec)-1:
                        funding=t.funding_fees/qty
                    else:
                        u,v=np.searchsorted(funding_times,[a,sec[k]],side='left')
                        funding=payments[v]-payments[u]
                    alt=gross-px-.0013*(gross+px)+funding
                    year=t.open_date.year if t.open_date.month==12 else t.open_date.year-1
                    results.append(dict(stage=stage,pool=pool,year=year,when=t.open_date,pair=pair,name=rule.name,
                                        delta_R=(alt-base)/risk,base_R=base/risk,alt_R=alt/risk,
                                        changed=bool(k<len(sec)-1),win_change=int(alt>0)-int(base>0)))
    frame=pd.DataFrame(results)
    CACHE.mkdir(parents=True,exist_ok=True)
    frame.to_parquet(CACHE/'matched-exits.parquet',index=False)
    ranked=[]
    for name,group in frame.groupby('name'):
        blocks=group.groupby(['year','pool']).delta_R.mean()
        yearly=blocks.groupby('year').median()
        ranked.append(dict(name=name,positive=int((yearly>1e-7).sum()),worst=float(yearly.min()),
                   median=float(yearly.median()),p20=float(yearly.quantile(.2)),changed=int(group.changed.sum()),
                   block_R={str(y):float(r) for y,r in yearly.items()},win_changes=int(group.win_change.sum())))
    ranked.sort(key=lambda r:(r['positive'],r['p20'],r['median']),reverse=True)
    save_json(RESULTS/'screen.json',dict(menu=digest(HERE/'menu.json'),plan=digest(HERE/'plan.json'),sample=digest(CACHE/'matched-exits.parquet'),
                  latest_exit_exclusive=PLAN['cut'],records=len(frame)//len(rules),ranked=ranked,shortlist=[r['name'] for r in ranked[:3]]))
    print([(r['name'],r['positive'],round(r['p20'],3),round(r['median'],3)) for r in ranked],flush=True)


if __name__=='__main__':
    run()
