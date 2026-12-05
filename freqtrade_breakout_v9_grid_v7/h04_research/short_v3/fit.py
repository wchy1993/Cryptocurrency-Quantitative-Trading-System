"""Fit two continuation payoffs using strictly pre-comparison futures paths."""
import numpy as np
import pandas as pd

from paths_v3 import *
from h04_research.short_v2.train import hours, settled
from mapped_minutes import MappedMinutes
from RegimeShortV3 import BRACKETS, TREND_INPUTS, candidates, trend_features, trend_scores, volume_budget

FEE = .0013
FAMILIES = ('F','T')
PURGE = pd.Timedelta(hours=120)


def outcomes(times,bars,stamp,close,atr,capacity,fund_times,funding):
    i=times.searchsorted(stamp)
    n=96*60
    if i<5 or i+n>=len(times) or times[i]!=stamp or times[i+n]!=stamp+n*60 or bars[i,4]<=0:
        return None
    price=bars[i,0]
    if abs(price-close)>.5*atr:
        return None
    cap=min(capacity,volume_budget(times,bars[:,4],stamp)*price)
    if cap<5.:
        return None
    tape=bars[i:i+n+1]
    distance=float(np.clip(2.5*atr/close,.012,.06))
    stop=price*(1+distance)
    risk=price*(distance+FEE*(2+distance))
    stops=np.flatnonzero(tape[:-1,1]>=stop)
    first_stop=int(stops[0]) if len(stops) else n
    out={'risk_fraction':risk/price,'cap':cap}
    for tag in FAMILIES:
        target_r,hours_max=BRACKETS[tag]
        last=hours_max*60
        target=price*(1-target_r*distance)
        hits=np.flatnonzero(tape[:last,2]<=target)
        gain=int(hits[0]) if len(hits) else last
        done=min(first_stop,gain,last)
        if done==last:
            px=tape[done,0]
        elif first_stop<=gain:
            px=max(stop,tape[done,0])
        else:
            px=target
        a,b=np.searchsorted(fund_times,[stamp,stamp+done*60],side='right')
        out[tag]=(price-px-FEE*(price+px)+funding[b]-funding[a])/risk
        out['minutes_'+tag]=done
    return out


def sample():
    periods=[(PRIOR,utc(PLAN['fit'][0]),utc('2021-12-01')),(EARLY,utc('2021-12-01'),utc(PLAN['main'][0]))]
    cuts=sorted({utc(d) for w in [PLAN['fit'],PLAN['calibration'],*PLAN['validation']] for d in w})
    rows=[]
    for directory,start,end in periods:
        data=directory/'data'
        benchmark=hours(data,'BTC/USDT:USDT')
        tape=MappedMinutes(directory/'minutes')
        for pair in REFERENCE:
            if not (data/'futures'/(stem(pair)+'-1h-futures.feather')).exists():
                continue
            frame=hours(data,pair)
            _,base,atr,capacity=candidates(frame,benchmark)
            eligible,x=trend_features(frame,benchmark,base,atr)
            date=frame.date+pd.Timedelta(hours=1)
            valid=eligible & date.ge(start) & (date+PURGE).lt(end)
            for boundary in cuts:
                valid &= ~((date<boundary)&((date+PURGE)>=boundary))
            fund_times,funding=settled(data,pair)
            times,bars=tape.arrays(pair)
            indices=[]
            results=[]
            for i in frame.index[valid]:
                y=outcomes(times,bars,int(date.at[i].timestamp()),frame.close.at[i],atr.at[i],capacity.at[i],fund_times,funding)
                if y is not None:
                    indices.append(i)
                    results.append(y)
            if results:
                subset=x.loc[indices].copy()
                subset['date']=date.loc[indices]
                subset['pair']=pair
                rows.append(pd.concat([subset.reset_index(drop=True),pd.DataFrame(results)],axis=1))
        print('Prepared early events through',end,flush=True)
    events=pd.concat(rows,ignore_index=True)
    events['priority']=events.pair.map({p:i for i,p in enumerate(REFERENCE)})
    events=events.sort_values(['date','priority']).reset_index(drop=True)
    if events.duplicated(['date','pair']).any():
        raise ValueError('Duplicate training events')
    CACHE.mkdir(parents=True,exist_ok=True)
    events.to_parquet(CACHE/'events.parquet',index=False)
    return events


def proxy(events,threshold,interval):
    subset=events.loc[events.date.ge(utc(interval[0])) & events.date.lt(utc(interval[1])) & events.score.ge(threshold)]
    capital=peak=3000.
    drawdown=trades=0
    busy=utc(interval[0])
    for row in subset.itertuples():
        if row.date<busy:
            continue
        size=min(capital*.99,row.cap,.015*.99*capital/row.risk_fraction)
        if size<5.:
            continue
        capital+=size*row.risk_fraction*getattr(row,row.code)
        peak=max(capital,peak)
        drawdown=max(drawdown,100*(1-capital/peak))
        busy=row.date+pd.Timedelta(minutes=max(1,getattr(row,'minutes_'+row.code)))
        trades+=1
    return dict(net=100*(capital/3000-1),dd=drawdown,trades=trades)


def fit():
    v2=check_v2()
    e=sample()
    t=e[e.date<utc(PLAN['fit'][1])]
    c=e[e.date.ge(utc(PLAN['calibration'][0])) & e.date.lt(utc(PLAN['calibration'][1]))]
    if t.date.max()+PURGE>=utc(PLAN['calibration'][0]) or c.date.max()+PURGE>=utc(PLAN['validation'][0][0]) or e.date.max()+PURGE>=utc(PLAN['main'][0]):
        raise ValueError('Temporal purge violated')
    x=t.loc[:,TREND_INPUTS].to_numpy()
    low,median,high=np.quantile(x,[.01,.5,.99],axis=0)
    scale=np.quantile(x,.75,axis=0)-np.quantile(x,.25,axis=0)
    scale=np.where(scale>1e-7,scale,np.where(high-low>1e-7,high-low,1.))
    z=(np.clip(x,low,high)-median)/scale
    y=t.loc[:,FAMILIES].to_numpy().clip(-3.,3.)
    weight=1/t.groupby('date').date.transform('size').to_numpy()
    xbar=np.average(z,axis=0,weights=weight)
    ybar=np.average(y,axis=0,weights=weight)
    a=(z-xbar)*np.sqrt(weight)[:,None]
    b=(y-ybar)*np.sqrt(weight)[:,None]
    beta=np.linalg.solve(a.T@a+.05*weight.sum()*np.eye(a.shape[1]),a.T@b)
    w=dict(features=list(TREND_INPUTS),low=low.tolist(),high=high.tolist(),center=median.tolist(),scale=scale.tolist(),
           coef=beta.tolist(),intercept=(ybar-xbar@beta).tolist())
    all_scores=trend_scores(e.loc[:,TREND_INPUTS],w)
    e=e.assign(score=all_scores.max(axis=1),code=np.asarray(FAMILIES)[all_scores.argmax(axis=1)])
    cal=e.loc[c.index,'score']
    trials=[]
    for q in (.70,.85,.95):
        threshold=max(0.,float(cal.quantile(q)))
        vals=[proxy(e,threshold,window) for window in PLAN['validation']]
        scores=[r['net']-r['dd'] for r in vals]
        trials.append(dict(q=q,threshold=threshold,windows=vals,min_n=min(r['trades'] for r in vals),worst=min(scores),mean=np.mean(scores)))
    best=max(trials,key=lambda v:(v['min_n']>=5,v['worst'],v['mean']))
    w['threshold']=best['threshold']
    save_json(WEIGHTS,w)
    save_json(OUTPUT/'lock.json',dict(strategy=digest(SOURCE),weights=digest(WEIGHTS),training=digest(Path(__file__)),
               protocol=digest(HERE/'protocol.json'),v2=v2,samples=digest(CACHE/'events.parquet'),
               train_events=len(t),train_markets=t.pair.nunique(),train_timestamps=t.date.nunique(),train_last=str(t.date.max()),
               calibration_events=len(c),latest_label_before=str(e.date.max()+pd.Timedelta(hours=96)),
               threshold_trials=trials,chosen=best))
    print('Sealed outcome',len(t),len(c),best,flush=True)


if __name__=='__main__':
    fit()
