"""Monthly past-only ridge selection; hourly training proxy, minute final fills.

Every training outcome is embargoed until the entire maximum holding horizon
has elapsed. The model has no asset identity or calendar-year inputs.
"""
from dataclasses import replace
import numpy as np
import pandas as pd


def shift_future(values,k):
    result=np.full(len(values),np.nan)
    if k<len(values):result[:-k]=np.asarray(values,dtype=float)[k:]
    return result


def input_matrix(f,side,rank,benchmark):
    c=f.close;atr=f.recovery_atr
    ratio=atr/c;directional_rsi=(f.recovery_rsi if side==1 else 100-f.recovery_rsi)/100
    clv=(c-f.low)/(f.high-f.low).replace(0,np.nan)
    clv=clv if side==1 else 1-clv
    volume=f.volume/f.volume.rolling(24).mean().shift()
    btc=benchmark.set_index(pd.to_datetime(benchmark.date,utc=True)).close
    btc24=f.date.map(btc.pct_change(24));btc72=f.date.map(btc.pct_change(72))
    body=side*(c-f.open)/atr;extension=side*(c-f.recovery_fast)/atr
    fields=[np.full(len(f),side),ratio*100,body,clv,directional_rsi,
        extension,side*(c-f.recovery_slow)/atr,f.recovery_efficiency,
        np.log1p(volume.clip(0,30)),rank if side==1 else 1-rank,
        *[side*c.pct_change(h)/ratio for h in [3,6,24,72,168]],
        side*btc24*100,side*btc72*100,(f.high-f.low)/atr,
        body*clv,extension*directional_rsi,np.log1p(volume.clip(0,30))*body,
        side*f.recovery_efficiency,side*ratio*100]
    return np.clip(np.nan_to_num(np.column_stack(fields),nan=0.,posinf=20.,neginf=-20.),-30,30)


def labels(f,event,side,p):
    atr=f.recovery_atr.to_numpy(float)
    entry=shift_future(f.open,1)*(1+side*.0002)
    stop=entry-side*p.stop_atr*atr;target=entry+side*p.target_atr*atr
    alive=event.copy();price=np.full(len(f),np.nan)
    for k in range(1,p.hold_hours+1):
        op=shift_future(f.open,k);hi=shift_future(f.high,k);lo=shift_future(f.low,k)
        stopped=alive&((lo<=stop) if side==1 else (hi>=stop))
        price[stopped]=(np.minimum(op,stop) if side==1 else np.maximum(op,stop))[stopped]
        alive[stopped]=False
        won=alive&((hi>=target) if side==1 else (lo<=target))
        price[won]=(np.maximum(op,target) if side==1 else np.minimum(op,target))[won]
        alive[won]=False
    price[alive]=shift_future(f.close,p.hold_hours)[alive]
    price*=1-side*.0002
    clock=f.date.astype('int64').to_numpy()//10**9
    valid=event&np.isfinite(price)&(shift_future(clock,p.hold_hours)-clock==p.hold_hours*3600)
    risk=p.stop_atr*atr+p.fee_per_side*(entry+stop)
    y=np.clip((side*(price-entry)-p.fee_per_side*(entry+price))/risk,-2,2)
    y[~valid]=np.nan
    return y,clock+(p.hold_hours+1)*3600


def add_scores(rank_context,hourly,p,feature_function):
    base=replace(p,family='continuation')
    books=[];locations=[];context={}
    for pair,raw in hourly.items():
        f=feature_function(raw,hourly['BTC/USDT:USDT'],base,context=rank_context,pair=pair)
        ranks=f.date.map(rank_context[pair]['rank']);clock=f.date.astype('int64').to_numpy()//10**9+3600
        out=rank_context[pair].copy()
        for label in ['long','short']:
            out['score_'+label]=np.nan;out['percentile_'+label]=np.nan
        context[pair]=out
        for side,label in [(1,'long'),(-1,'short')]:
            event=f['fb_'+label].to_numpy(bool)
            x=input_matrix(f,side,ranks,hourly['BTC/USDT:USDT']);y,ready=labels(f,event,side,p)
            idx=np.flatnonzero(event)
            books.append((x[idx],y[idx],ready[idx],clock[idx]))
            locations += [(pair,int(i),label) for i in idx]
    x=np.concatenate([b[0] for b in books]);y=np.concatenate([b[1] for b in books])
    ready=np.concatenate([b[2] for b in books]);clock=np.concatenate([b[3] for b in books])
    months=pd.to_datetime(clock,unit='s',utc=True).tz_localize(None).to_period('M');audit=[]
    for month in sorted(months.unique()):
        cutoff=int(month.start_time.tz_localize('UTC').timestamp())
        train=np.flatnonzero((ready<=cutoff)&(clock>=cutoff-p.adaptive_days*86400)&np.isfinite(y))
        query=np.flatnonzero(months==month)
        record=dict(month=str(month),fit_at=cutoff,training_samples=len(train),prediction_samples=len(query),
                    latest_label_ready=int(ready[train].max()) if len(train) else None)
        audit.append(record)
        if len(train)<250:continue
        assert np.all(ready[train]<=cutoff) and np.all(clock[query]>=cutoff)
        mu=x[train].mean(axis=0);sd=np.maximum(x[train].std(axis=0),.1)
        tx=np.column_stack([np.ones(len(train)),np.clip((x[train]-mu)/sd,-6,6)])
        _,inverse,counts=np.unique(clock[train],return_inverse=True,return_counts=True)
        weights=np.exp(-(cutoff-clock[train])/(90*86400))/np.sqrt(counts[inverse])
        penalty=np.eye(tx.shape[1])*.05*weights.sum();penalty[0,0]=0.
        beta=np.linalg.solve(tx.T@(weights[:,None]*tx)+penalty,tx.T@(weights*y[train]))
        calibrated=np.sort(tx@beta)
        qx=np.column_stack([np.ones(len(query)),np.clip((x[query]-mu)/sd,-6,6)])
        score=qx@beta;percentile=np.searchsorted(calibrated,score,side='right')/len(calibrated)
        record.update(mean_training_payoff=float(np.average(y[train],weights=weights)),
                      calibration90=float(np.quantile(calibrated,.9)),coefficients=beta.tolist(),
                      mean=mu.tolist(),standard_deviation=sd.tolist())
        for idx,value,q in zip(query,score,percentile):
            pair,i,label=locations[idx]
            stamp=pd.Timestamp(hourly[pair].date.iloc[i])
            context[pair].at[stamp,'score_'+label]=float(value)
            context[pair].at[stamp,'percentile_'+label]=float(q)
    for value in context.values():value.attrs['adaptive_audit']=audit
    return context
