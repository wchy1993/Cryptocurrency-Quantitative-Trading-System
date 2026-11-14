"""Monthly causal ridge ranking of long impulses; no dates or pair IDs as features.

Each training payoff is embargoed until its full48h horizon has elapsed,
including outcomes that stopped early. Labels are an hourly conservative proxy;
reported performance still comes from the independent minute/native executor.
"""
import numpy as np
import pandas as pd


def forward(values, step):
    result=np.full(len(values),np.nan)
    if step<len(values):result[:-step]=np.asarray(values,dtype=float)[step:]
    return result


def inputs(f):
    a=f.atr.to_numpy(float);c=f.close.to_numpy(float)
    def col(name,default=0.):
        return f[name].to_numpy(float) if name in f else np.full(len(f),default)
    body=(c-f.open.to_numpy(float))/a
    vol=np.log1p(np.clip(col('volume_ratio'),0,20))
    clv=col('clv')
    roc=[col('roc'+str(h))/(a/c) for h in [3,6,24,72,168]]
    funding=col('funding_8h',np.nan)
    features=[body,vol,clv,col('rsi7')/100,a/c*100,
        (c-col('ema21'))/a,(c-col('ema55'))/a,(c-col('ema200'))/a,
        *roc,col('rs_rank',.5),col('breadth',.5),col('btc_roc4')*100,
        col('dual_range')/a,col('atr4')/a,(c-col('ema4_20'))/a,
        np.nan_to_num(funding)*10000,np.isnan(funding).astype(float),
        body*vol,body*clv,col('roc72')*100*col('breadth',.5)]
    matrix=np.column_stack(features)
    matrix=np.clip(np.nan_to_num(matrix,nan=0.,posinf=20.,neginf=-20.),-30.,30.)
    # This event definition is fixed for both training and future ranking.
    event=(f.age.ge(240)&f.quote24.ge(5_000_000)&(a/c>=.003)&(a/c<=.06)
           &f.close.gt(f.high.shift())&f.close.gt(f.ema21)&f.clv.ge(.65)
           &f.volume_ratio.ge(1.2)&(body>=.5)).fillna(False).to_numpy(bool)
    return matrix,event


def matured_payoffs(f,event,fee=.0008,horizon=48):
    entry=f.close.to_numpy(float);distance=1.5*f.atr.to_numpy(float)
    stop=entry-distance;target=entry+4*distance
    alive=event.copy();exit_price=np.full(len(f),np.nan)
    for k in range(1,horizon+1):
        op=forward(f.open,k);lo=forward(f.low,k);hi=forward(f.high,k)
        hit_stop=alive&(lo<=stop)
        exit_price[hit_stop]=np.minimum(op,stop)[hit_stop]
        alive[hit_stop]=False
        hit_target=alive&(hi>=target)
        exit_price[hit_target]=np.maximum(op,target)[hit_target]
        alive[hit_target]=False
    exit_price[alive]=forward(f.close,horizon)[alive]
    clock=f.date.astype('int64').to_numpy()//10**9
    continuous=forward(clock,horizon)-clock==horizon*3600
    valid=event&continuous&np.isfinite(exit_price)&(distance>0)
    unit_risk=distance+fee*(entry+stop)
    payoff=np.clip((exit_price-entry-fee*(entry+exit_price))/unit_risk,-3,6)
    payoff[~valid]=np.nan
    # Hourly signal row T becomes tradable atT+1h; all48 future bars are then complete.
    ready=clock+(horizon+1)*3600
    return payoff,ready


def add_scores(context,fee=.0008):
    books=[];locations=[]
    for pair,f in context.items():
        matrix,event=inputs(f);payoff,ready=matured_payoffs(f,event,fee)
        indexes=np.flatnonzero(event)
        clock=f.date.astype('int64').to_numpy()//10**9+3600
        books.append((matrix[indexes],payoff[indexes],ready[indexes],clock[indexes]))
        locations += [(pair,int(i)) for i in indexes]
        f['adaptive_event']=event
        for lookback in [90,180]:
            f['adaptive_score_'+str(lookback)]=np.nan
            f['adaptive_percentile_'+str(lookback)]=np.nan
    matrix=np.concatenate([b[0] for b in books]);y=np.concatenate([b[1] for b in books])
    ready=np.concatenate([b[2] for b in books]);clock=np.concatenate([b[3] for b in books])
    dates=pd.to_datetime(clock,unit='s',utc=True)
    months=dates.tz_localize(None).to_period('M')
    unique=sorted(months.unique());audit=[]
    for month in unique:
        cutoff=int(month.start_time.tz_localize('UTC').timestamp())
        predict=np.flatnonzero(months==month)
        for lookback in [90,180]:
            train=np.flatnonzero((ready<=cutoff)&(clock>=cutoff-lookback*86400)&np.isfinite(y))
            record=dict(month=str(month),lookback_days=lookback,refit_at=cutoff,training_samples=len(train),
                        latest_label_ready=int(ready[train].max()) if len(train) else None,prediction_events=len(predict))
            audit.append(record)
            if len(train)<150:continue
            assert np.all(ready[train]<=cutoff) and np.all(clock[predict]>=cutoff)
            x=matrix[train];mu=x.mean(axis=0);sd=x.std(axis=0);sd=np.maximum(sd,.1)
            xx=np.column_stack([np.ones(len(x)),np.clip((x-mu)/sd,-6,6)])
            weights=np.exp(-(cutoff-clock[train])/(90*86400.))
            penalty=np.eye(xx.shape[1])*.10*weights.sum();penalty[0,0]=0.
            coefficients=np.linalg.solve(xx.T@(weights[:,None]*xx)+penalty,xx.T@(weights*y[train]))
            calibrated=np.sort(xx@coefficients)
            query=np.column_stack([np.ones(len(predict)),np.clip((matrix[predict]-mu)/sd,-6,6)])
            scores=query@coefficients
            percentiles=np.searchsorted(calibrated,scores,side='right')/len(calibrated)
            record.update(calibration_90=float(np.quantile(calibrated,.9)),calibration_95=float(np.quantile(calibrated,.95)))
            for index,score,quantile in zip(predict,scores,percentiles):
                pair,i=locations[index]
                context[pair].at[i,'adaptive_score_'+str(lookback)]=float(score)
                context[pair].at[i,'adaptive_percentile_'+str(lookback)]=float(quantile)
    for f in context.values():f.attrs['adaptive_audit']=audit
    return context
