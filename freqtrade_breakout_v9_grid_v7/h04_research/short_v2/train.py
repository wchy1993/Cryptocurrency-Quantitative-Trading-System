"""Learn short payoffs from earlier original-reserve signals and minute paths only."""
import argparse
import hashlib
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn

from paths import EARLY,HERE,MODEL,PRIOR,REFERENCE,RESULTS,RULES,STRATEGY,WORK,MappedMinutes,digest,read_json,save_json,stem,utc
sys.path.insert(0,str(STRATEGY.parent))
from WeaknessRetestShort import BTC,FEATURES,PAYOFF,SCOPES,candidates,predict
from freqtrade.data.history import load_pair_history
from freqtrade.enums import CandleType


def hours(data,pair):
    return load_pair_history(pair=pair,timeframe='1h',datadir=data,data_format='feather',candle_type=CandleType.FUTURES)


def settled(data,pair):
    base=data/'futures'
    rate=pd.read_feather(base/(stem(pair)+'-1h-funding_rate.feather')).set_index('date').open
    mark=pd.read_feather(base/(stem(pair)+'-1h-mark.feather')).set_index('date').open
    q=(rate*mark).dropna().sort_index()
    if len(q)<.9*len(rate):
        raise ValueError('Insufficient historical settlement coverage')
    return q.index.as_unit('s').asi8, np.r_[0.,q.to_numpy().cumsum()]


def outcomes(times,bars,stamp,signal_price,atr,fixings,funding):
    i=times.searchsorted(stamp)
    length=48*60+1
    if i+length>len(times) or times[i]!=stamp or times[i+length-1]!=stamp+48*3600:
        return None
    tape=bars[i:i+length]
    price=tape[0,0]
    if abs(price-signal_price)>.5*atr or tape[0,4]<=0:
        return None
    d=np.clip(2.5*atr/signal_price,.012,.06)
    stop=price*(1+d)
    risk=price*(d+.0008*(2+d))
    fee=.0008
    targets=[]
    for target,h in PAYOFF.values():
        last=h*60
        take=price*(1-target*d)
        stop_hits=np.flatnonzero(tape[:last,1]>=stop)
        gain_hits=np.flatnonzero(tape[:last,2]<=take)
        loss=int(stop_hits[0]) if len(stop_hits) else last
        gain=int(gain_hits[0]) if len(gain_hits) else last
        end=min(gain,loss,last)
        if end==last:
            out=tape[end,0]
        elif loss<=gain:
            out=max(stop,tape[end,0]) if tape[end,2]>stop else stop
        else:
            out=min(take,tape[end,1])
        a,b=np.searchsorted(fixings,[stamp,stamp+end*60],side='right')
        targets.append((price-out-fee*(price+out)+funding[b]-funding[a])/risk)
    return targets


def samples():
    periods=[(PRIOR,utc(RULES['training'][0]),utc('2021-12-01')),(EARLY,utc('2021-12-01'),utc(RULES['calibration'][1]))]
    blocks=[]
    for folder,begin,end in periods:
        data=folder/'data'
        btc=hours(data,BTC)
        minute=MappedMinutes(folder/'minutes')
        for pair in REFERENCE:
            if not (data/'futures'/(stem(pair)+'-1h-futures.feather')).is_file():
                continue
            frame=hours(data,pair)
            offers,x,atr,_=candidates(frame,btc)
            can=offers.any(axis=1)
            decision=frame.date+pd.Timedelta(hours=1)
            mask=can & decision.ge(begin)&(decision+pd.Timedelta(hours=72)).lt(end)
            for cutoff in [utc(RULES['calibration'][0])]:
                mask &= ~((decision<cutoff)&((decision+pd.Timedelta(hours=72))>=cutoff))
            fix,fund=settled(data,pair)
            times,bars=minute.arrays(pair)
            indices=[]
            labels=[]
            for idx in frame.index[mask]:
                y=outcomes(times,bars,int(decision.at[idx].timestamp()),frame.at[idx,'close'],atr.at[idx],fix,fund)
                if y is not None:
                    indices.append(idx)
                    labels.append(y)
            if indices:
                row=x.loc[indices].copy()
                row['date']=decision.loc[indices]
                row['pair']=pair
                row[['Q','W']]=np.asarray(labels)
                blocks.append(row)
    result=pd.concat(blocks).sort_values(['date','pair']).reset_index(drop=True)
    if result.duplicated(['date','pair']).any():
        raise ValueError('Duplicate training events')
    WORK.mkdir(parents=True,exist_ok=True)
    result.to_parquet(WORK/'training_events.parquet',index=False)
    return result


def train(events):
    cut=utc(RULES['calibration'][0])
    train=events[events.date<cut]
    cal=events[events.date>=cut]
    if train.date.max()+pd.Timedelta(hours=72)>=cut or cal.date.max()+pd.Timedelta(hours=72)>=utc(RULES['main'][0]):
        raise ValueError('Training labels overlap a split')
    if not set(events.pair)<=set(REFERENCE):
        raise ValueError('Unexpected training instrument')
    a=train.loc[:,FEATURES].to_numpy()
    low,mid,high=np.quantile(a,[.01,.5,.99],axis=0)
    scale=np.quantile(a,.75,axis=0)-np.quantile(a,.25,axis=0)
    scale=np.where(scale>1e-7,scale,np.where((high-low)>1e-7,high-low,1.))
    x=torch.tensor((np.clip(a,low,high)-mid)/scale,dtype=torch.float32)
    y=torch.tensor(train[['Q','W']].to_numpy().clip(-2,2),dtype=torch.float32)
    w=torch.tensor(1/np.sqrt(train.groupby('date').date.transform('size').to_numpy()),dtype=torch.float32)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model=dict(features=list(FEATURES),lower=low.tolist(),center=mid.tolist(),upper=high.tolist(),scale=scale.tolist(),
               networks=[],thresholds={})
    audit=[]
    for seed in (17,37,67):
        torch.manual_seed(seed)
        net=nn.Sequential(nn.Linear(len(FEATURES),16),nn.Tanh(),nn.Linear(16,8),nn.Tanh(),nn.Linear(8,2))
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.025)
        for _ in range(55):
            for batch in torch.randperm(len(x)).split(384):
                errors=(net(x[batch])-y[batch]).square().mean(dim=1)
                loss=(errors*w[batch]).sum()/w[batch].sum()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
        weights=[dict(weight=l.weight.detach().numpy().T.tolist(),bias=l.bias.detach().numpy().tolist())
                 for l in net if isinstance(l,nn.Linear)]
        model['networks'].append(weights)
        audit.append(float((net(x).detach()-y).square().mean()))
    predicted=predict(cal.loc[:,FEATURES],model)
    stat={}
    for scope in SCOPES:
        ix=np.ones(len(cal),dtype=bool) if scope=='union' else cal[scope].eq(1).to_numpy()
        val=predicted[ix].max(axis=1)
        if len(val)<25:
            raise ValueError(f'Insufficient independent calibration observations: {scope}')
        model['thresholds'][scope]={p:float(np.quantile(val,q)) for p,q in [('model_balanced',.65),('model_selective',.85)]}
        stat[scope]=int(ix.sum())
    save_json(MODEL,model)
    realized=cal[['Q','W']].to_numpy()
    best=predicted.argmax(axis=1)
    score=predicted.max(axis=1)
    payoff=realized[np.arange(len(cal)),best]
    bins=pd.qcut(score,4,labels=False,duplicates='drop')
    report=dict(training_rows=len(train),calibration_rows=len(cal),calibration_by_family=stat,
        train_dates=[str(train.date.min()),str(train.date.max())],calibration_dates=[str(cal.date.min()),str(cal.date.max())],
        pairs=sorted(train.pair.unique().tolist()),unique_training_times=train.date.nunique(),training_mse=audit,
        calibration_mse=float(np.mean((predicted-realized)**2)),calibration_constant_mse=float(np.mean((realized-train[['Q','W']].mean().to_numpy())**2)),
        calibration_quartiles=[dict(n=int((bins==i).sum()),mean_net_R=float(payoff[bins==i].mean())) for i in sorted(set(bins))],
        seeds=[17,37,67],epochs=55,architecture=[len(FEATURES),16,8,2],parameters_per_net=sum(p.numel() for p in net.parameters()),
        events_sha256=digest(WORK/'training_events.parquet'),model_sha256=digest(MODEL),source_sha256=digest(STRATEGY),
        protocol_sha256=digest(HERE/'protocol.json'))
    save_json(RESULTS/'training.json',report)
    print(len(train),len(cal),'before December 2023',flush=True)


if __name__=='__main__':
    train(samples())
