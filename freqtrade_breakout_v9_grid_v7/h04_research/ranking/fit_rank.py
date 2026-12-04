"""Train the predeclared small payoff-ranking network on old H04 continuations."""
from itertools import combinations
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from torch import nn
from ccxt import ROUND_DOWN, ROUND_UP, TICK_SIZE
from freqtrade.exchange.exchange_utils import price_to_precision

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from continuation_rank import FEATURES, feature_matrix, normalize, predict, reorder
from mapped_minutes import MappedMinutes, WORK, prepare_cache
from prepare import STORE, digest, read_json, save_json

RESULTS=HERE/'results'
MODEL=RESULTS/'continuation_rank.npz'
PROTOCOL=HERE/'protocol.json'
FEE=.0008


def proxy_trade(direction, signal_close, distance, prices, tick, funding, times):
    entry=prices[0,0]
    stop=price_to_precision(signal_close-direction*distance,tick,TICK_SIZE,
                            rounding_mode=ROUND_DOWN if direction>0 else ROUND_UP)
    unit=direction*(entry-stop)+FEE*(entry+stop)
    if direction*(entry-stop)<=0 or unit<=0:
        return np.nan
    crossed=prices[:,2]<=stop if direction>0 else prices[:,1]>=stop
    hit=np.flatnonzero(crossed)
    if len(hit):
        i=int(hit[0])
        exit_price=min(prices[i,0],stop) if direction>0 else max(prices[i,0],stop)
    else:
        i=len(prices)-1
        exit_price=prices[i,3]
    # Funding timestamps are discrete. Exposure begins after the opening instant.
    ft, cumulative=funding
    a,b=ft.searchsorted([times[0],times[i]],side='right')
    net=direction*(exit_price-entry)-FEE*(entry+exit_price)-direction*(cumulative[b]-cumulative[a])
    return float(net/unit)


def build_samples(protocol):
    start=pd.Timestamp(protocol['begin'],tz='UTC')
    limit=pd.Timestamp(protocol['development_end'],tz='UTC')
    horizon=protocol['label_hours']
    minutes=MappedMinutes(prepare_cache())
    markets=read_json(STORE/'binance_contracts.json')
    records,features=[],[]
    excluded=0
    for pair,market in markets.items():
        stem=pair.replace('/','_').replace(':','_')
        raw=pd.read_feather(STORE/'features'/f'{stem}.feather')
        available=raw.date+pd.Timedelta(hours=1)
        mask=(raw.family.abs().eq(2)&raw.age.ge(1440)&raw.entry_stop_distance.gt(0)&np.isfinite(raw.entry_score)
              &available.ge(start)&(available+pd.Timedelta(hours=horizon)).lt(limit))
        rows=raw.loc[mask]; matrix=feature_matrix(rows)
        t,ohlcv=minutes.arrays(pair)
        data=STORE/'data'/'futures'
        rates=pd.read_feather(data/f'{stem}-1h-funding_rate.feather',columns=['date','open'])
        marks=pd.read_feather(data/f'{stem}-1h-mark.feather',columns=['date','open'])
        rates=rates.merge(marks,on='date',suffixes=('_rate','_mark'),how='left',validate='one_to_one')
        if rates.open_mark.isna().any():
            raise ValueError(f'Missing public mark for {pair}')
        funding=(pd.DatetimeIndex(rates.date).as_unit('s').asi8,np.r_[0.,(rates.open_rate*rates.open_mark).cumsum()])
        for row,x in zip(rows.itertuples(),matrix):
            stamp=int(row.date.timestamp())+3600
            begin=t.searchsorted(stamp)
            end=begin+60*horizon
            segment=t[begin:end]
            if not np.isfinite(x).all() or len(segment)!=60*horizon or not np.array_equal(segment,np.arange(stamp,stamp+horizon*3600,60)):
                excluded+=1
                continue
            side=int(np.sign(row.family))
            net_r=proxy_trade(side,row.close,row.entry_stop_distance,ohlcv[begin:end],market['precision']['price'],funding,segment)
            if not np.isfinite(net_r):
                excluded+=1
                continue
            records.append(dict(pair=pair,stamp=stamp,mature=stamp+horizon*3600,family=int(row.family),
                                score=row.entry_score,net_r=net_r))
            features.append(x)
    table=pd.DataFrame(records)
    table['utility']=.75*table.net_r.clip(-2,8)+.25*np.sign(table.net_r)
    return table,np.stack(features),excluded


def peer_pairs(table):
    left,right,size=[],[],[]
    for _,g in table.reset_index(drop=True).groupby(['stamp','family']):
        pairs=list(combinations(g.index,2))
        if pairs:
            a,b=zip(*pairs);left.extend(a);right.extend(b);size.extend([len(pairs)]*len(pairs))
    return np.array(left,dtype=int),np.array(right,dtype=int),np.array(size,dtype=float)


def fit(table,x,protocol):
    torch.manual_seed(protocol['seed'])
    q1,median,q3=np.percentile(x,[25,50,75],axis=0)
    scale=(q3-q1)/1.349
    scale=np.maximum(np.where(scale<1e-6,x.std(axis=0),scale),1e-6).astype('float32')
    center=median.astype('float32')
    inputs=torch.from_numpy(normalize(x,center,scale))
    target=torch.tensor(table.utility.to_numpy(),dtype=torch.float32)
    left,right,size=peer_pairs(table)
    diff=(target[left]-target[right])
    weights=diff.abs().clamp(max=3)/torch.tensor(size,dtype=torch.float32)
    if len(diff)==0 or weights.sum()==0:
        raise ValueError('No matured comparisons in this prefix')
    h1,h2=protocol['hidden']
    net=nn.Sequential(nn.Linear(x.shape[1],h1),nn.Tanh(),nn.Linear(h1,h2),nn.Tanh(),nn.Linear(h2,1))
    optimizer=torch.optim.AdamW(net.parameters(),lr=protocol['learning_rate'],weight_decay=protocol['weight_decay'])
    for _ in range(protocol['epochs']):
        prediction=net(inputs).ravel()
        rank_loss=nn.functional.softplus(-diff.sign()*(prediction[left]-prediction[right]))
        loss=nn.functional.mse_loss(prediction,target)+protocol['pairwise_weight']*(rank_loss*weights).sum()/weights.sum()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.)
        optimizer.step()
    arrays={k:v.detach().numpy() for k,v in net.state_dict().items()}
    arrays.update(center=center,scale=scale)
    with torch.no_grad():
        np.testing.assert_allclose(predict(x,arrays,''),net(inputs).numpy().ravel(),rtol=1e-5,atol=2e-6)
    return arrays,len(diff),sum(t.numel() for t in net.parameters())


def proxy_checks(v, forecasts, protocol):
    rows=v.copy();rows['estimate']=forecasts
    gains=[]
    for _,g in rows.groupby(['stamp','family']):
        if len(g)<2:
            continue
        events=[dict(pair=r.pair,score=r.score,tag='bo_rebuild_continuation_'+('long' if r.family>0 else 'short')) for r in g.itertuples()]
        _,changes=reorder(events,dict(zip(g.pair,g.estimate)),protocol['max_native_score_gap'],protocol['min_predicted_utility_gain'])
        returns=g.set_index('pair').net_r
        gains.extend(float(returns[b]-returns[a]) for a,b,_,_ in changes)
    return dict(comparisons_changed=len(gains),proxy_net_r_delta=float(sum(gains)),
                better_proxy_choices=sum(g>0 for g in gains))


def main():
    report=RESULTS/'fit.json'
    if report.is_file():
        old=read_json(report)
        if (old['weights_sha256'],old['protocol_sha256'],old['training_source'],old['inference_source'])!=(
                digest(MODEL),digest(PROTOCOL),digest(Path(__file__)),digest(HERE/'continuation_rank.py')):
            raise ValueError('Frozen model or experiment source changed')
        print('Verified frozen model',old['weights_sha256'])
        return
    p=read_json(PROTOCOL)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    table,x,excluded=build_samples(p)
    arrays,folds={},[]
    for i,boundary in enumerate(p['boundaries']):
        cut=int(pd.Timestamp(boundary,tz='UTC').timestamp())
        fit_mask=table.mature.lt(cut-p['embargo_days']*86400).to_numpy()
        a,pairs,parameters=fit(table[fit_mask],x[fit_mask],p)
        arrays.update({f'f{i}_'+k:v for k,v in a.items()})
        fold=dict(start=boundary,train_rows=int(fit_mask.sum()),train_peer_pairs=pairs,
                  latest_label_maturity=str(pd.Timestamp(int(table.mature[fit_mask].max()),unit='s',tz='UTC')))
        if i+1<len(p['boundaries']):
            end=int(pd.Timestamp(p['boundaries'][i+1],tz='UTC').timestamp())
            val=(table.stamp.ge(cut)&table.mature.lt(end)).to_numpy()
            fold['development_proxy']=proxy_checks(table[val],predict(x[val],a,''),p)
        folds.append(fold)
    meta=dict(schema='h04-peer-rank-v1',features=FEATURES,boundaries=p['boundaries'],
              max_gap=p['max_native_score_gap'],min_gain=p['min_predicted_utility_gain'],protocol_sha256=digest(PROTOCOL))
    RESULTS.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=RESULTS) as tmp:
        path=Path(tmp)/MODEL.name
        np.savez_compressed(path,metadata=json.dumps(meta),**arrays)
        path.replace(MODEL)
    save_json(report,dict(weights_sha256=digest(MODEL),protocol_sha256=digest(PROTOCOL),folds=folds,parameters_per_model=parameters,
                          finite_matured_rows=len(table),excluded_rows=excluded,training_source=digest(Path(__file__)),
                          inference_source=digest(HERE/'continuation_rank.py'),shared_inputs=digest(STORE/'shared_inputs.json')))
    print(report.read_text(encoding='utf8'),flush=True)


if __name__=='__main__':
    main()
