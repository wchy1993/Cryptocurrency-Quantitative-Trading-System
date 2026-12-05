"""Fit once on two old years and score the following year without refitting."""
import numpy as np
import pandas as pd
from locations import *
from union_wallet import case
from expected_short_edge import FEATURES,features,predict,needed


def sample():
    rows=[]
    for pool in ('prior','early'):
        source=read_json(case('past',pool,5))
        directory=PROJECT/source['directory']
        if digest(directory/'trades.parquet')!=source['trades_sha256']:raise ValueError('Training source changed')
        trades=pd.read_parquet(directory/'trades.parquet')
        data=Path(read_json(directory/'config.json')['datadir'])/'futures'
        fills=pd.read_json(directory/'rotation_fills.jsonl',lines=True)
        stops={(r.pair,pd.Timestamp(r.time)):r.initial_stop for r in fills[fills.side.eq('sell')].itertuples()}
        btc=pd.read_feather(data/'BTC_USDT_USDT-1h-futures.feather')
        for pair,series in trades.groupby('pair'):
            frame=features(pd.read_feather(data/(stem(pair)+'-1h-futures.feather')),btc)
            for t in series.itertuples():
                offer=t.open_date.floor('h')-pd.Timedelta(hours=1)
                row=frame.loc[offer]
                entry=next(o for o in t.orders if o['ft_is_entry'])
                px,qty=entry['safe_price'],entry['amount']
                dist=stops[pair,t.open_date]/px-1
                risk=qty*px*(dist+.0013*(2+dist))
                if not risk>0:raise ValueError('Missing initial protection')
                rows.append(dict(**{k:float(row[k]) for k in FEATURES[1:]},model=int(t.enter_tag.startswith('cs1|')),
                                 pair=pair,opened=t.open_date,closed=t.close_date,target=t.profit_abs/risk,distance=dist))
    df=pd.DataFrame(rows).dropna().sort_values(['opened','pair']).reset_index(drop=True)
    if df.duplicated(['opened','pair']).any():raise ValueError('Duplicate training position')
    return df


def fit():
    df=sample()
    first,cut,end=map(utc,['2020-12-01','2022-12-01','2023-12-01'])
    train=df[df.opened.ge(first)&df.closed.lt(cut)]
    valid=df[df.opened.ge(cut)&df.closed.lt(end)].copy()
    x=train.loc[:,FEATURES].to_numpy(dtype=float);y=np.clip(train.target.to_numpy(),-1.5,2.5)
    lo,hi=np.quantile(x,[.05,.95],axis=0)
    x=np.clip(x,lo,hi);center=x.mean(axis=0);scale=x.std(axis=0)
    scale=np.where(scale>1e-9,scale,1.)
    x=(x-center)/scale
    coef=np.linalg.solve(x.T@x+60*np.eye(len(FEATURES)),x.T@(y-y.mean()))
    weights=dict(features=FEATURES,lower=lo.tolist(),upper=hi.tolist(),center=center.tolist(),scale=scale.tolist(),
                 coef=coef.tolist(),intercept=float(y.mean()),fit_n=len(train),fit_last_exit=train.closed.max().isoformat(),
                 fit_source=digest(Path(__file__)),feature_source=digest(HERE/'expected_short_edge.py'),plan=digest(HERE/'edge_plan.json'))
    if (RESULTS/'edge_weights.json').exists() and read_json(RESULTS/'edge_weights.json')['coef']!=weights['coef']:
        raise ValueError('Pre-evaluation model already exists with different coefficients')
    save_json(RESULTS/'edge_weights.json',weights)
    valid['score']=[predict(r,bool(r['model']),weights) for _,r in valid.iterrows()]
    valid['allowed']=valid.score.ge(valid.distance.map(needed))
    stats={str(allowed):dict(n=len(g),mean_R=float(g.target.mean()),win_pct=100*float(g.target.gt(0).mean())) for allowed,g in valid.groupby('allowed')}
    passed=('True' in stats and 'False' in stats and stats['True']['n']>=20 and stats['True']['mean_R']>stats['False']['mean_R'])
    valid.to_parquet(CACHE/'edge_validation_samples.parquet',index=False)
    out=dict(fit=len(train),validation=len(valid),year=stats,passed=bool(passed),weight_sha=digest(RESULTS/'edge_weights.json'),
             last_validation_exit=valid.closed.max().isoformat(),samples_sha=digest(CACHE/'edge_validation_samples.parquet'))
    save_json(RESULTS/'edge_validation.json',out);print(out,flush=True)


if __name__=='__main__':fit()
