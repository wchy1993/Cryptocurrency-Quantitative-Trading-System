"""Summarize the three prespecified strategies, paired uncertainty and signal attribution."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd

from paths_v3 import CACHE, HERE, OUTPUT, PLAN, PROJECT, RESEARCH, digest, read_json, save_json, utc
from audit import hourly_equity, period_metrics
from wallet_v3 import archived, lock, stage_of


VERSIONS=('quality','v2','v3')
POOLS=('fixed50','daily30','daily40','outside_a','outside_b')


@lru_cache(None)
def book(pool,v,bps):
    path=OUTPUT/'cases'/f'{v}_{pool}_{bps}bp.json'
    if path.exists():
        rec=read_json(path)
        directory=PROJECT/rec['directory']
        if rec['seal']!=lock() or rec['execution_source']!=digest(HERE/'execution.py') or digest(directory/'trades.parquet')!=rec['ledger_sha256']:
            raise ValueError('Wallet receipt mismatch')
        full,months,years,capacity,events,delay=(rec[k] for k in ('full','months','years','capacity','execution_events','maximum_exit_delay_min'))
        nav=pd.read_parquet(directory/'hourly_equity.parquet').equity
    else:
        if bps or v=='v3':
            raise FileNotFoundError(path)
        directory=archived(pool,v)
        old=read_json(RESEARCH/'short_v2/results/comparison.json')['books'][stage_of(pool)][pool][v]
        cfg=read_json(directory/'config.json')
        start,end=(pd.to_datetime(d,format='%Y%m%d',utc=True) for d in cfg['timerange'].split('-'))
        trades=pd.read_parquet(directory/'trades.parquet')
        nav,_=hourly_equity(trades,start,end,3000.,Path(cfg['datadir'])/'futures')
        def intervals(freq):
            bounds=pd.date_range(start,end,freq=freq).union(pd.DatetimeIndex([end]))
            return [period_metrics(trades,nav,a,b) for a,b in zip(bounds,bounds[1:])]
        months,years=intervals('MS'),intervals('12MS')
        full=period_metrics(trades,nav,start,end)
        if not np.isclose(full['return_pct'],old['full']['return_pct'],atol=.00001):
            raise ValueError('Archived turnover or transfer baseline did not reproduce')
        capacity=old['capacity']
        events,delay={},0
    if not np.isclose(nav.iloc[0],3000.) or not np.isclose(nav.iloc[-1],full['end_equity']):
        raise ValueError('Incorrect starting or ending wallet')
    t=pd.read_parquet(directory/'trades.parquet')
    last=period_metrics(t,nav,utc('2025-12-01'),nav.index[-1])
    duration=(t.close_date-t.open_date).dt.total_seconds().sum()
    total=(nav.index[-1]-nav.index[0]).total_seconds()
    funding=float(t.funding_fees.sum())
    fees=float(sum(o['amount']*o['safe_price']*(row.fee_open if o['ft_is_entry'] else row.fee_close) for row in t.itertuples() for o in row.orders))
    return dict(full=full,years=years,months=months,last=last,capacity=capacity,execution_events=events,delay=delay,
                positive_months=sum(m['return_pct']>0 for m in months),funding=funding,fees_and_friction=fees,
                exposure_pct=100*duration/total,coins=int(t.pair.nunique()),ledger_sha256=digest(directory/'trades.parquet'),
                directory=directory.relative_to(PROJECT).as_posix())


def uncertainty(a,b):
    m=tuple(zip(a['months'],b['months']))
    if any(x['start']!=y['start'] or x['end_exclusive']!=y['end_exclusive'] for x,y in m):
        raise ValueError('Bootstrap months are not paired')
    spread=np.array([np.log1p(x['return_pct']/100)-np.log1p(y['return_pct']/100) for x,y in m])
    n=len(spread)
    rng=np.random.default_rng(2971)
    starts=rng.integers(n,size=(20000,(n+2)//3,1))
    indices=((starts+np.arange(3))%n).reshape(len(starts),-1)[:,:n]
    est=100*np.expm1(12*spread[indices].mean(axis=1))
    lo,hi=np.quantile(est,[.025,.975])
    return dict(relative_annual_pct=float(100*np.expm1(spread.mean()*12)),low=float(lo),high=float(hi),
                months=n,resamples=len(starts),block_months=3)


def attribution():
    old=book('fixed50','v2',0)
    core=book('fixed50','v3_core',0)
    all_=book('fixed50','v3',0)
    trade=lambda d:pd.read_parquet(PROJECT/d['directory']/'trades.parquet')
    a,control,candidate=map(trade,(old,core,all_))
    def keys(df):
        return set(zip(df.pair,df.open_timestamp))
    codes=candidate.enter_tag.str.rsplit('|',n=1).str[-1]
    result={}
    for family,group in candidate.groupby(codes.map({'Q':'V2','W':'V2','F':'trend','T':'trend'})):
        result[family]=dict(trades=len(group),wins=int(group.profit_abs.gt(0).sum()),net=float(group.profit_abs.sum()),
                            time_hours=float((group.close_date-group.open_date).dt.total_seconds().sum()/3600),
                            by_bracket={k:int(n) for k,n in codes.loc[group.index].value_counts().items()})
    groups=candidate.groupby('pair').profit_abs.sum().sort_values(ascending=False)
    total=float(candidate.profit_abs.sum())
    return dict(families=result,v2_core_common=len(keys(a)&keys(control)),core_full=core['full'],
                core_entries_missing_from_v3=len(keys(control)-keys(candidate)),core_vs_v3_return_points=all_['full']['return_pct']-core['full']['return_pct'],
                top_coin=groups.index[0],top_coin_net=float(groups.iloc[0]),five_best_profit=float(candidate.profit_abs.nlargest(5).sum()),
                net_without_five_best=float(total-candidate.profit_abs.nlargest(5).sum()),
                total_net=total,core_ledger=core['directory'])


def compare():
    panels={p:{v:{str(b):book(p,v,b) for b in ((0,5,10) if p=='fixed50' else (0,5))} for v in VERSIONS} for p in POOLS}
    paired={p:{q:uncertainty(book(p,'v3',0),book(p,q,0)) for q in ('quality','v2')} for p in POOLS}
    def x(v,key='return_pct',period='full',pool='fixed50',bps=0):
        return book(pool,v,bps)[period][key]
    conditions=dict(
        full_return_leads=x('v3')>max(x(s) for s in VERSIONS[:2]),
        last_year_return_leads=x('v3',period='last')>max(x(s,period='last') for s in VERSIONS[:2]),
        full_drawdown_le_v2=x('v3','hourly_drawdown_pct')<=x('v2','hourly_drawdown_pct'),
        last_drawdown_le_quality=x('v3','hourly_drawdown_pct','last')<=x('quality','hourly_drawdown_pct','last'),
        cost_and_capacity_lead=all(x('v3',bps=b)>max(0.,*(x(s,bps=b) for s in VERSIONS[:2])) for b in (5,10)),
        ranked_pools_beat_quality=all(x('v3',pool=p)>x('quality',pool=p) for p in ('daily30','daily40')),
        positive_external_stress=all(x('v3',pool=p,bps=5)>0 for p in ('outside_a','outside_b')),
        external_native_beats_quality=all(x('v3',pool=p)>x('quality',pool=p) for p in ('outside_a','outside_b')))
    import freqtrade
    import ccxt
    import platform
    result=dict(panels=panels,paired=paired,attribution=attribution(),gates=conditions,passed=all(conditions.values()),
                strategy_seal=lock(),paper_path=read_json(OUTPUT/'live_path.json'),minute_risk=read_json(OUTPUT/'minute_risk.json'),
                ticks=read_json(OUTPUT/'tick_check.json'),shock=read_json(OUTPUT/'december.json'),
                public_feed=read_json(OUTPUT/'public_feed.json'),software=dict(freqtrade=freqtrade.__version__,ccxt=ccxt.__version__,
                    python=platform.python_version(),pandas=pd.__version__))
    save_json(OUTPUT/'comparison.json',result)
    print('Historical replacement gates',conditions)


if __name__=='__main__':
    compare()
