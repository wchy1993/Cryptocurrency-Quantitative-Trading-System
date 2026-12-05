"""Compare observed cash, costs, hourly drawdowns and time-correlated uncertainty across wallets."""
import numpy as np
import pandas as pd
from paths import HERE,PROJECT,RESULTS,V1,WINDOWS,WORK,digest,read_json,save_json
from wallet import DATES,receipt

PRIMARY=('daily30','daily40','fixed50')
POOLS=('fixed30','daily30','fixed40','daily40','fixed50','daily50','fixed60','daily60')


def new_book(stage,pool,scope,profile):
    note=read_json(receipt(stage,pool,scope,profile))
    root=WORK/note['directory']
    file=root/'trades.parquet'
    if digest(file)!=note['ledger_sha256']:
        raise ValueError('Changed evaluation ledger')
    dates=WINDOWS['forward'] if stage=='forward' else DATES[stage]
    cfg=read_json(root/'config.json')
    if cfg['timerange']!='-'.join(x.replace('-','') for x in dates):
        raise ValueError('Wrong evaluation period')
    m=note['metrics']
    return dict(full=m['full'],test=m['years']['2025-12'] if stage=='main' else m['full'],months=m['months'],
                capacity=note['capacity'],ledger=root.relative_to(PROJECT).as_posix(),sha256=note['ledger_sha256'])


def paired(a,b,months):
    rng=np.random.default_rng(1205)
    n=len(months)
    starts=rng.integers(0,n,(20000,(n+2)//3))
    rows=((starts[:,:,None]+np.arange(3))%n).reshape(20000,-1)[:,:n]
    def growth(s):
        r=np.array([s['months'][m]['return_pct']/100 for m in months])
        return np.expm1(np.log1p(r)[rows].sum(axis=1))*100
    return np.quantile(growth(a)-growth(b),[.025,.975]).tolist()


def compare():
    choice=read_json(RESULTS/'selection.json')['chosen']
    old=read_json(V1/'results'/'comparison.json')['books']['main']
    all_books={}
    intervals={}
    for stage,pools in [('main',POOLS),('external',('outside_a','outside_b')),('forward',('outside_a','outside_b'))]:
        books={}
        comparisons={}
        for p in pools:
            if stage=='main':
                group={}
                for key,tag in [('v1','new'),('quality','quality')]:
                    ref=old[p][tag]
                    if digest(PROJECT/ref['ledger']/'trades.parquet')!=ref['ledger_sha256']:
                        raise ValueError('Archived comparison changed')
                    group[key]={k:ref[k] for k in ('full','test','months','capacity','ledger')}
                    group[key]['sha256']=ref['ledger_sha256']
            else:
                group={k:new_book(stage,p,k,'original') for k in ('v1','quality')}
            group['v2']=new_book(stage,p,choice['scope'],choice['profile'])
            months=[m for m in group['v2']['months'] if stage!='main' or m>='2025-12']
            comparisons[p]={k:paired(group['v2'],group[k],months) for k in ('v1','quality')}
            books[p]=group
        all_books[stage]=books
        intervals[stage]=comparisons
    primary=[all_books['main'][p] for p in PRIMARY]
    independent=list(all_books['external'].values())
    forward=list(all_books['forward'].values())
    checks_v1=dict(higher_three_year_net=all(z['v2']['full']['return_pct']>z['v1']['full']['return_pct'] for z in primary),
       no_larger_three_year_drawdown=all(z['v2']['full']['dd_pct']<=z['v1']['full']['dd_pct'] for z in primary),
       last_year_positive_under_stress=all(z['v2']['test']['stressed_pct']>0 for z in primary),
       last_year_at_least_30_trades=all(z['v2']['test']['trades']>=30 for z in primary))
    checks_quality=dict(higher_three_year_net=all(z['v2']['full']['return_pct']>z['quality']['full']['return_pct'] for z in primary),
       higher_last_year_net=all(z['v2']['test']['return_pct']>z['quality']['test']['return_pct'] for z in primary),
       no_larger_last_year_drawdown=all(z['v2']['test']['dd_pct']<=z['quality']['test']['dd_pct'] for z in primary),
       outside_higher_than_both=all(z['v2']['full']['return_pct']>max(z[k]['full']['return_pct'] for k in ('quality','v1')) for z in independent),
       outside_drawdown_no_larger_than_quality=all(z['v2']['full']['dd_pct']<=z['quality']['full']['dd_pct'] for z in independent),
       outside_stress_positive_and_30=all(z['v2']['full']['stressed_pct']>0 and z['v2']['full']['trades']>=30 for z in independent),
       forward_both_positive_after_stress=all(z['v2']['full']['stressed_pct']>0 for z in forward))
    result=dict(choice=choice,books=all_books,paired_calendar_block_difference_ci95=intervals,checks_v1=checks_v1,
        checks_quality=checks_quality,passes_v1=all(checks_v1.values()),passes_quality=all(checks_v1.values()) and all(checks_quality.values()),
        validation_lock_sha256=digest(RESULTS/'validation_lock.json'))
    save_json(RESULTS/'comparison.json',result)
    print('V1',checks_v1,'quality',checks_quality)
    return result


if __name__=='__main__':
    compare()
