"""Compare the published and frozen wallets, including correlated calendar-block uncertainty."""
import numpy as np
import pandas as pd
from common import CANDLES, EARLY, HERE, POOL, POOL_DATA, PROTOCOL, RESULTS, STRATEGY, WORK, digest, read_json, save_json, utc
from case import receipt
from accounting import account, segment, observed_capacity
from inputs import PoolMinutes
from mapped_minutes import MappedMinutes

CORE=('fixed30','daily30','fixed40','daily40','fixed50','daily50')
EARLY_POOLS=('fixed50','daily30')
ALL_POOLS=(*CORE,'fixed60','daily60')


def get_book(stage,pool,variant):
    start,end=map(utc,PROTOCOL['main_history' if stage=='main' else 'external_time'])
    control=variant=='quality'
    selected=read_json(RESULTS/'selection.json')['chosen']
    if control and stage=='main':
        label='reserve_'+('daily' if pool.startswith('daily') else 'fixed')
        n=int(pool.removeprefix('fixed').removeprefix('daily'))
        old=read_json(POOL/'turnover'/'results'/'cases'/f'{label}_{n}_original.json')
        folder=POOL_DATA/old['directory']
    else:
        key=receipt(stage,pool,'quality','published') if control else receipt(stage,pool,selected['setup'],selected['exit'])
        old=read_json(key)
        folder=WORK/old['directory']
    if digest(folder/'trades.parquet')!=old['ledger_sha256']:
        raise ValueError('Changed native ledger')
    data_dir=CANDLES.parent if stage=='main' else EARLY/'data'
    records,nav,cash=account(folder,data_dir,start,end,control)
    periods=dict(full=segment(records,nav,cash,start,end))
    cutoff=utc(PROTOCOL['recent_test'][0]) if stage=='main' else start
    periods['test']=segment(records,nav,cash,cutoff,end)
    selected_trades=records[(records.open_date>=cutoff)&(records.close_date<end)]
    ordered=records.sort_values(['open_date','close_date'],kind='stable')
    starting_cash=3000.+ordered.profit_abs.cumsum().shift(1,fill_value=0)
    initial_risk_pct=(100*ordered.risk_usdt/starting_cash).reindex(selected_trades.index)
    curve=nav.loc[cutoff:end]
    trough=(1-curve/curve.cummax()).idxmax()
    peak=curve.loc[:trough].idxmax()
    group=selected_trades.groupby('exit_reason').profit_abs
    pnl=selected_trades.profit_abs
    periods['test_detail']=dict(drawdown_peak=str(peak),drawdown_trough=str(trough),
                realized_net_usdt=float(pnl.sum()),net_excluding_best_five_usdt=float(pnl.sum()-pnl.nlargest(5).sum()),
                median_initial_risk_pct=float(initial_risk_pct.median()),
                positive_pairs=int((selected_trades.groupby('pair').profit_abs.sum()>0).sum()),
                traded_pairs=int(selected_trades.pair.nunique()),
                profit_factor=float(pnl[pnl>0].sum()/-pnl[pnl<0].sum()) if (pnl<0).any() else None,
                exits={k:dict(trades=int(group.size()[k]),net_usdt=float(v)) for k,v in group.sum().items()})
    if control and stage=='main':
        for period in ('full','test'):
            if (not np.isclose(old[period]['return_pct'],periods[period]['return_pct'])
                or not np.isclose(old[period]['max_hourly_dd_pct'],periods[period]['dd_pct'])
                or old[period]['trades']!=periods[period]['trades']):
                raise ValueError('Comparison does not reproduce published control')
    months=pd.date_range(start,end,freq='MS')
    periods['months']={a.strftime('%Y-%m'):segment(records,nav,cash,a,b) for a,b in zip(months,months[1:])}
    monthly=[s['return_pct']/100 for m,s in periods['months'].items() if m>=cutoff.strftime('%Y-%m')]
    trailing_six=[100*(np.prod(1+np.asarray(monthly[i:i+6]))-1) for i in range(len(monthly)-5)]
    periods['test_detail'].update(positive_months=sum(r>0 for r in monthly),months=len(monthly),
                                  worst_rolling_six_months_pct=min(trailing_six))
    cuts=pd.date_range(start,end,freq='6MS')
    periods['halves']={a.strftime('%Y-%m'):segment(records,nav,cash,a,b) for a,b in zip(cuts,cuts[1:])}
    minutes=PoolMinutes() if stage=='main' else MappedMinutes(EARLY/'minutes')
    periods['capacity']=observed_capacity(records,minutes)
    periods['ledger_sha256']=old['ledger_sha256']
    periods['ledger']=folder.relative_to(HERE.parents[1]).as_posix()
    return periods


def paired(books,stage,pools):
    start=PROTOCOL['recent_test'][0] if stage=='main' else PROTOCOL['external_time'][0]
    months=[t for t in books[pools[0]]['quality']['months'] if t>=start[:7]]
    rng=np.random.default_rng(1205)
    starts=rng.integers(0,len(months),(20000,(len(months)+2)//3))
    draws=((starts[:,:,None]+np.arange(3))%len(months)).reshape(20000,-1)[:,:len(months)]
    deltas=[]
    by_pool={}
    for pool in pools:
        samples=[]
        for version in ('quality','new'):
            values=np.array([books[pool][version]['months'][m]['return_pct']/100 for m in months])
            growth=100*np.expm1(np.log1p(values)[draws].sum(axis=1))
            samples.append(growth)
        delta=samples[1]-samples[0]
        deltas.append(delta)
        by_pool[pool]=np.quantile(delta,[.025,.975]).tolist()
    return dict(calendar_months=months,delta_points_ci95=by_pool,
                min_delta_points_ci95=np.quantile(np.min(deltas,axis=0),[.025,.975]).tolist())


def evaluate():
    result={}
    for stage,pools in [('main',ALL_POOLS),('early',EARLY_POOLS)]:
        result[stage]={p:{v:get_book(stage,p,v) for v in ('quality','new')} for p in pools}
    core=result['main']
    old=[core[p]['quality']['test'] for p in CORE]
    new=[core[p]['new']['test'] for p in CORE]
    early=result['early']
    gates=dict(higher_full_50=core['fixed50']['new']['full']['return_pct']>core['fixed50']['quality']['full']['return_pct'],
               every_core_positive=all(x['return_pct']>0 for x in new),
               every_core_stress_positive=all(x['stressed_pct']>0 for x in new),
               every_core_beats_net=all(a['return_pct']>b['return_pct'] for a,b in zip(new,old)),
               all_core_have_20=min(x['trades'] for x in new)>=20,
               worst_core_dd_not_higher=max(x['dd_pct'] for x in new)<=max(x['dd_pct'] for x in old),
               both_early_beat_cash=all(early[p]['new']['full']['return_pct']>early[p]['quality']['full']['return_pct'] for p in EARLY_POOLS),
               both_early_stress_positive=all(early[p]['new']['full']['stressed_pct']>0 for p in EARLY_POOLS),
               both_early_have_20=min(early[p]['new']['full']['trades'] for p in EARLY_POOLS)>=20)
    output=dict(selected=read_json(RESULTS/'selection.json')['chosen'],books=result,criteria=gates,passed=all(gates.values()),
                paired={s:paired(result[s],s,p) for s,p in [('main',CORE),('early',EARLY_POOLS)]},
                source=digest(STRATEGY),selection_sha256=digest(RESULTS/'selection.json'))
    save_json(RESULTS/'comparison.json',output)
    return output


if __name__=='__main__':
    print(evaluate()['criteria'])
