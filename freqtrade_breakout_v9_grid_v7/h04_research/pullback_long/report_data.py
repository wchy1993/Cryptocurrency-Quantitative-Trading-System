"""Reconcile cash, direction, minute-close risk, turnover membership and paired uncertainty."""
from pathlib import Path
import numpy as np
import pandas as pd

from replay_long import HERE, PROJECT, RESULTS, WORK, digest, read_json, native
from portfolio_minute import portfolio_minute_risk
from locations import EARLY, FRESH, save_json


def uncertainty(old, new):
    a,b=old['months'],new['months']
    assert [(x['start'],x['end_exclusive']) for x in a]==[(x['start'],x['end_exclusive']) for x in b]
    n=len(a)
    # Paired circular moving blocks keep clustering and same-month market effects.
    rng=np.random.default_rng(20240101)
    group=rng.integers(n,size=(6000,(n+2)//3))
    idx=((group[:,:,None]+np.arange(3))%n).reshape(len(group),-1)[:,:n]
    def stats(series):
        log=np.log1p(np.array([m['return_pct'] for m in series])/100)
        wins=np.array([m['wins'] for m in series])
        trades=np.array([m['trades'] for m in series])
        return log[idx].mean(axis=1)*12,100*wins[idx].sum(axis=1)/np.maximum(1,trades[idx].sum(axis=1))
    ra,wa=stats(a);rb,wb=stats(b)
    point=np.log1p([m['return_pct']/100 for m in b])-np.log1p([m['return_pct']/100 for m in a])
    return dict(block_months=3,resamples=6000,months=n,seed=20240101,
                win_delta_pp_interval=np.quantile(wb-wa,[.025,.975]).tolist(),
                relative_annual_growth_pct_interval=(100*np.expm1(np.quantile(rb-ra,[.025,.975]))).tolist(),
                new_better_months=int((point>1e-10).sum()),new_worse_months=int((point< -1e-10).sum()),
                equal_months=int((abs(point)<=1e-10).sum()))


def run():
    rule=read_json(HERE/'nominee.json')['rule']
    ranks=pd.read_parquet(WORK/'published50_prior_day_turnover.parquet')
    if digest(WORK/'published50_prior_day_turnover.parquet')!=read_json(
            HERE.parent/'rotation_pools/turnover/results/reserve_daily_membership.json')['files_by_size']['30']['sha256']:
        raise ValueError('Unexpected turnover inputs')
    export=RESULTS/'ledgers'
    export.mkdir(exist_ok=True)
    summary={}
    monthly=[];ledgers=[];curves=[]
    for label, suffix in [('published','0bp_20261201'),('stress','5bp_20261201'),
                          ('delay60','5bp_20261201_delay60'),('turnover30','5bp_20261201_top30'),
                          ('turnover40','5bp_20261201_top40'),('outside39','outside_5bp'),
                          ('early38','early_5bp'),('all50ready','all50ready_5bp'),('forward3000','5bp_20261201')]:
        cases={}
        for name in ('original',rule):
            base=RESULTS/'forward' if label=='forward3000' else RESULTS
            rec=read_json(base/f'{name}_{suffix}.json')
            path=PROJECT/rec['directory']
            ledger=pd.read_parquet(path/'trades.parquet')
            assert digest(path/'trades.parquet')==rec['trades_sha256'] and not ledger.is_short.any() and not ledger.is_open.any()
            assert ledger.enter_tag.eq('grid_box_long').all()
            assert np.isclose(3000.+ledger.profit_abs.sum(),rec['full']['end_equity'],atol=.02,rtol=1e-10)
            assert (ledger.fee_open==ledger.fee_close).all() and ledger.fee_open.eq(.0008 if label=='published' else .0013).all()
            top=30 if label=='turnover30' else 40 if label=='turnover40' else None
            if top:
                assert all(ranks.at[t.open_date.floor('D'),t.pair]<=top for t in ledger.itertuples())
            if label!='published':
                assert rec['capacity']['highest_nonzero_pct']<=5.000001 and rec['capacity']['zero_volume']==0
            if label=='delay60':
                assert (pd.DatetimeIndex(ledger.open_date).as_unit('s').asi8%3600==60).all()
            tape=(native.MappedMinutes((EARLY if label=='early38' else FRESH)/'minutes')
                  if label in ('early38','outside39') else native.PoolMinutes())
            risk=portfolio_minute_risk(rec,tape)
            cases[name]={'receipt':(base/f'{name}_{suffix}.json').relative_to(HERE).as_posix(),
                         'full':rec['full'],'years':rec['years'],'minute_risk':risk,'capacity':rec['capacity'],
                         'max_exit_wait_minutes':rec['max_delay'],'filled_symbols':int(ledger.pair.nunique()),
                         'max_cash_error':rec['reconciliation']}
            if label in ('published','stress'):
                curve=pd.read_parquet(path/'hourly_equity.parquet').iloc[:,0].rename(name+'_'+label)
                curves.append(curve)
                cols=['pair','open_date','close_date','open_rate','close_rate','amount','leverage','fee_open','fee_close',
                      'initial_stop_loss_abs','trade_duration','exit_reason','funding_fees','profit_ratio','profit_abs']
                ledgers.append(ledger[cols].assign(rule=name,case=label))
                monthly.extend(dict(rule=name,case=label,**m) for m in rec['months'])
        old,new=[read_json(HERE/cases[n]['receipt']) for n in ('original',rule)]
        cases['paired_months']=uncertainty(old,new)
        summary[label]=cases
    pd.concat(curves,axis=1).to_parquet(export/'hourly_equity.parquet')
    pd.concat(ledgers,ignore_index=True).to_csv(export/'individual_trades.csv',index=False,float_format='%.10g')
    pd.DataFrame(monthly).to_csv(export/'monthly.csv',index=False,float_format='%.10g')
    save_json(RESULTS/'verification.json',summary)
    print('Reconciled', len(summary)*2,'funded wallets')


if __name__=='__main__':
    run()
