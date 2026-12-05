"""Attribute frozen-wallet outcomes to instruments, signal exits and traded size."""
import pandas as pd

from paths import PROJECT,RESULTS,read_json,save_json


def summarize(book,training_pairs):
    records=pd.read_parquet(PROJECT/book['ledger']/'trades.parquet')
    by_pair=records.groupby('pair').profit_abs.sum().sort_values(ascending=False)
    open_cash=[]
    for trade in records.itertuples():
        entry=next(order for order in trade.orders if order['ft_is_entry'])
        open_cash.append(entry['safe_price']*entry['amount'])
    pnl=records.profit_abs
    members=records.pair.isin(training_pairs)
    return dict(contracts=int(by_pair.size),profitable_contracts=int((by_pair>0).sum()),
                contributed_by_training_contracts=float(pnl[members].sum()),
                contributed_by_other_contracts=float(pnl[~members].sum()),
                by_contract_usdt={k:float(v) for k,v in by_pair.items()},
                net_without_best_five_usdt=float(pnl.sum()-pnl.nlargest(5).sum()),
                median_entry_usdt=float(pd.Series(open_cash).median()) if open_cash else None,
                profitable_months=sum(m['return_pct']>0 for m in book['months'].values()),
                months=len(book['months']),exit_counts={k:int(n) for k,n in records.exit_reason.value_counts().items()})


def diagnose():
    comparison=read_json(RESULTS/'comparison.json')
    training=set(read_json(RESULTS/'training.json')['pairs'])
    studies={}
    for stage,pools in comparison['books'].items():
        studies[stage]={p:{v:summarize(b,training) for v,b in g.items()} for p,g in pools.items()}
    prior=studies['main']['fixed50']['v1']
    if sum(prior['exit_counts'].values())!=comparison['books']['main']['fixed50']['v1']['full']['trades']:
        raise ValueError('Native closed trades and exit counts differ')
    for stage,pools in studies.items():
        for p,group in pools.items():
            for key,diag in group.items():
                full=comparison['books'][stage][p][key]['full']
                total=diag['contributed_by_training_contracts']+diag['contributed_by_other_contracts']
                if abs(total-(full['end_equity']-full['start_equity']))>.03:
                    raise ValueError(f'Attribution failed to reconcile with net wallet profit: {stage} {p} {key}')
    save_json(RESULTS/'attribution.json',studies)
    return studies


if __name__=='__main__':
    diagnose()
