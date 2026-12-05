"""Select the pool policy on 24 months and evaluate that frozen choice on five pools."""
import argparse
import numpy as np
import pandas as pd
from inputs import END, EXTRA, HERE, POOLS, PROTOCOL, PoolMinutes, digest, read_json, save_json
from analyze import load_trades, metrics
from replay_pool import CUT, START, completed, receipt, sources

OUT = HERE/'results'
DECISION = OUT/'selection.json'
DEV_POOLS = ('p30','p40','p50')


def book(pool,variant):
    folder = completed(pool,variant)
    trades = load_trades(folder)
    trades['stress5'] = trades.R - trades.notional_turnover*.0005/trades.risk_usdt
    trades['stress10'] = trades.R - trades.notional_turnover*.001/trades.risk_usdt
    return folder,trades


def select():
    table = {}
    eligible = {}
    for variant in ('original',*PROTOCOL['variants']):
        row = {}
        for pool in DEV_POOLS:
            _,trades = book(pool,variant)
            dev = trades[trades.close_date < CUT]
            row[pool] = dict(trades=len(dev),mean_R=float(dev.R.mean()),mean_stress5_R=float(dev.stress5.mean()))
        table[variant] = row
        if variant != 'original' and all(s['trades']>=30 for s in row.values()):
            eligible[variant] = min(s['mean_stress5_R'] for s in row.values())
    if not eligible:
        raise ValueError('No development candidate meets minimum sample size')
    decision = dict(selected=max(eligible,key=eligible.get),training_end_exclusive=str(CUT),minimum_stress5_R=eligible,
                    development=table,sources=sources())
    if DECISION.is_file() and read_json(DECISION)!=decision:
        raise ValueError('An earlier frozen choice differs')
    save_json(DECISION,decision)
    return decision


def summarize(trades,equity,start,end):
    closed = trades[(trades.open_date>=start)&(trades.close_date<end)]
    nav = equity.loc[start:end]
    if nav.empty or nav.index[0]!=start or nav.index[-1]!=end:
        raise ValueError('Missing boundary valuation')
    perf = metrics(closed)
    perf.update(return_pct=float(100*(nav.iloc[-1]/nav.iloc[0]-1)),
                max_hourly_dd_pct=float(100*(1-nav/nav.cummax()).max()),
                mean_stress5_R=float(closed.stress5.mean()) if len(closed) else None,
                mean_stress10_R=float(closed.stress10.mean()) if len(closed) else None,
                carry_in=int(((trades.open_date<start)&(trades.close_date>=start)).sum()),
                carry_out=int(((trades.open_date<end)&(trades.close_date>=end)).sum()),
                outside_reference_trades=int(closed.pair.isin(EXTRA).sum()))
    if len(closed):
        m = closed.set_index('close_date').R.resample('MS').sum()
        perf.update(positive_months=int((m>0).sum()),calendar_months=len(pd.date_range(start,end,freq='MS',inclusive='left')),
                    without_top5_mean_R=float(closed.drop(index=closed.R.nlargest(5).index).R.mean()) if len(closed)>5 else None)
    return perf


def volume(trades,minutes):
    events = {}
    for t in trades.itertuples():
        for order in t.orders:
            key = (t.pair,order['order_filled_timestamp']//60000*60)
            events[key] = events.get(key,0.)+order['amount']
    shares = []
    for (pair,stamp),amount in events.items():
        times, bars = minutes.arrays(pair)
        i = times.searchsorted(stamp)
        if i>=len(times) or times[i]!=stamp or bars[i,4]<=0:
            raise ValueError(f'Missing volume for {pair} at {stamp}')
        shares.append(amount/bars[i,4])
    shares = np.array(shares)
    return dict(minutes=len(shares),above10=int((shares>.1).sum()),above100=int((shares>1).sum()),
                median_pct=float(100*np.median(shares)),max_pct=float(100*shares.max()))


def signal_events(folder):
    events = {}
    for path in (folder/'signals').glob('*.feather'):
        part = pd.read_feather(path)
        if part.enter_long.eq(1).any():
            raise ValueError('Long signal in a short-only wallet')
        rows = part[part.enter_short.eq(1)]
        times = rows.date+pd.Timedelta(hours=1)
        events[path.stem] = dict(zip(times,rows.enter_tag))
    return events


def paired_uncertainty(books, chosen):
    months = pd.date_range(CUT,END,freq='MS',inclusive='left')
    rng = np.random.default_rng(1205)
    starts = rng.integers(0,len(months),size=(20000,4))
    draws = ((starts[:,:,None]+np.arange(3))%len(months)).reshape(-1,12)
    values = {}
    for variant, group in books.items():
        for pool,trades in group.items():
            test = trades[(trades.open_date>=CUT)&(trades.close_date<END)]
            m = test.set_index('close_date').stress5.resample('MS').agg(['sum','count']).reindex(months,fill_value=0)
            totals = m.to_numpy()[draws].sum(axis=1)
            values[variant,pool] = np.divide(totals[:,0],totals[:,1],
                    out=np.full(len(totals),np.nan),where=totals[:,1]>0)
    def interval(x):
        return np.nanquantile(x,[.025,.975]).tolist()
    old = np.stack([values['original',p] for p in POOLS])
    new = np.stack([values[chosen,p] for p in POOLS])
    return dict(method='Paired 3-calendar-month circular blocks of the 12 test months, same resample across portfolios; 20000 draws.',
                per_pool_delta_ci95={p:interval(values[chosen,p]-values['original',p]) for p in POOLS},
                worst_pool_delta_ci95=interval(new.min(axis=0)-old.min(axis=0)))


def evaluate():
    decision = read_json(DECISION)
    if decision['sources'] != sources():
        raise ValueError('Candidate sources changed since development selection')
    chosen = decision['selected']
    results, events, books, entry_keys = {},{},{},{}
    minutes = PoolMinutes()
    for variant in ('original',chosen):
        results[variant],events[variant],books[variant],entry_keys[variant] = {},{},{},{}
        for pool in POOLS:
            folder,trades = book(pool,variant)
            books[variant][pool] = trades[['open_date','close_date','stress5']]
            entry_keys[variant][pool]=set(zip(trades.pair,trades.open_date))
            equity = pd.read_parquet(folder/'hourly_equity.parquet').equity
            periods = list(pd.date_range(START,END,freq='6MS'))
            results[variant][pool] = dict(full=summarize(trades,equity,START,END),test=summarize(trades,equity,CUT,END),
                    halves=[summarize(trades,equity,a,b) for a,b in zip(periods,periods[1:])],
                    volume_full=volume(trades,minutes),ledger_sha256=read_json(receipt(pool,variant))['trades_sha256'])
            if pool in ('p60','mix30'):
                external=trades[trades.pair.isin(EXTRA)]
                results[variant][pool]['new_contracts_full']=metrics(external)
                results[variant][pool]['new_contracts_test']=metrics(external[external.open_date>=CUT])
            listing = events[variant][pool] = signal_events(folder)
            for t in trades.itertuples():
                if listing[t.pair.replace('/','_').replace(':','_')].get(t.open_date)!=t.enter_tag:
                    raise ValueError('An entry did not use the immediately preceding closed signal')
    # Verify raw offers rather than assuming that similar filled trades prove
    # independence. p60 contains every tradable asset in every smaller pool.
    for variant,sets in events.items():
        reference = sets['p60']
        large,standard=entry_keys[variant]['p60'],entry_keys[variant]['p50']
        results[variant]['p60']['entries_vs_p50']=dict(common=len(large&standard),only_p60=len(large-standard),
                                                       only_p50=len(standard-large))
        for pool,current in sets.items():
            mismatches=0
            for pair,actual in current.items():
                all_events=actual.keys()|reference[pair].keys()
                mismatches+=sum(actual.get(t)!=reference[pair].get(t) for t in all_events if START<=t<END)
            results[variant][pool]['shared_asset_offer_differences_vs_p60']=mismatches
            if variant==chosen and mismatches:
                raise ValueError(f'Changed reference-qualified signal under {pool}')
    checks = {}
    for v,row in results.items():
        test=[s['test'] for s in row.values()]
        checks[v]=dict(worst_stress5=min(s['mean_stress5_R'] for s in test),
                       worst_dd=max(s['max_hourly_dd_pct'] for s in test),
                       worst_return=min(s['return_pct'] for s in test),fewest_trades=min(s['trades'] for s in test))
    old,new = checks['original'],checks[chosen]
    gates = dict(all_test_stressed_expectancy_positive=new['worst_stress5']>0,
                 all_test_returns_positive=new['worst_return']>0,all_test_trades_at_least_15=new['fewest_trades']>=15,
                 better_worst_stress5=new['worst_stress5']>old['worst_stress5'],
                 no_higher_worst_drawdown=new['worst_dd']<=old['worst_dd'])
    output=dict(selected=chosen,selection_sha256=digest(DECISION),periods=dict(start=str(START),test=str(CUT),end=str(END)),
                outcomes=results,holdout_comparison=checks,criteria=gates,passed=all(gates.values()),
                uncertainty=paired_uncertainty(books,chosen))
    save_json(OUT/'comparison.json',output)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step',choices=['select','evaluate'])
    step=parser.parse_args().step
    if step=='select':
        print(select()['selected'])
    else:
        print(evaluate()['criteria'])
