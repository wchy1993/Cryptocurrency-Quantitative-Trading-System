"""Settle the two wallets from fills, measure shared-account interactions and compare execution capacity."""
import sys

import numpy as np
import pandas as pd

from replay_four import CONTROL, HERE, ORIGINAL, PERIOD, RESULTS, ROOT, STORE, digest, inputs, read_json, save_json
from verify_four import BEGIN, END, check_configuration, check_control, check_market_files, check_mapped_minutes, check_positions, check_short_trades, check_signals, load_ledger
from audit import hourly_equity, period_metrics
from compare import volume_participation
from mapped_minutes import MappedMinutes, prepare_cache

sys.path.append(str(HERE.parent / 'standalone_short'))
from accounting import observed_capacity


def order_notionals(trades):
    fills = [(pd.Timestamp(o['order_filled_timestamp'], unit='ms', tz='UTC'), o['amount']*o['safe_price'])
             for orders in trades.orders for o in orders]
    return pd.Series([size for _,size in fills], index=pd.DatetimeIndex([stamp for stamp,_ in fills]))


def period(trades, curve, notionals, start, end):
    metrics = period_metrics(trades, curve, start, end)
    turnover = float(notionals.loc[(notionals.index>=start)&(notionals.index<end)].sum())
    starting = metrics['initial_equity']
    pnl = metrics['end_equity'] - starting
    metrics.update(turnover=turnover, extra_5bp_return_pct=100*(pnl-.0005*turnover)/starting,
                   extra_10bp_return_pct=100*(pnl-.001*turnover)/starting)
    return metrics


def evaluation(folder, trades):
    curve, max_error = hourly_equity(trades, BEGIN, END, 3000.)
    native = read_json(folder/'summary.json')
    if not np.isclose(curve.iloc[-1], native['final'], rtol=1e-10, atol=.02):
        raise ValueError('Hourly equity failed to reconcile to the native closing balance')
    stats = {}
    for s, g in trades.groupby('sleeve'):
        stats[s] = dict(trades=len(g), wins=int(g.profit_abs.gt(0).sum()), hit_pct=100*float(g.profit_abs.gt(0).mean()),
                        pnl=float(g.profit_abs.sum()), funding=float(g.funding_fees.sum()),
                        handoffs=int(g.exit_reason.eq('yield_to_breakout').sum()),
                        watchlist_exits=int(g.exit_reason.eq('recovery_yield_rotation').sum()))
    notional = order_notionals(trades)
    year_edges = pd.date_range(BEGIN, END, freq='12MS')
    month_edges = pd.date_range(BEGIN, END, freq='MS')
    months = {a.strftime('%Y-%m'):period(trades,curve,notional,a,b) for a,b in zip(month_edges,month_edges[1:])}
    full = period(trades,curve,notional,BEGIN,END)
    if abs(sum(v['pnl'] for v in stats.values()) - (full['end_equity']-full['initial_equity']))>.03:
        raise ValueError('Four sleeves do not add to wallet profit')
    info = dict(full=full, annual=[period(trades,curve,notional,a,b) for a,b in zip(year_edges,year_edges[1:])],
                months=months, positive_months=sum(v['return_pct']>0 for v in months.values()),
                sleeves=stats, highest_reconciliation_error_usdt=max_error, concurrency=check_positions(trades),
                funding=float(trades.funding_fees.sum()), fees=.0008*float(notional.sum()),
                ledger=(folder/'trades.parquet').relative_to(ROOT).as_posix(), ledger_sha256=native['trades_sha256'])
    return info, curve


def interactions(control, replacement):
    fields = ['pair','open_date','is_short','enter_tag']
    joined = {}
    for label in ('H04','Pullback V2','Recovery'):
        left = control.loc[control.sleeve.eq(label),fields+['amount','profit_abs']]
        right = replacement.loc[replacement.sleeve.eq(label),fields+['amount','profit_abs']]
        matched = left.merge(right, on=fields, validate='one_to_one', suffixes=('_control','_replacement'))
        joined[label] = dict(common_entries=len(matched), control_only=len(left)-len(matched), replacement_only=len(right)-len(matched),
                             different_quantity_at_common=int((~np.isclose(matched.amount_control,matched.amount_replacement,rtol=1e-10,atol=1e-9)).sum()))
    return joined


def monthly_comparison(a, b):
    labels = list(a['months'])
    paired = np.array([np.log1p(b['months'][m]['return_pct']/100)-np.log1p(a['months'][m]['return_pct']/100) for m in labels])
    rng = np.random.default_rng(1205)
    starts = rng.integers(0,len(paired),size=(20000,len(paired)//3))
    positions = ((starts[:,:,None]+np.arange(3))%len(paired)).reshape(-1,len(paired))
    low, high = 100*np.expm1(12*np.quantile(paired[positions].mean(axis=1),[.025,.975]))
    return dict(outperforming_months=int((paired>0).sum()), months=len(paired),
                relative_growth_pct=100*(b['full']['end_equity']/a['full']['end_equity']-1),
                annualized_relative_growth_pct=100*np.expm1(12*paired.mean()),
                descriptive_quarter_block_annualized_ci95=[float(low),float(high)])


def execution_capacity(original, replacement):
    books = {'original':original, 'v2':replacement, 'quality_short':original[original.sleeve.eq('Short rotation')],
             'v2_short':replacement[replacement.sleeve.eq('Short V2')]}
    # Use fill times. The opening and closing orders of one position can fall in different years.
    cutoffs = pd.date_range(BEGIN,END,freq='12MS').as_unit('ms').asi8
    for side,trades in [('original',original),('v2',replacement)]:
        buckets = [{} for _ in cutoffs[1:]]
        for trade in trades.itertuples():
            for order in trade.orders:
                year = int(np.searchsorted(cutoffs,order['order_filled_timestamp'],side='right'))-1
                if not 0 <= year < len(buckets):
                    raise ValueError('Fill outside of the study years')
                buckets[year].setdefault(trade.pair,[]).append(order)
        for i,bucket in enumerate(buckets):
            books[f'{side}_year_{i+1}'] = pd.DataFrame(bucket.items(),columns=['pair','orders'])
    stats = volume_participation(books)
    tape = MappedMinutes(prepare_cache())
    for label in ('original','v2','quality_short','v2_short'):
        individual = observed_capacity(books[label],tape)
        current = stats[label]
        if (individual['minutes'],individual['above100'],individual['zero_volume']) != (
                current['filled_market_minutes'],current['above_100pct'],current['zero_volume']):
            raise ValueError('Per-trade capacity check and portfolio volume audit disagree')
        current.update(affected_trades=individual['affected_trades'],
                       affected_trade_net_usdt=individual['affected_trade_net_usdt'])
    for side in ('original','v2'):
        for metric in ('filled_market_minutes','above_100pct','zero_volume'):
            if sum(stats[f'{side}_year_{i}'][metric] for i in (1,2,3)) != stats[side][metric]:
                raise ValueError('Annual execution diagnostics failed to reconcile')
    return stats


def analysis():
    receipt = read_json(RESULTS/'four_with_v2.json')
    if receipt['signatures'] != inputs():
        raise ValueError('The replacement receipt has changed inputs')
    candidate = ROOT/receipt['directory']
    checks = dict(pinned_files=check_market_files(), mapped_data=check_mapped_minutes(), control=check_control(), routing_only=check_configuration(candidate))
    checks['signals'], offers = check_signals(candidate)
    a, b = load_ledger(CONTROL), load_ledger(candidate)
    checks['v2_fills'] = check_short_trades(candidate,b,offers)
    if set(a.sleeve)!={'H04','Recovery','Pullback V2','Short rotation'} or set(b.sleeve)!={'H04','Recovery','Pullback V2','Short V2'}:
        raise ValueError('Wrong combination of sleeves')
    first, first_nav = evaluation(CONTROL,a)
    second, second_nav = evaluation(candidate,b)
    baseline = pd.read_parquet(ORIGINAL/'hourly_equity.parquet').equity
    np.testing.assert_allclose(first_nav.to_numpy(),baseline.to_numpy(),rtol=1e-11,atol=1e-6)
    cap = execution_capacity(a, b)
    second_nav.rename('equity').rename_axis('hour_utc').to_frame().to_parquet(candidate/'hourly_equity.parquet')
    overall = dict(original=first,replacement=second, attribution=interactions(a,b), capacity=cap,
                   relative=monthly_comparison(first,second),verified=checks)
    save_json(RESULTS/'comparison.json',overall)
    print({k:overall[k]['full'] for k in ('original','replacement')},flush=True)
    return overall


if __name__=='__main__':
    analysis()
