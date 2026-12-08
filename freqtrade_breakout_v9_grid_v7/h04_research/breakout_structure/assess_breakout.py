"""Compare one-slot funded native H04 wallets, in UTC, using execution-level cash flows."""
import argparse
from collections import defaultdict
from functools import lru_cache
import math

import numpy as np
import pandas as pd

from funded import HERE, PROJECT, RESULTS, STORE, digest, native, read_json, save_json
from minute_risk import fixings
from extended import PROFILES, hashes_for
from portfolio_minute import minute_equity


def drawdown(values):
    return float(100 * (1 - values / np.maximum.accumulate(values)).max())


def ratio(positive, negative):
    return float(positive / negative) if negative > 0 else None


def first_notional(orders):
    first = min((o for o in orders if o['ft_is_entry']), key=lambda o: o['order_filled_timestamp'])
    return first['amount'] * first['safe_price']


@lru_cache(maxsize=1)
def minute_tape():
    return native.PoolMinutes()


class Wallet:
    def __init__(self, profile, case):
        self.profile, self.case = profile, case
        receipt = read_json(RESULTS / f'{profile}_{case}.json')
        self.receipt = receipt
        folder = PROJECT / receipt['directory']
        ledger = folder / 'trades.parquet'
        if digest(ledger) != receipt['trades_sha256']:
            raise ValueError(f'Changed ledger: {ledger}')
        book = pd.read_parquet(ledger).sort_values(['open_date', 'pair'], kind='stable').reset_index(drop=True)
        book['first_notional'] = book.orders.map(first_notional)
        book['normalized_pnl'] = book.profit_abs / book.first_notional
        self.book = book
        result = receipt['full']
        self.start, self.end = (pd.Timestamp(result[key]) for key in ('start', 'end_exclusive'))
        datadir = read_json(folder / 'config.json')['datadir']
        self.nav, self.boundary = minute_equity(book, self.start, self.end, result['initial_equity'],
                                                minute_tape(), lambda pair: fixings(datadir, pair))
        if not (np.isfinite(self.nav).all() and (self.nav > 0).all()
                and abs(self.nav[-1] - result['end_equity']) < .02
                and abs(self.nav[0] + book.profit_abs.sum() - self.nav[-1]) < .02):
            raise ValueError(f'Closing equity or fills fail reconciliation: {ledger}')
        if receipt['extra_bps'] and (receipt['capacity']['highest_nonzero_pct'] > 5.00001 or receipt['capacity']['zero_volume']):
            raise ValueError(f'Minute participation cap breached: {ledger}')
        self.days = pd.Series(self.nav[::1440], index=pd.date_range(self.start, self.end, freq='D'))
        self.months = self.periods('MS')
        self.years = self.periods('YS')

    def interval(self, a, b):
        a, b = max(self.start, a), min(self.end, b)
        i, j = (int((ts - self.start) / pd.Timedelta(minutes=1)) for ts in (a, b))
        nav = self.nav[i:j+1]
        ledger = self.book.loc[self.book.close_date.ge(a) & self.book.close_date.lt(b)]
        pnl = ledger.profit_abs
        pos, neg = float(pnl[pnl > 0].sum()), float(-pnl[pnl < 0].sum())
        daily = self.days.loc[a:b].pct_change().dropna()
        dd = drawdown(nav)
        return dict(start=a.strftime('%Y-%m-%d'), end_exclusive=b.strftime('%Y-%m-%d'),
                    start_equity=float(nav[0]), end_equity=float(nav[-1]), return_pct=float(100*(nav[-1]/nav[0]-1)),
                    minute_dd_pct=dd, trades=len(pnl), wins=int(pnl.gt(0).sum()),
                    win_rate_pct=100*float(pnl.gt(0).mean()) if len(pnl) else None,
                    profit_factor=ratio(pos, neg), gross_wins=pos, gross_losses=neg,
                    daily_sharpe=ratio(float(daily.mean())*np.sqrt(365), daily.std()),
                    calmar=ratio(100*float((nav[-1]/nav[0])**(365/(b-a).days)-1), dd))

    def periods(self, freq):
        grid = pd.date_range(self.start, self.end, freq=freq).union([self.start, self.end]).sort_values()
        return [self.interval(a, b) for a, b in zip(grid[:-1], grid[1:])]

    def fills(self):
        count = outside = 0
        for trade in self.book.itertuples():
            times, bars = minute_tape().arrays(trade.pair)
            for order in trade.orders:
                stamp = order['order_filled_timestamp'] // 1000
                i = times.searchsorted(stamp)
                if i == len(times) or times[i] != stamp:
                    raise ValueError(f'No minute bar for fill at {stamp} on {trade.pair}')
                high, low = bars[i, 1:3]
                price = order['safe_price']
                outside += int(price < low*(1-1e-8) or price > high*(1+1e-8))
                count += 1
        return dict(actual_fills=count, outside_minute_high_low=outside)

    def audit(self):
        full = self.interval(self.start, self.end)
        pnl = self.book.profit_abs
        full['largest_winner_share_of_gross_pct'] = 100*float(pnl.max()/full['gross_wins'])
        return dict(profile=self.profile, case=self.case, full=full, years=self.years,
                    quarters=self.periods('QS'), months=self.months, source=self.receipt['trades_sha256'],
                    signed_funding_usdt=float(self.book.funding_fees.sum()),
                    largest_single_trade_funding_timing_difference_usdt=self.boundary,
                    capacity=self.receipt['capacity'], reconciliation=self.receipt['reconciliation'],
                    fill_check=self.fills(), max_delay=self.receipt['max_delay'])


def matched_trades(baseline, candidate):
    a, b = baseline.book, candidate.book
    by_key = defaultdict(list)
    for t in b.itertuples():
        key = (t.pair, bool(t.is_short), t.open_date.floor('h'))
        by_key[key].append(t.Index)
    match, used = {}, set()
    for delay in (0, 1):
        for t in a.itertuples():
            if t.Index in match:
                continue
            stamp = t.open_date.floor('h') + pd.Timedelta(hours=delay)
            choices = by_key[(t.pair, bool(t.is_short), stamp)]
            for idx in choices:
                if idx not in used:
                    match[t.Index] = (idx, delay)
                    used.add(idx)
                    break
    return match


def capture(baseline, candidate):
    a, b = baseline.book, candidate.book
    matches = matched_trades(baseline, candidate)
    top = a.loc[a.profit_abs.gt(0)].nlargest(math.ceil(.1 * len(a)), 'normalized_pnl').index
    top_matched = [i for i in top if i in matches]
    retained_positive = sum(b.at[matches[i][0], 'profit_abs'] > 0 for i in top_matched)
    kept_return = sum(b.at[matches[i][0], 'normalized_pnl'] for i in top_matched)
    details = []
    for i in top:
        t = a.loc[i]
        j, delay = matches.get(i, (None, None))
        details.append(dict(pair=t.pair, side='short' if t.is_short else 'long', original_open=t.open_date.isoformat(),
                            original_return_on_first_notional_pct=100*t.normalized_pnl, delay_hours=delay,
                            matched_open=None if j is None else b.at[j,'open_date'].isoformat(),
                            matched_return_on_first_notional_pct=None if j is None else 100*b.at[j,'normalized_pnl']))
    baseline_winners = a.index[a.profit_abs > 0]
    return dict(top=len(top), top_matched=len(top_matched), top_matched_profitable=int(retained_positive),
                top_normalized_pnl_retention_pct=100*float(kept_return/a.loc[top, 'normalized_pnl'].sum()),
                top_capture_pct=100*len(top_matched)/len(top), all_baseline_winners=len(baseline_winners),
                matched_baseline_winners=sum(i in matches for i in baseline_winners), exact=sum(v[1]==0 for v in matches.values()),
                plus_one_hour=len(matches)-sum(v[1]==0 for v in matches.values()), baseline_unmatched=len(a)-len(matches),
                candidate_unmatched=len(b)-len(matches), details=details)


def comparisons(x, y):
    return [y[k] > x[k] if x[k] is not None and y[k] is not None else False
            for k in ('return_pct', 'win_rate_pct', 'profit_factor')]


def select():
    control = Wallet('original', 'dev')
    base = control.audit()
    summaries = {}
    for name in PROFILES:
        candidate = Wallet(name, 'dev')
        audit = candidate.audit()
        opportunity = capture(control, candidate)
        flags = comparisons(base['full'], audit['full'])
        annual = [comparisons(x, y) for x, y in zip(base['years'], audit['years'], strict=True)]
        floor = (audit['full']['trades'] >= .85*base['full']['trades'] and opportunity['top_capture_pct'] >= 80)
        dd = audit['full']['minute_dd_pct'] <= base['full']['minute_dd_pct']
        years_won = sum(all(s) for s in annual)
        eligible = all(flags) and dd and floor
        rank = [int(eligible), int(floor), years_won, sum(sum(s) for s in annual), sum(flags)+int(dd),
                audit['full']['return_pct'], -int(name in ('probe_failure', 'retest_failure')), -PROFILES.index(name)]
        summaries[name] = dict(eligible=eligible, rank=rank, audit=audit, opportunity=opportunity,
                               development_metrics_improved=flags, both_opportunity_floors_met=floor, drawdown_pass=dd)
    nominee = max(summaries, key=lambda k: summaries[k]['rank'])
    seal = dict(profile=nominee, eligible=summaries[nominee]['eligible'], files=hashes_for(nominee),
                development_baseline=base, development=summaries,
                ranking='eligible, opportunity floors, years improving all 3 metrics, improved year/metric cells, '
                        'number of full-period improvements including drawdown, total growth, fewer modules, registry order')
    destination = HERE/'selection.json'
    if destination.exists() and read_json(destination) != seal:
        raise ValueError('Refusing to overwrite a different selection')
    save_json(destination, seal)
    print(nominee, seal['eligible'], flush=True)
    for name, row in summaries.items():
        f = row['audit']['full']
        print(name, {k: round(f[k], 3) for k in ('return_pct','win_rate_pct','profit_factor','minute_dd_pct','trades')},
              row['opportunity']['top_matched'], row['opportunity']['top'], row['eligible'])


def paired_blocks(baseline, candidate):
    a, b = pd.DataFrame(baseline.months), pd.DataFrame(candidate.months)
    if not a.start.equals(b.start):
        raise ValueError('Cannot pair mismatched calendar windows')
    n, block, reps = len(a), 3, 6000
    rng = np.random.default_rng(20240101)
    starts = rng.integers(0, n, size=(reps, math.ceil(n/block)))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]
    def stats(df):
        total = lambda name: df[name].to_numpy()[idx].sum(axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            return (100*total('wins')/total('trades'), total('gross_wins')/total('gross_losses'),
                    np.log1p(df['return_pct'].to_numpy()/100)[idx].mean(axis=1))
    wa, pa, ga = stats(a)
    wb, pb, gb = stats(b)
    def limits(x):
        x = x[np.isfinite(x)]
        return [float(n) for n in np.quantile(x, [.025, .5, .975])]
    with np.errstate(invalid='ignore'):
        win, pf = wb-wa, pb-pa
    growth = 100*np.expm1(12*(gb-ga))
    return dict(months=n, block_months=block, repetitions=reps, seed=20240101, percentiles=[2.5,50,97.5],
                win_rate_delta_pp=limits(win), profit_factor_delta=limits(pf),
                annualized_relative_growth_pct=limits(growth),
                finite_repetitions={k:int(np.isfinite(v).sum()) for k,v in [('win_rate',win),('profit_factor',pf),('growth',growth)]})


def market_regimes(wallet):
    frame = pd.read_feather(STORE/'features/BTC_USDT_USDT.feather',columns=['date','eff24']).set_index('date')
    clocks = wallet.book.open_date.dt.floor('h') - pd.Timedelta(hours=1)
    er = frame.eff24.reindex(pd.DatetimeIndex(clocks)).to_numpy()
    labels = np.select([~np.isfinite(er),er >= .35,er <= -.35], ['missing','up','down'], default='range')
    output = {}
    for label, book in wallet.book.groupby(labels):
        pnl = book.profit_abs
        plus, minus = float(pnl[pnl>0].sum()), float(-pnl[pnl<0].sum())
        output[label] = dict(trades=len(pnl),wins=int(pnl.gt(0).sum()),win_rate_pct=100*float(pnl.gt(0).mean()),
                             profit_factor=ratio(plus,minus),net_usdt=plus-minus,
                             median_net_on_first_notional_pct=100*float(book.normalized_pnl.median()))
    return output


def deliver(cases):
    lock = read_json(HERE/'selection.json')
    for case in cases:
        control, candidate = (Wallet(name, case) for name in ('original', lock['profile']))
        data = dict(control=control.audit(), candidate=candidate.audit(), capture=capture(control, candidate),
                    paired_month_blocks=paired_blocks(control, candidate),
                    btc_24h_signed_er_regimes=dict(control=market_regimes(control),candidate=market_regimes(candidate)))
        save_json(RESULTS/'comparison'/f'{case}.json', data)
        if case not in ('full', 'reset'):
            continue
        nav = pd.concat([control.days.rename('original'), candidate.days.rename(lock['profile'])], axis=1)
        nav.to_csv(RESULTS/f'daily_equity_{case}.csv', index_label='utc', float_format='%.8f')
        for w in (control, candidate):
            t = w.book.drop(columns='orders').copy()
            t['entries'] = w.book.orders.map(lambda orders: sum(o['ft_is_entry'] for o in orders))
            t.to_csv(RESULTS/f'trades_{w.profile}_{case}.csv', index=False)
        print(case, {w.profile: (w.audit()['full']['return_pct'], w.audit()['full']['minute_dd_pct']) for w in (control,candidate)})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['select','compare'])
    p.add_argument('cases', nargs='*')
    args = p.parse_args()
    if args.action == 'select':
        select()
    else:
        deliver(args.cases or ['full','reset'])

