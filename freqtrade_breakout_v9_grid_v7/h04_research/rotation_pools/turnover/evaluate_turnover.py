"""Compare all reserve wallets on the same months and attribute changes when the pool shrinks."""
import numpy as np
import pandas as pd

from turnover_inputs import END, OUT, ROOT, SIZES, digest, read_json, save_json
from pool_evaluation import load_trades
from replay_pool import CUT, START

GROUPS = {'reserve_fixed': '固定榜单', 'reserve_daily': '逐日重排'}
VARIANTS = {'original': '原版', 'anchor_rebound': '固定参照版', 'persistent_liquidity': '量能过滤版'}
PRIMARY = (30, 40, 50)
MONTHS = pd.date_range(CUT, END, freq='MS', inclusive='left')


def entry_keys(trades):
    return set(zip(trades.pair, trades.open_date))


def cash_cost_stress(trades, folder):
    nav = pd.read_parquet(folder / 'hourly_equity.parquet').equity
    start_ms, end_ms = CUT.timestamp() * 1000, END.timestamp() * 1000
    turnover = sum(order['safe_price'] * order['amount'] for orders in trades.orders for order in orders
                   if start_ms <= order['order_filled_timestamp'] < end_ms)
    start, end = float(nav.at[CUT]), float(nav.at[END])
    if turnover <= 0:
        raise ValueError('A nonempty validation wallet has no filled turnover')
    cost = float(turnover * .0005)
    return dict(opening_equity_usdt=start, traded_notional_usdt=float(turnover), extra_cost_usdt=cost,
                same_fills_return_pct=100 * (end - start - cost) / start,
                break_even_extra_bps_per_fill=10000 * (end - start) / turnover)


def load_cases():
    cases, books = {}, {}
    verification = read_json(OUT / 'verification.json')
    if len(verification['ledger_hashes']) != len(GROUPS) * len(SIZES) * len(VARIANTS):
        raise ValueError('Incomplete independent verification')
    for g in GROUPS:
        for n in SIZES:
            for v in VARIANTS:
                key = f'{g}_{n}_{v}'
                case = read_json(OUT / 'cases' / (key + '.json'))
                if case['ledger_sha256'] != verification['ledger_hashes'][key]:
                    raise ValueError(f'Independent ledger hash does not match {key}')
                folder = ROOT / case['directory']
                data = load_trades(folder)
                case['test_cash_cost_stress'] = cash_cost_stress(data, folder)
                test = data[(data.open_date >= CUT) & (data.close_date < END)].copy()
                test['stress5'] = test.R - test.notional_turnover * .0005 / test.risk_usdt
                if (len(test) != case['test']['trades'] or
                        not np.isclose(test.stress5.mean(), case['test']['mean_stress5_R'])):
                    raise ValueError(f'Wallet test period did not reconcile for {key}')
                cases[g, n, v], books[g, n, v] = case, test
    return cases, books


def bootstrap_draws(books):
    # Common month indices retain both cross-wallet correlation and runs of short signals.
    rng = np.random.default_rng(1205)
    starts = rng.integers(0, len(MONTHS), size=(20000, 4))
    calendar = ((starts[:, :, None] + np.arange(3)) % len(MONTHS)).reshape(-1, 12)
    result = {}
    for key, trades in books.items():
        monthly = trades.set_index('close_date').stress5.resample('MS').agg(['sum', 'count'])
        totals = monthly.reindex(MONTHS, fill_value=0).to_numpy()[calendar].sum(axis=1)
        result[key] = np.divide(totals[:, 0], totals[:, 1], out=np.full(len(totals), np.nan),
                                where=totals[:, 1] > 0)
    return result


def screen(cases, draws, g, sizes):
    outcomes, worst_draws = {}, {}
    for v in VARIANTS:
        values = [cases[g, n, v]['test'] for n in sizes]
        outcomes[v] = dict(worst_stress5_R=min(s['mean_stress5_R'] for s in values),
                           worst_drawdown_pct=max(s['max_hourly_dd_pct'] for s in values),
                           worst_return_pct=min(s['return_pct'] for s in values),
                           fewest_trades=min(s['trades'] for s in values))
        worst_draws[v] = np.stack([draws[g, n, v] for n in sizes]).min(axis=0)
    base = outcomes['original']
    for v in VARIANTS:
        if v == 'original':
            continue
        s = outcomes[v]
        gates = dict(positive_returns=s['worst_return_pct'] > 0, positive_stress=s['worst_stress5_R'] > 0,
                     enough_trades=s['fewest_trades'] >= 15, better_worst_edge=s['worst_stress5_R'] > base['worst_stress5_R'],
                     no_higher_worst_drawdown=s['worst_drawdown_pct'] <= base['worst_drawdown_pct'])
        s.update(criteria=gates, passed=all(gates.values()),
                 paired_worst_edge_delta_ci95=np.nanquantile(worst_draws[v] - worst_draws['original'],
                                                           [.025, .975]).tolist())
    return outcomes


def attribution(books):
    fixed = read_json(OUT / 'reserve_fixed_membership.json')['pairs_by_size']
    schedule = read_json(OUT / 'reserve_daily_membership.json')['files_by_size']['50']
    ranks = pd.read_parquet(ROOT / schedule['file'])
    rows, veto = {}, {}
    for g in GROUPS:
        rows[g], veto[g] = {}, {}
        original50 = books[g, 50, 'original']
        for n in (30, 40):
            allowed = set(fixed[str(n)])
            active = [t.pair in allowed if g == 'reserve_fixed' else
                      ranks.at[t.open_date.floor('D'), t.pair] <= n for t in original50.itertuples()]
            subset = books[g, n, 'original']
            x, y = entry_keys(original50), entry_keys(subset)
            excluded = original50.loc[~np.asarray(active, dtype=bool)]
            by_pair = excluded.groupby('pair').R.sum().sort_values(ascending=False)
            rows[g][str(n)] = dict(base50_trades=len(original50), base50_net_R=float(original50.R.sum()),
                base50_excluded_entries=len(excluded), base50_excluded_R=float(excluded.R.sum()),
                excluded_base50_net_R_by_pair={pair: float(value) for pair, value in by_pair.items()},
                shared_entries=len(x & y), only_base50=len(x - y), only_smaller_pool=len(y - x),
                smaller_pool_unique_R=float(subset.loc[[k not in x for k in zip(subset.pair, subset.open_date)], 'R'].sum()))
        for n in SIZES:
            ref, filtered = books[g, n, 'anchor_rebound'], books[g, n, 'persistent_liquidity']
            left, right = entry_keys(ref), entry_keys(filtered)
            veto[g][str(n)] = dict(common=len(left & right), only_reference=len(left - right),
                                   only_filtered=len(right - left))
    return rows, veto


def evaluate():
    cases, books = load_cases()
    draws = bootstrap_draws(books)
    screens = {g: {'original_reserve': screen(cases, draws, g, PRIMARY),
                   'including_ten_extensions': screen(cases, draws, g, SIZES)} for g in GROUPS}
    source, changes = attribution(books)
    output = dict(periods=dict(start=str(START), test=str(CUT), end_exclusive=str(END)),
                  definitions=dict(original_reserve=list(PRIMARY), extended=60, cost_bps_per_fill=5,
                      bootstrap='20000 paired circular draws of four three-month blocks from the 12 comparison months'),
                  results={g: {str(n): {v: {k: cases[g, n, v][k] for k in
                           ('full', 'test', 'half_years', 'volume', 'ledger_sha256', 'directory', 'test_cash_cost_stress')}
                           for v in VARIANTS} for n in SIZES} for g in GROUPS},
                  screens=screens, baseline_50_vs_smaller_test=source, turnover_veto_test_entry_changes=changes,
                  verification_sha256=digest(OUT / 'verification.json'))
    save_json(OUT / 'summary.json', output)
    return output


if __name__ == '__main__':
    evaluate()
