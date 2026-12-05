"""Audit actual short-rotation fills in the unchanged shared wallet and both probes."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from compare import volume_participation
from prepare import STORE, digest, read_json, save_json

BASELINE = STORE / 'runs' / 'baseline'
RUNS = STORE / 'rotation_audit' / 'runs'
OUT = HERE / 'results'
BEGIN = pd.Timestamp('2023-12-01', tz='UTC')
END = pd.Timestamp('2026-12-01', tz='UTC')
RELEASE_TEST = pd.Timestamp('2026-11-15', tz='UTC')


def load_trades(folder):
    summary = read_json(folder / 'summary.json')
    sha = digest(folder / 'trades.parquet')
    if sha != summary['trades_sha256']:
        raise ValueError(f'Invalid native ledger at {folder}')
    if folder == BASELINE:
        frozen = read_json(HERE.parent / 'results' / 'baseline.json')['snapshot']
        if (sha != frozen['files']['trades.parquet'] or
                digest(folder / 'config.json') != frozen['files']['config.json'] or
                digest(STORE / 'shared_inputs.json') != frozen['shared_inputs']):
            raise ValueError('The original release control drifted')

    all_trades = pd.read_parquet(folder / 'trades.parquet')
    trades = all_trades[all_trades.enter_tag.str.startswith('quality_rotation')].copy()
    if not (trades.is_short.all() and trades.fee_open.eq(.0008).all() and trades.fee_close.eq(.0008).all()):
        raise ValueError('Unexpected rotation direction or fee')
    journal = pd.read_json(folder / 'rotation_fills.jsonl', lines=True)
    entries = journal[journal.side.eq('sell')].copy()
    entries['open_date'] = pd.to_datetime(entries['time'], utc=True)
    trades = trades.merge(entries[['open_date', 'pair', 'stop_loss', 'price', 'amount']].rename(
        columns={'stop_loss': 'first_stop', 'amount': 'entry_qty'}), on=['open_date', 'pair'],
        validate='one_to_one', how='left').sort_values('close_date').reset_index(drop=True)
    if len(trades) != len(entries) or trades.first_stop.isna().any():
        raise ValueError('The filled initial stop could not be matched')
    for t in trades.itertuples():
        if len(t.orders) != 2 or sum(bool(o['ft_is_entry']) for o in t.orders) != 1:
            raise ValueError('The initial-risk denominator needs a different treatment for multiple entries')
        receipts = t.funding_fees
        for o in t.orders:
            gross = o['safe_price'] * o['amount']
            receipts += gross * ((1 - t.fee_open) if o['ft_is_entry'] else (-1 - t.fee_close))
        if not np.isclose(receipts, t.profit_abs, rtol=1e-8, atol=0.012):
            raise ValueError('Order fees/funding do not reproduce the native PnL')
    np.testing.assert_allclose(trades.entry_qty, trades.amount, rtol=1e-9)
    # Freqtrade can round the aggregated trade open_rate to the contract's
    # current tick even when an older historical order filled at finer precision.
    # Match the fill callback to the order that generated the native cash flow.
    executed = [next(o['safe_price'] for o in orders if o['ft_is_entry']) for orders in trades.orders]
    np.testing.assert_allclose(trades.price, executed, rtol=1e-9)
    if not trades.first_stop.gt(trades.price).all():
        raise ValueError('Short initial stop must exceed entry')
    trades['risk_usdt'] = trades.entry_qty * (
        trades.first_stop - trades.price + trades.price * trades.fee_open + trades.first_stop * trades.fee_close)
    trades['R'] = trades.profit_abs / trades.risk_usdt
    trades['notional_turnover'] = [
        sum(o['safe_price'] * o['amount'] for o in orders) for orders in trades.orders]
    trades['score'] = trades.enter_tag.str.removeprefix('quality_rotation_q').astype(float)
    if not np.isfinite(trades[['R', 'score', 'notional_turnover']]).all().all():
        raise ValueError('Nonfinite economic observation')
    return trades


def metrics(trades):
    if trades.empty:
        return dict(trades=0, wins=0, cash_pnl=0., sum_R=0., mean_R=None, hit_pct=None)
    r = trades.R
    gains, losses = r[r > 0].sum(), -r[r < 0].sum()
    cash = trades.profit_abs
    return dict(trades=len(trades), wins=int((cash > 0).sum()), hit_pct=float(100 * (cash > 0).mean()),
                cash_pnl=float(cash.sum()), sum_R=float(r.sum()), mean_R=float(r.mean()), median_R=float(r.median()),
                mean_win_R=float(r[r > 0].mean()) if gains else None,
                mean_loss_R=float(r[r < 0].mean()) if losses else None, pf_R=float(gains / losses) if losses else None,
                pf_cash=float(cash[cash > 0].sum() / -cash[cash < 0].sum()) if (cash < 0).any() else None,
                contracts=int(trades.pair.nunique()))


def monthly(trades):
    index = pd.date_range(BEGIN, END, freq='MS', inclusive='left')
    g = trades.set_index('close_date').resample('MS')
    return pd.DataFrame({'R': g.R.sum(), 'trades': g.R.count(), 'wins': g.R.apply(lambda x: int((x > 0).sum()))}
                        ).reindex(index, fill_value=0)


def block_samples(months):
    # Retain bursts of short signals and their shared market regime.
    size, block = len(months), 3
    random = np.random.default_rng(1205)
    starts = random.integers(0, size, size=(20000, (size + block - 1) // block))
    draws = ((starts[:, :, None] + np.arange(block)) % size).reshape(len(starts), -1)[:, :size]
    sums = months[['R', 'trades', 'wins']].to_numpy()[draws].sum(axis=1)
    return sums[:, 0] / sums[:, 1], 100 * sums[:, 2] / sums[:, 1]


def interval(values):
    return [float(x) for x in np.quantile(values, [0.025, 0.975])]


def capacity_checks(trades):
    # Same entry/exit times, with quantities rescaled to a fixed 30 USDT of
    # initial stop risk. This isolates scale without claiming new executable fills.
    fixed = trades.copy()
    fixed['orders'] = [
        [dict(order, amount=order['amount'] * 30.0 / t.risk_usdt) for order in t.orders]
        for t in trades.itertuples()
    ]
    output = volume_participation({'actual': trades, 'fixed_30_USDT_initial_risk': fixed})
    # The release allows one rotation trade. Verify all fill minutes are distinct
    # before using each trade's maximum participation for the grouping below.
    if output['actual']['filled_market_minutes'] != sum(len(orders) for orders in trades.orders):
        raise ValueError('Overlapping market-minute fills require aggregate participation')
    cache = STORE / 'ranking' / 'minutes' / digest(STORE / 'shared_inputs.json')
    fractions = pd.Series(index=trades.index, dtype=float)
    for pair, group in trades.groupby('pair'):
        stem = pair.replace('/', '_').replace(':', '_')
        times = np.load(cache / stem / 'time.npy', mmap_mode='r')
        candles = np.load(cache / stem / 'ohlcv.npy', mmap_mode='r')
        for row in group.itertuples():
            stamps = [int(o['order_filled_timestamp']) // 60000 * 60 for o in row.orders]
            positions = times.searchsorted(stamps)
            np.testing.assert_array_equal(times[positions], stamps)
            volume = candles[positions, 4]
            if np.any(volume <= 0):
                raise ValueError('A native execution used a zero-volume minute')
            fractions.loc[row.Index] = np.max(np.array([o['amount'] for o in row.orders]) / volume)
    output['trades_with_both_legs_at_most_total_volume'] = metrics(trades[fractions <= 1])
    output['trades_with_a_leg_above_total_volume'] = metrics(trades[fractions > 1])
    return output


def historical(trades):
    months = monthly(trades)
    means, hit = block_samples(months)
    best = trades.nlargest(5, 'R')
    cash_winners = trades.nlargest(5, 'profit_abs')
    coin = trades.groupby('pair').R.sum().idxmax()
    cuts = list(pd.date_range(BEGIN, END, freq='6MS'))
    performance = []
    for start, end in zip(cuts, cuts[1:]):
        g = trades[trades.close_date.between(start, end, inclusive='left')]
        performance.append(dict(start=str(start.date()), end_exclusive=str(end.date()), **metrics(g)))
    stress = {}
    for bps in (0, 5, 10):
        adj = trades.copy()
        adj['profit_abs'] -= adj.notional_turnover * (bps / 10000)
        adj['R'] = adj.profit_abs / adj.risk_usdt
        stress[str(bps)] = metrics(adj)
    btc = pd.read_feather(STORE / 'data' / 'futures' / 'BTC_USDT_USDT-1h-futures.feather', columns=['date','close'])
    closes = btc.set_index(btc.date + pd.Timedelta(hours=1)).close
    before = closes.reindex(trades.open_date).to_numpy() / closes.reindex(
        trades.open_date - pd.Timedelta(days=7)).to_numpy() - 1
    if not np.isfinite(before).all():
        raise ValueError('Missing pre-entry BTC regime')
    dates = trades.close_date.dt.strftime('%Y-%m-%d')
    return dict(full=metrics(trades), half_years=performance, mean_R_ci95=interval(means), hit_pct_ci95=interval(hit),
                profitable_months=int((months.R > 0).sum()), traded_months=int((months.trades > 0).sum()),
                all_months=len(months), months=[dict(month=str(i.date())[:7], sum_R=float(row.R), n=int(row.trades))
                                                for i, row in months.iterrows()],
                top5_R_sum=float(best.R.sum()), top5_R_fraction_of_net=float(best.R.sum()/trades.R.sum()),
                without_top5_R=metrics(trades.drop(best.index)), top5_cash_sum=float(cash_winners.profit_abs.sum()),
                without_top5_cash_usdt=float(trades.drop(cash_winners.index).profit_abs.sum()),
                best_coin_R=coin, without_best_coin=metrics(trades[trades.pair.ne(coin)]),
                net_cash_by_year={str(year):metrics(g) for year,g in trades.groupby(trades.close_date.dt.year)},
                by_exit={str(reason):metrics(g) for reason,g in trades.groupby('exit_reason')},
                median_initial_risk_by_open_year={str(y):float(g.risk_usdt.median()) for y,g in trades.groupby(trades.open_date.dt.year)},
                market_regime_7d={'BTC_down': metrics(trades[before < 0]), 'BTC_flat_or_up': metrics(trades[before >= 0])},
                cost_stress_extra_bps_per_fill=stress,
                carried_account_since_release=metrics(trades[trades.open_date >= RELEASE_TEST]),
                score_vs_R_spearman=float(trades.score.corr(trades.R, method='spearman')),
                range=[str(dates.min()),str(dates.max())])


def after_release(post, all_trades):
    if (post.open_date < RELEASE_TEST).any():
        raise ValueError('Trades precede the release test')
    history = all_trades[all_trades.close_date < RELEASE_TEST].sort_values('close_date')
    length = len(post)
    seq = history.R.rolling(length).sum().dropna() if length else pd.Series(dtype=float)
    return dict(full=metrics(post), rows=[
        dict(open_utc=str(x.open_date),close_utc=str(x.close_date), pair=x.pair, R=float(x.R), cash_pnl=float(x.profit_abs))
        for x in post.itertuples()], overlapping_historical_windows=len(seq),
        historical_windows_as_bad_or_worse=int(seq.le(post.R.sum()).sum()),
        post_window_length_trades=length)


def sensitivity(control, directory):
    comparison = load_trades(directory)
    ca, cb = (read_json(p / 'config.json') for p in [BASELINE, directory])
    for cfg in (ca, cb):
        for key in ('research_output','research_rotation_audit_path','strategy','strategy_path','h04_minute_cache','audit_breadth'):
            cfg.pop(key, None)
    if ca != cb:
        raise ValueError('Reference and probe use differing economic settings')
    cfg = read_json(directory / 'summary.json')['specification']
    if cfg['market_hash'] != digest(STORE/'shared_inputs.json'):
        raise ValueError('Probe uses unverified candles')
    ma, mb = monthly(control), monthly(comparison)
    draws_a, _ = block_samples(ma)
    draws_b, _ = block_samples(mb)
    keys = ['open_date', 'pair']
    matched = control.merge(comparison, on=keys, validate='one_to_one', suffixes=('_a','_b'))
    return dict(breadth=cfg['breadth'], **metrics(comparison), common_entries=len(matched),
                mean_R_delta_vs_control=float(comparison.R.mean()-control.R.mean()),
                paired_delta_ci95=interval(draws_b-draws_a),
                half_year_mean_R=historical(comparison)['half_years'],
                relative_positive_months=int((mb.R > ma.R + 1e-8).sum()))


def plot_monthly(trades):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import font_manager, pyplot as plt

    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ('Microsoft YaHei','Noto Sans CJK SC','PingFang SC') if f in fonts), None)
    if font:
        plt.rcParams.update({'font.family':[font, 'DejaVu Sans'], 'axes.unicode_minus':False})
    series = monthly(trades).R
    fig, (a,b) = plt.subplots(2, 1, sharex=True, figsize=(8.7,5.1), layout='constrained')
    a.bar(series.index, series, width=21, color=np.where(series >= 0, '#08746d', '#a55042'))
    a.axhline(0, color='#697582', linewidth=.8)
    a.set_title('空头质量轮动，每笔统一初始风险' if font else 'Short rotation at equal initial risk')
    a.set_ylabel('月度净 R' if font else 'Monthly net R')
    b.plot(series.index, series.cumsum(), color='#324f73', linewidth=1.8, drawstyle='steps-mid')
    b.set_ylabel('累计净 R' if font else 'Cumulative net R')
    b.set_xlabel('平仓月份（UTC）' if font else 'Month of close (UTC)')
    ticks = series.index[::6].union(series.index[-1:])
    b.set_xticks(ticks, labels=ticks.strftime('%Y-%m'))
    margin = pd.Timedelta(days=17)
    b.set_xlim(series.index[0] - margin, series.index[-1] + margin)
    for ax in (a,b):
        ax.grid(axis='y',alpha=.18)
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/'monthly_R.png',dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scope', choices=['baseline','release','sensitivity','standalone'])
    scope = parser.parse_args().scope
    control = load_trades(BASELINE)
    if scope == 'baseline':
        result = historical(control)
        result['execution_volume'] = capacity_checks(control)
    elif scope == 'release':
        result = after_release(load_trades(RUNS / 'release_65'), control)
    elif scope == 'standalone':
        folder = RUNS / 'standalone_65'
        trades = load_trades(folder)
        native = read_json(folder / 'audit.json')['full']
        if len(trades) != native['trades']:
            raise ValueError('The isolated wallet contains another sleeve')
        expected = read_json(OUT / 'signals.json')['candidates_before_portfolio']['native_65']
        count = 0
        for path in (folder / 'signals').glob('*.feather'):
            s = pd.read_feather(path)
            hours = s.date + pd.Timedelta(hours=1)
            count += int((s.enter_short.eq(1) & hours.between(BEGIN,END,inclusive='left')).sum())
        if count != expected:
            raise ValueError(f'Standalone published {count} entries, expected {expected}')
        result = historical(trades)
        result['account'] = native
        result['published_rotation_signals'] = count
        common = control[['pair', 'open_date']].merge(
            trades[['pair', 'open_date']], on=['pair', 'open_date'], validate='one_to_one')
        result['common_entries_with_shared_account'] = len(common)
        result['execution_volume'] = volume_participation({'standalone': trades})['standalone']
    else:
        result = {case:sensitivity(control, RUNS / case) for case in ('effective_60', 'more_strict')}
    save_json(OUT / (scope + '.json'),result)
    if scope == 'baseline':
        plot_monthly(control)
    print(result.get('full', {case:{k:v for k,v in data.items() if k in ['mean_R','trades','pf_R']}
                              for case,data in result.items() if isinstance(data,dict)}), flush=True)
