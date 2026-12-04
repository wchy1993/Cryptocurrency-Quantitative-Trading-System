"""Compare native wallets, unchanged signal books and time-blocked uncertainty."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from audit import period_metrics
from compare import native_fills, volume_participation
from continuation_rank import CandidateRanking
from prepare import STORE, digest, read_json, save_json

RUNS = STORE / 'ranking' / 'runs'
OUT = HERE / 'results'
P = read_json(HERE / 'protocol.json')


def utc(s):
    return pd.Timestamp(s, tz='UTC')


def month_blocks(months):
    # Resample paired, contiguous two-month blocks. Every draw keeps both
    # accounts' observed growth and wins/trades for the same calendar months.
    n = len(months)
    rng = np.random.default_rng(40407)
    starts = rng.integers(0, n, size=(10000, (n + 1) // 2))
    indices = ((starts[:, :, None] + np.arange(2)) % n).reshape(len(starts), -1)[:, :n]
    matrix = np.array(
        [[r[c] for c in ('log_relative', 'wins_a', 'trades_a', 'wins_b', 'trades_b')] for r in months]
    )
    totals = matrix[indices].sum(axis=1)
    geometric = 100 * np.expm1(totals[:, 0] / n)
    win_gap = 100 * (totals[:, 3] / totals[:, 4] - totals[:, 1] / totals[:, 2])
    log = matrix[:, 0]
    confidence = lambda x: np.quantile(x, [0.025, 0.975]).tolist()
    return dict(
        months=n,
        better_months=int((log > 1e-12).sum()),
        block_months=2,
        draws=len(indices),
        relative_geometric_month_pct=float(100 * np.expm1(log.mean())),
        monthly_relative_ci95=confidence(geometric),
        win_delta_ci95_pp=confidence(win_gap),
        best_month=months[int(np.argmax(log))]['month'],
        relative_growth_ex_best_month_pct=float(100 * np.expm1(log.sum() - log.max())),
    )


def read_run(path):
    native = read_json(path / 'summary.json')
    if digest(path / 'trades.parquet') != native['trades_sha256']:
        raise ValueError('Published ledger changed for ' + path.name)
    return pd.read_parquet(path / 'trades.parquet'), pd.read_parquet(path / 'hourly_equity.parquet').equity


def verify_signals(control, candidate, start, end, solo):
    paths = sorted((control / 'signals').glob('*.feather'))
    counterpart = candidate / 'signals'
    if len(paths) != 50 or {p.name for p in paths} != {p.name for p in counterpart.glob('*.feather')}:
        raise ValueError('Missing signal publication')
    count = 0
    for path in paths:
        frame = pd.read_feather(path)
        pd.testing.assert_frame_equal(frame, pd.read_feather(counterpart / path.name), check_exact=True)
        available = frame.date + pd.Timedelta(hours=1)
        tags = frame.loc[available.between(start, end, inclusive='left'), 'enter_tag'].dropna()
        if solo and not tags.str.startswith('bo_').all():
            raise ValueError('Auxiliary signal published in solo mode')
        count += len(tags)
    return count


def verify_cases(a, b, scope):
    ca, cb = [read_json(path / 'config.json') for path in [a, b]]
    for cfg in (ca, cb):
        for k in (
            'research_output',
            'research_rotation_audit_path',
            'strategy',
            'strategy_path',
            'h04_minute_cache',
            'h04_rank_path',
        ):
            cfg.pop(k, None)
    if ca != cb:
        raise ValueError('Economic configs differ for ' + scope)
    baseline = read_json(a / 'summary.json')
    ranked = read_json(b / 'summary.json')
    if baseline['model_sha256'] is not None or ranked['model_sha256'] != digest(
        OUT / 'continuation_rank.npz'
    ):
        raise ValueError('Wrong control or rank model')
    if ranked['shared_inputs'] != digest(STORE / 'shared_inputs.json'):
        raise ValueError('Unexpected frozen market inputs')
    if 'shared_inputs' in baseline:
        if baseline['shared_inputs'] != ranked['shared_inputs']:
            raise ValueError('Baseline inputs differ from the candidate')
    else:
        frozen = read_json(HERE.parent / 'results' / 'baseline.json')['snapshot']
        if (
            baseline['inputs_sha256'] != digest(STORE / 'inputs.json')
            or baseline['market_sha256'] != digest(STORE / 'binance_contracts.json')
            or ranked['shared_inputs'] != frozen['shared_inputs']
            or baseline['trades_sha256'] != frozen['files']['trades.parquet']
        ):
            raise ValueError('Original portfolio control uses a different snapshot')
    for k, new in [
        ('runner_sha256', 'native_runner_sha256'),
        ('strategy_sha256', 'historical_adapter_sha256'),
    ]:
        if baseline.get(k, baseline.get(new)) != ranked[new]:
            raise ValueError('Native engine or historical adapter drift')
    return verify_signals(a, b, utc(P['begin']), utc(P['reused_end']), scope == 'solo')


def confirm_switches(changes, control, candidate):
    """Re-score actual priority exchanges from one closed feature row per asset."""
    ranking = CandidateRanking(OUT / 'continuation_rank.npz')
    requests = pd.concat(
        [changes[['available', col]].rename(columns={col: 'pair'}) for col in ('native_first', 'challenger')]
    ).drop_duplicates()
    hour = pd.Timedelta(hours=1)
    for pair, group in requests.groupby('pair'):
        stem = pair.replace('/', '_').replace(':', '_')
        book = pd.read_feather(STORE / 'features' / (stem + '.feather')).set_index('date', drop=False)
        for available in group.available:
            ranking.observe(pair, book.loc[[available - hour]])
    scores = []
    for row in changes.itertuples():
        estimates = ranking.forecasts[int(row.available.timestamp())]
        scores.append(estimates[row.challenger] - estimates[row.native_first])
    np.testing.assert_allclose(scores, changes.predicted_gain, rtol=1e-5, atol=2e-6)
    if np.any(np.asarray(scores) < ranking.meta['min_gain']):
        raise ValueError('Single-row inference disagrees on a priority exchange')
    changes['single_row_predicted_gain'] = scores

    # Count a direct replacement only if the two native wallets actually opened
    # the specified continuations at the same time and in the same direction.
    fills = []
    for trades, label in ((control, 'control'), (candidate, 'candidate')):
        structural = trades[trades.enter_tag.str.startswith('bo_rebuild_continuation_')]
        lookup = structural.set_index(['open_date', 'pair'])
        if not lookup.index.is_unique:
            raise ValueError('Ambiguous continuation fill at the same time and contract')
        keys = changes.native_first if label == 'control' else changes.challenger
        rows = lookup.reindex(pd.MultiIndex.from_arrays([changes.available, keys]))
        changes[label + '_return_on_trade_pct'] = 100 * rows.profit_ratio.to_numpy()
        fills.append(pd.Series(rows.enter_tag.array, index=changes.index))
    direct = fills[0].notna() & fills[0].eq(fills[1]).fillna(False)
    changes['both_filled_with_swap'] = direct
    sides = fills[0][direct].str.removeprefix('bo_rebuild_continuation_').value_counts()
    return dict(
        direct_filled_pair_switches=int(direct.sum()),
        direct_by_side=sides.to_dict(),
        single_row_decisions_checked=len(scores),
    )


def metrics(trades, equity, start, end):
    r = period_metrics(trades, equity, start, end)
    h = trades[
        trades.enter_tag.str.startswith('bo_') & trades.close_date.ge(start) & trades.close_date.lt(end)
    ]
    r.update(
        h04_trades=len(h), h04_wins=int(h.profit_abs.gt(0).sum()), h04_net_usdt=float(h.profit_abs.sum())
    )
    return r


def period_pair(a, b, ea, eb, start, end):
    old, new = metrics(a, ea, start, end), metrics(b, eb, start, end)
    return dict(
        baseline=old,
        candidate=new,
        win_delta_pp=new['win_rate_pct'] - old['win_rate_pct'],
        return_delta_pp=new['return_pct'] - old['return_pct'],
        relative_growth_pct=100 * ((1 + new['return_pct'] / 100) / (1 + old['return_pct'] / 100) - 1),
    )


def compare_scope(scope):
    control = RUNS / 'solo_control' if scope == 'solo' else STORE / 'runs' / 'baseline'
    candidate = RUNS / (scope + '_rank')
    signals = verify_cases(control, candidate, scope)
    a, ea = read_run(control)
    b, eb = read_run(candidate)
    starts = list(map(utc, P['boundaries']))
    early = native_fills(a, starts[0])
    if early != native_fills(b, starts[0]):
        raise ValueError('Order history diverged before activation')
    pd.testing.assert_series_equal(ea[ea.index < starts[0]], eb[eb.index < starts[0]], check_exact=True)
    months = []
    limits = pd.date_range(starts[0], utc(P['reused_end']), freq='MS')
    for s, e in zip(limits, limits[1:]):
        aa, bb = [t.loc[t.close_date.ge(s) & t.close_date.lt(e), 'profit_abs'] for t in (a, b)]
        ga, gb = ea.at[e] / ea.at[s], eb.at[e] / eb.at[s]
        months.append(
            dict(
                month=str(s.date())[:7],
                log_relative=float(np.log(gb / ga)),
                baseline_return_pct=100 * (float(ga) - 1),
                candidate_return_pct=100 * (float(gb) - 1),
                wins_a=int(aa.gt(0).sum()),
                trades_a=len(aa),
                wins_b=int(bb.gt(0).sum()),
                trades_b=len(bb),
            )
        )
    cutoff = P['development_end'][:7]
    changes = pd.read_parquet(candidate / 'priority_changes.parquet')
    for trades, key in ((a, 'control_fills'), (b, 'candidate_fills')):
        groups = trades[trades.enter_tag.str.startswith('bo_')].groupby('open_date').pair.agg(list).to_dict()
        changes[key] = [groups.get(stamp, []) for stamp in changes.available]
    checked = confirm_switches(changes, a, b)
    changes.to_parquet(candidate / 'verified_priority_changes.parquet', index=False)
    return dict(
        same_published_signals=signals,
        equal_pre_activation_fills=len(early),
        switch_opportunities=len(changes),
        **checked,
        full=period_pair(a, b, ea, eb, utc(P['begin']), utc(P['reused_end'])),
        rolling=period_pair(a, b, ea, eb, starts[0], starts[-1]),
        development_folds=[period_pair(a, b, ea, eb, s, e) for s, e in zip(starts, starts[1:])],
        reused_2026=period_pair(a, b, ea, eb, starts[-1], utc(P['reused_end'])),
        uncertainty_development=month_blocks([r for r in months if r['month'] < cutoff]),
        uncertainty_reused=month_blocks([r for r in months if r['month'] >= cutoff]),
        volume=volume_participation({'baseline': a, 'candidate': b}),
        monthly=months,
    )


def compare_fresh():
    folders = [RUNS / 'new_control', RUNS / 'new_rank']
    sa, sb = [read_json(x / 'summary.json') for x in folders]
    ca, cb = [read_json(x / 'config.json') for x in folders]
    for c in (ca, cb):
        for k in ('research_output', 'research_rotation_audit_path', 'h04_rank_path'):
            c.pop(k, None)
    if (
        ca != cb
        or sa['shared_inputs'] != sb['shared_inputs']
        or sb['shared_inputs'] != digest(STORE / 'ranking' / 'december' / 'manifest.json')
    ):
        raise ValueError('Fresh inputs differ')
    if sa['model_sha256'] is not None or sb['model_sha256'] != digest(OUT / 'continuation_rank.npz'):
        raise ValueError('Fresh study model drift')
    native = []
    ledgers = []
    for f in folders:
        if digest(f / 'trades.parquet') != read_json(f / 'summary.json')['trades_sha256']:
            raise ValueError('Fresh trade ledger changed')
        native.append(read_json(f / 'audit.json')['full'])
        ledgers.append(pd.read_parquet(f / 'trades.parquet'))
    changes = pd.read_parquet(folders[1] / 'priority_changes.parquet')
    start, end = utc(P['fresh_start']), utc(P['fresh_end_exclusive'])
    published = verify_signals(*folders, start, end, solo=True)
    a, b = (native_fills(ledger, end) for ledger in ledgers)
    if changes.empty and a != b:
        raise ValueError('December fills differ without a priority exchange')
    snapshot = STORE / 'ranking' / 'december'
    manifest = read_json(snapshot / 'manifest.json')
    sources = read_json(snapshot / 'sources.json')
    intervals = read_json(snapshot / 'aggregates_check.json')
    if manifest['sources_sha256'] != digest(snapshot / 'sources.json') or manifest[
        'aggregate_check_sha256'
    ] != digest(snapshot / 'aggregates_check.json'):
        raise ValueError('December market evidence changed')
    return dict(
        baseline=native[0],
        candidate=native[1],
        switch_opportunities=len(changes),
        same_published_signals=published,
        identical_order_fills=(a == b),
        orders_per_account=[len(a), len(b)],
        start=str(start),
        end_exclusive=str(end),
        scope='solo, each from 3000 USDT cash',
        snapshot_sha256=sb['shared_inputs'],
        archive_count=sources['archive_count'],
        rest_candle_responses=sources['rest_candle_responses'],
        funding_responses=sources['funding_responses'],
        fresh_minutes=intervals['pairs'] * sources['minutes_per_contract'],
        verified_hourly_bars=intervals['hourly_bars'],
        verified_quarter_bars=intervals['quarter_bars'],
        verified_historical_prefix_rows=manifest['prefix_rows'],
    )


def solo_figure():
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ('Microsoft YaHei', 'Noto Sans CJK SC', 'PingFang SC') if f in fonts), None)
    if font:
        plt.rcParams['font.family'] = [font, 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
    curves = [
        pd.read_parquet(RUNS / n / 'hourly_equity.parquet').equity.resample('D').last()
        for n in ('solo_control', 'solo_rank')
    ]
    a, b = curves
    fig, (upper, lower) = plt.subplots(
        2, 1, figsize=(9, 6.4), sharex=True, height_ratios=[1.4, 1], layout='constrained'
    )
    for curve, color, label in [
        (a, '#536474', '原 H04' if font else 'Original H04'),
        (b, '#007a75', '候选排序' if font else 'Peer ranking'),
    ]:
        upper.plot(curve.index, curve, color=color, label=label, linewidth=1.55)
    upper.set_yscale('log')
    upper.set_ylabel('账户权益（USDT，对数轴）' if font else 'Equity (USDT, log scale)')
    upper.legend(frameon=False)
    upper.set_title('H04 单策略三年连续账户' if font else 'Three-year standalone H04 accounts')
    lower.plot(a.index, 100 * b / a, color='#007a75', linewidth=1.5)
    lower.axhline(100, color='#52606d', linestyle=':', linewidth=1)
    lower.set_ylabel('基线权益 = 100' if font else 'Baseline equity = 100')
    lower.set_title('候选与基线在同一天的权益比' if font else 'Candidate equity relative to baseline')
    for ax in (upper, lower):
        ax.axvline(utc(P['boundaries'][0]), color='#777777', linestyle='--', linewidth=1)
        ax.axvline(utc(P['development_end']), color='#a56729', linestyle='--', linewidth=1)
        ax.set_xlim(a.index[0], a.index[-1])
        ax.grid(alpha=0.18)
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(OUT / 'solo_equity.png', dpi=155)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scope', choices=['solo', 'four', 'fresh'])
    scope = parser.parse_args().scope
    result = compare_fresh() if scope == 'fresh' else compare_scope(scope)
    save_json(OUT / (scope + '.json'), result)
    if scope == 'solo':
        solo_figure()
    print(json.dumps(result.get('full', result), ensure_ascii=False, indent=2), flush=True)
