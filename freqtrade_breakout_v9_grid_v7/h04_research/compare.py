"""Verify identical historical controls, compare portfolio outcomes and plot equity."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from model import EntryGate
from prepare import END, STORE, TEST_FROM, digest, read_json, save_json

OUT = Path(__file__).resolve().parent/'results'
RUNS = STORE/'runs'


def native_fills(trades, cutoff):
    records = []
    for t in trades[trades.open_date < cutoff].itertuples():
        for o in t.orders:
            if o['order_filled_timestamp'] < cutoff.timestamp()*1000:
                records.append((t.pair,t.open_timestamp,t.enter_tag,o['order_filled_timestamp'],
                                o['ft_order_side'],o['safe_price'],o['amount'],o['cost'],str(o['ft_order_tag'])))
    return sorted(records)


def hourly(directory):
    return pd.read_parquet(directory/'hourly_equity.parquet').equity


def signal_log(control, candidate, gate):
    total = dict(in_scope=0, evaluated=0, missing=0, vetoed=0, native_publications_verified=0)
    events = []
    sources = sorted((control/'rebuild_signals').glob('*.feather'))
    actual_names = {f.name for f in (candidate/'rebuild_signals').glob('*.feather')}
    if len(sources)!=50 or actual_names!={f.name for f in sources}:
        raise ValueError('Incomplete candidate publication for the 50-pair comparison')
    for source in sources:
        a = pd.read_feather(source, columns=['date','family']).set_index('date').family
        b = pd.read_feather(candidate/'rebuild_signals'/source.name, columns=['date','family']).set_index('date').family
        book = pd.read_feather(STORE/'features'/source.name)
        positions, scores = gate.decisions(book)
        times = pd.DatetimeIndex(book.date.iloc[positions])
        visible = times.isin(a.index)
        vetoed = times[visible & (scores < gate.threshold)]
        expected = a.copy()
        expected.loc[vetoed] = 0
        pd.testing.assert_series_equal(expected,b)
        total['in_scope'] += int(visible.sum())
        total['evaluated'] += int((visible & np.isfinite(scores)).sum())
        total['missing'] += int((visible & ~np.isfinite(scores)).sum())
        total['vetoed'] += len(vetoed)
        p = positions[visible]
        for i in p:
            history = book.iloc[max(0,i-127):i+1]
            latest = gate.apply_published(history,history.tail(99)).family.iloc[-1]
            if latest != b.loc[book.date.iloc[i]]:
                raise ValueError('Native short-overlap decision differs from the historical gate')
        total['native_publications_verified'] += len(p)
        symbol = source.stem.removesuffix('_USDT_USDT') + '/USDT:USDT'
        events.append(pd.DataFrame(dict(pair=symbol, open_date=times[visible]+pd.Timedelta(hours=1),
                family=book.family.iloc[p].to_numpy(), model_score=scores[visible], threshold=gate.threshold,
                vetoed=scores[visible]<gate.threshold, complete=np.isfinite(scores[visible]))))
    return total, pd.concat(events,ignore_index=True)


def check_decisions(control, candidate, gate, original, deep):
    total, journal = signal_log(control,candidate,gate)
    for trades,label in ((original,'baseline'),(deep,'deep')):
        executed = trades.loc[trades.enter_tag.str.startswith('bo_'),['pair','open_date','enter_tag','profit_abs']]
        journal = journal.merge(executed.rename(columns={'enter_tag':label+'_tag','profit_abs':label+'_pnl_usdt'}),
                                on=['pair','open_date'],how='left',validate='one_to_one')
    journal.sort_values(['open_date','pair']).to_parquet(candidate/'entry_decisions.parquet',index=False)
    directly_blocked = journal.loc[journal.vetoed & journal.baseline_tag.notna()]
    if directly_blocked.deep_tag.notna().any():
        raise ValueError('A vetoed H04 signal opened a model-side H04 trade')
    total.update(vetoed_baseline_trades=len(directly_blocked),
                 vetoed_baseline_winners=int(directly_blocked.baseline_pnl_usdt.gt(0).sum()),
                 vetoed_baseline_net_usdt=float(directly_blocked.baseline_pnl_usdt.sum()))
    return total


def sleeve_results(trades):
    h04 = trades[trades.enter_tag.str.startswith('bo_') & trades.close_date.ge(TEST_FROM) & trades.close_date.lt(END)]
    return dict(trades=len(h04), wins=int(h04.profit_abs.gt(0).sum()),win_rate_pct=100*float(h04.profit_abs.gt(0).mean()),
                net_usdt=float(h04.profit_abs.sum()))


def volume_participation(books):
    """Compare simulated total fills in each market-minute with the actual tape."""
    markets = read_json(STORE/'binance_contracts.json')
    records = []
    for label,trades in books.items():
        for trade in trades.itertuples():
            if float(markets[trade.pair]['contractSize']) != 1.:
                raise ValueError('Execution-volume diagnostic expects the frozen unit contracts')
            for o in trade.orders:
                records.append((trade.pair,o['order_filled_timestamp']//60000,label,o['amount']))
    amounts = pd.DataFrame(records,columns=['pair','minute','book','amount']).groupby(
        ['pair','minute','book'],as_index=False).amount.sum()
    parts = []
    for pair,group in amounts.groupby('pair'):
        stem = pair.replace('/','_').replace(':','_')
        market = pd.read_feather(STORE/'data'/'futures'/f'{stem}-1m-futures.feather', columns=['date','volume'])
        minute = pd.DatetimeIndex(market.date).as_unit('s').asi8//60
        volume = pd.Series(market.volume.to_numpy(),index=minute).reindex(group.minute).to_numpy()
        if not np.isfinite(volume).all():
            raise ValueError('A simulated fill lacks an actual market minute')
        parts.append(group.assign(market_volume=volume,
                share_pct=100*group.amount.to_numpy()/np.where(volume>0,volume,np.nan)))
    results = {}
    for label,g in pd.concat(parts).groupby('book'):
        results[label] = dict(filled_market_minutes=len(g),zero_volume=int(g.market_volume.eq(0).sum()),
                              above_10pct=int(g.share_pct.gt(10).sum()),above_100pct=int(g.share_pct.gt(100).sum()),
                              max_pct=float(g.share_pct.max()),median_pct=float(g.share_pct.median()))
    return results


def plot_equity(a,b):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ('Microsoft YaHei','PingFang SC','Noto Sans CJK SC') if f in available),None)
    if font:
        plt.rcParams['font.family'] = [font,'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
    fig,axes = plt.subplots(2,1,figsize=(9,6.4),layout='constrained')
    for curve,name,color in [(a,'H04 基线' if font else 'H04 baseline','#646f7a'),
                             (b,'H04 + 时序卷积模型' if font else 'H04 + temporal CNN','#0d7684')]:
        day = curve.resample('D').last().dropna()
        axes[0].plot(day.index,day,color=color,label=name,linewidth=1.3)
        test = curve.loc[TEST_FROM:]
        day = (test/test.iloc[0]*100).resample('D').last().dropna()
        axes[1].plot(day.index,day,color=color,linewidth=1.5)
    if min(a.min(),b.min())>0:
        axes[0].set_yscale('log')
    axes[0].set_xlim(a.index[0],a.index[-1])
    axes[1].set_xlim(TEST_FROM,a.index[-1])
    axes[0].axvline(TEST_FROM,color='#9b602f',linestyle='--',linewidth=1)
    axes[0].set_title('三年连续账户权益' if font else 'Continuous three-year account')
    axes[0].set_ylabel('权益（USDT，对数轴）' if font else 'Equity (USDT, log scale)')
    axes[0].legend(frameon=False)
    axes[1].set_title('2026 年 1 至 11 月样本外对照' if font else 'Held-out period from 1 January 2026')
    axes[1].set_ylabel('期初权益 = 100' if font else 'Opening equity = 100')
    for ax in axes:
        ax.grid(True,alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/'equity.png',dpi=155)
    plt.close(fig)


def compare():
    control, candidate = RUNS/'baseline', RUNS/'deep'
    frozen = read_json(control/'frozen.json')
    for name,sha in frozen['files'].items():
        if digest(control/name)!=sha:
            raise ValueError(f'Frozen control changed: {name}')
    train = read_json(OUT/'training.json')
    if (digest(STORE/'shared_inputs.json')!=frozen['shared_inputs']
            or digest(Path(__file__).with_name('train.py'))!=train['train_code_sha256']
            or digest(Path(__file__).with_name('model.py'))!=train['inference_code_sha256']):
        raise ValueError('Pinned inputs or trained source changed')
    native = [read_json(folder/'summary.json') for folder in (control,candidate)]
    if native[1]['model_sha256'] != train['artifact_sha256'] or digest(OUT/'h04_tcn.npz')!=native[1]['model_sha256']:
        raise ValueError('Compared artifact differs from the calibrated model')
    configs = [read_json(folder/'config.json') for folder in (control,candidate)]
    for c in configs:
        for key in ('research_output','research_rotation_audit_path','h04_deep_model'):
            c.pop(key,None)
    if configs[0]!=configs[1] or train['baseline_sha256']!=digest(control/'frozen.json'):
        raise ValueError('Comparison conditions differ')
    for k in ('inputs_sha256','market_sha256','runner_sha256','strategy_sha256','timerange'):
        if native[0][k]!=native[1][k]:
            raise ValueError(f'Comparison differs on {k}')
    a,b = [pd.read_parquet(f/'trades.parquet') for f in (control,candidate)]
    fills = native_fills(a, TEST_FROM)
    if fills != native_fills(b, TEST_FROM):
        raise ValueError('Pre-activation native fills differ')
    ea,eb = hourly(control),hourly(candidate)
    pd.testing.assert_series_equal(ea[ea.index<TEST_FROM],eb[eb.index<TEST_FROM],check_exact=True)
    reports = [read_json(f/'audit.json') for f in (control,candidate)]
    original,deep = (r['test'] for r in reports)
    if not np.isclose(original['initial_equity'], deep['initial_equity'],rtol=1e-10,atol=.000001):
        raise ValueError('Held-out comparison has different opening equity')
    months = pd.date_range(TEST_FROM, END, freq='MS')
    period = [dict(month=f'{left:%Y-%m}',baseline_pct=float(100*(ea[right]/ea[left]-1)),
                   deep_pct=float(100*(eb[right]/eb[left]-1))) for left,right in zip(months,months[1:])]
    gate = EntryGate(OUT/'h04_tcn.npz')
    comparison = dict(baseline_sha256=train['baseline_sha256'],model_sha256=train['artifact_sha256'],
            equal_pretest_fills=len(fills), decision_counts=check_decisions(control,candidate,gate,a,b),
            simulated_fill_share_of_candle=volume_participation({'baseline':a,'deep':b}),
            baseline=dict(full=reports[0]['full'],test=original,h04_test=sleeve_results(a),years=reports[0]['by_year']),
            deep=dict(full=reports[1]['full'],test=deep,h04_test=sleeve_results(b),years=reports[1]['by_year']),
            test_return_delta_pp=deep['return_pct']-original['return_pct'],
            test_win_delta_pp=deep['win_rate_pct']-original['win_rate_pct'],
            test_drawdown_delta_pp=deep['hourly_drawdown_pct']-original['hourly_drawdown_pct'],
            final_equity_delta_usdt=deep['end_equity']-original['end_equity'],
            relative_final_equity_pct=100*(deep['end_equity']/original['end_equity']-1),
            months_with_higher_return=sum(r['deep_pct']>r['baseline_pct']+1e-9 for r in period), monthly=period)
    save_json(OUT/'comparison.json',comparison)
    plot_equity(ea,eb)
    return comparison


if __name__=='__main__':
    result=compare()
    print(json.dumps({k:v for k,v in result.items() if k not in ('baseline','deep','monthly')},indent=2))
