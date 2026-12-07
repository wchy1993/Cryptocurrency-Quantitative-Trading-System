"""Reconcile native ledgers, mark minute drawdown and package the standalone comparison."""
import json
import shutil

import numpy as np
import pandas as pd

from wallet import HERE, RESULTS, WORK, PROJECT, digest, read_json
from inputs import PoolMinutes
from portfolio_minute import portfolio_minute_risk
from quiet import QuietClock


def pairs_bootstrap(candidate, base):
    x = np.log1p(np.array([m['return_pct'] for m in candidate['months']])/100)
    y = np.log1p(np.array([m['return_pct'] for m in base['months']])/100)
    d = x-y
    rng = np.random.default_rng(20261208)
    first = rng.integers(0,len(d), (10000, (len(d)+2)//3))
    sample = d[(first[:,:,None]+np.arange(3)) % len(d)].reshape(len(first),-1)[:,:len(d)]
    return dict(months_beating=int((d>0).sum()), matched_months=len(d),
                annual_relative_pct=100*np.expm1(12*d.mean()),
                paired_annual_relative_95pct=list(100*np.expm1(12*np.quantile(sample.mean(axis=1),[.025,.975]))))


def audit(book, name, tape, clock, calendar):
    folder = PROJECT/book['directory']
    runtime = read_json(folder/'config.json')
    model = name.split('_')[0]
    classes = {'old':('RecoveryOnly','IdleEntryOld','DelayedOld'),
               'basis':('BasisOnly','IdleEntryBasis','DelayedBasis'),
               'dual':('DualOnly','IdleEntryDual','DelayedDual')}
    expected = classes.get(model,('ProtectedContinuation','IdleEntryProtected',None))[
        1 if name.endswith('entryidle') else 2 if name.endswith('delay60') else 0]
    if runtime['strategy'] != expected or len(runtime['exchange']['pair_whitelist']) != 50:
        raise ValueError(f'Incorrect entry point or universe for {name}')
    if digest(folder/'trades.parquet') != book['trades_sha256']:
        raise ValueError(f'Ledger digest mismatch: {name}')
    df = pd.read_parquet(folder/'trades.parquet').sort_values(['open_date','close_date']).reset_index(drop=True)
    n = len(df)
    if df.is_open.any() or not df.enter_tag.str.startswith('recovery_').all() or not (df.close_date>=df.open_date).all():
        raise ValueError('Invalid fourth-slot positions')
    if (df.open_date.iloc[1:].to_numpy() < df.close_date.iloc[:-1].to_numpy()).any():
        raise ValueError('Overlapping positions within a fourth-slot account')
    fee = .0008 + book['extra_bps']/10000
    if not np.allclose(df[['fee_open','fee_close']], fee):
        raise ValueError('Inconsistent bilateral cost')
    if book['extra_bps'] and (book['capacity']['zero_volume'] or book['capacity']['highest_nonzero_pct']>5.000001):
        raise ValueError('Participation above contract')
    pnl = df.profit_abs
    first = df.open_timestamp.to_numpy() // 1000
    last = df.close_timestamp.to_numpy() // 1000
    at_quiet = clock.allowed(first)
    if name.endswith(('_quiet','_entryidle')) and not at_quiet.all():
        raise ValueError('A trade was admitted using a future primary event')
    times = np.arange(int(pd.Timestamp(book['full']['start']).timestamp()), int(pd.Timestamp(book['full']['end_exclusive']).timestamp()), 60)
    primary_exposed = clock.positions_before(times) > 0
    cumulative = np.r_[0, np.cumsum(primary_exposed)]
    overlap = cumulative[(last-times[0])//60] - cumulative[(first-times[0])//60]
    held = (last - first)//60
    maxdd = portfolio_minute_risk(book, tape)
    exp = pnl / (3000.+pnl.cumsum().shift(fill_value=0.))
    profit, loss = pnl[pnl>0], -pnl[pnl<0]
    months = book['months']
    event_times = pd.DatetimeIndex(calendar.index[calendar.entries>0]).as_unit('s').asi8
    out = dict(**book['full'], min_dd=maxdd['drawdown_pct'], dd_info=maxdd, trades_per_month=n/len(months),
               win_u=profit.mean(), loss_u=loss.mean(), payoff=profit.mean()/loss.mean(), net_per_trade=pnl.mean(),
               exp_equity_bps=10000*exp.mean(), profitable_months=sum(m['return_pct']>0 for m in months),
               active_months=sum(m['trades']>0 for m in months), exposure_hours=held.sum()/60.,
               mean_hold_hours=held.mean()/60., net_per_held_hour=pnl.sum()/(held.sum()/60.),
               trades_at_quiet=int(at_quiet.sum()), pnl_at_quiet_opens=float(pnl[at_quiet].sum()),
               simultaneous_primary_entries=int(np.isin(first,event_times).sum()),
               overlapped_min=int(overlap.sum()), overlapped_open_minutes_pct=100*overlap.sum()/max(1,held.sum()),
               longs=int((~df.is_short).sum()), shorts=int(df.is_short.sum()), years=book['years'],
               months=months, exit_reasons=df.exit_reason.value_counts().to_dict(), max_delay_minutes=book['max_delay'],
               capacity=book['capacity'], extra_events=book['extra_events'], ledger_sha256=book['trades_sha256'])
    by_pair = df.groupby('pair').profit_abs.sum().sort_values(ascending=False)
    exits = df.groupby('exit_reason').profit_abs
    out['exit_net_u'] = exits.sum().to_dict()
    out['exit_win_pct'] = exits.apply(lambda x:float(100*(x>0).mean())).to_dict()
    out['concentration'] = dict(traded_pairs=len(by_pair), profitable_pairs=int((by_pair>0).sum()),
                                top_pair=by_pair.index[0], top_pair_profit=by_pair.iloc[0],
                                ledger_profit_ex_top1=by_pair.iloc[1:].sum(),
                                ledger_profit_ex_top3=by_pair.iloc[3:].sum())
    out['holdout_frequency'] = book['years'][-1]['trades']/11
    target = RESULTS/'wallets'/name
    target.mkdir(exist_ok=True,parents=True)
    setup = dict(strategy_class=runtime['strategy'], start_utc=out['start'], end_exclusive_utc=out['end_exclusive'],
                 timeframe=runtime['timeframe'], detail_timeframe=runtime['timeframe_detail'], capital_usdt=3000.,
                 realized_cost_per_side=fee, market_minutes_volume_limit_pct=5 if book['extra_bps'] else None,
                 single_position=True, risk_fraction=runtime['recovery_risk'], pairs=runtime['exchange']['pair_whitelist'],
                 source_native_config_sha256=digest(folder/'config.json'))
    out['strategy_class'] = setup['strategy_class']
    (target/'execution.json').write_text(json.dumps(setup,indent=2)+'\n',encoding='utf8')
    for file in ('trades.parquet', 'hourly_equity.parquet'):
        shutil.copyfile(folder/file,target/file)
    if name.startswith('dual_'):
        decisions = pd.read_json(folder/'recovery_decisions.jsonl', lines=True, convert_dates=False)
        plans = decisions.drop_duplicates(['timestamp','pair']).set_index(['timestamp','pair']).signal_tier
        decision_second = first-60 if name.endswith('delay60') else first
        origins = plans.reindex(pd.MultiIndex.from_arrays([decision_second, df.pair])).to_numpy()
        if pd.isna(origins).any():
            raise ValueError('Mixed signal provenance missing')
        df['signal_tier'] = origins
        out['by_signal'] = {str(k):{'trades':len(g),'net':g.profit_abs.sum()} for k,g in df.groupby('signal_tier')}
    columns = ['pair','open_date','close_date','is_short','amount','open_rate','close_rate','profit_abs','funding_fees','exit_reason']
    if 'signal_tier' in df:
        columns += ['signal_tier']
    df[columns].assign(quiet_at_entry=at_quiet,primary_overlap_minutes=overlap).to_csv(target/'trades.csv',index=False,encoding='utf-8-sig')
    return out


def main():
    calendar = pd.read_parquet(WORK/'quiet_5bp.parquet')
    clock = QuietClock(calendar)
    primary = read_json(RESULTS/'primary_5bp_20261201.json')
    folder = PROJECT/primary['directory']
    if digest(folder/'trades.parquet') != primary['trades_sha256']:
        raise ValueError('Priority tape provenance mismatch')
    dest = RESULTS/'wallets/primary_shadow'
    dest.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(folder/'trades.parquet',dest/'trades.parquet')
    shutil.copyfile(WORK/'quiet_5bp.parquet',dest/'events.parquet')
    grid = pd.date_range('2024-01-01','2026-12-01',freq='h',inclusive='left',tz='UTC')
    data = dict(quiet_fraction=float(clock.allowed(grid.as_unit('s').asi8).mean()), primary_trades=primary['full']['trades'],
                wallets={}, paired={}, provenance={})
    tape = PoolMinutes()
    for path in sorted(RESULTS.glob('*_20261201*.json')):
        if path.name.startswith('primary'):
            continue
        book = read_json(path)
        name = path.stem.replace('_20261201','')
        data['wallets'][name] = audit(book,name,tape,clock,calendar)
        data['provenance'][name] = digest(path)
    for name in data['wallets']:
        if name.startswith('old') or name.endswith('delay60'):
            continue
        key = name[name.index('bp')-1:]
        if name.startswith('protect'):
            key = name.split('_',2)[2]
        base = data['wallets']['old_'+key]
        data['paired'][name] = pairs_bootstrap(data['wallets'][name],base)
    def clean(val):
        if isinstance(val,np.generic):
            return val.item()
        raise TypeError(type(val).__name__)
    (RESULTS/'comparison.json').write_text(json.dumps(data,indent=2,default=clean,allow_nan=False)+'\n',encoding='utf8')
    for n,v in data['wallets'].items():
        print(n,*(round(v[k],3) for k in ('end_equity','return_pct','min_dd','trades','win_rate_pct','payoff','net_per_trade')),
              [round(x['return_pct'],2) for x in v['years']])


if __name__ == '__main__':
    main()
