"""Funded clock-profile development and sealed prospective-market evaluations."""
import argparse
from contextlib import ExitStack
import logging
from tempfile import mkdtemp
from unittest.mock import patch
import numpy as np
import pandas as pd

from locations import *
from wallet4 import (archived, engine_hashes, rulefile, CapacityReplay, DetailReplay, CallbackGuard, Arguments,
                     RunMode, setup_optimize_configuration, pinned_exchange, replay_pool, PoolMinutes,
                     MappedMinutes, auxiliary_benchmark, indexed_trade_state, observed_capacity, hourly_equity,
                     period_metrics, sleeve)

ENTRY_PLAN = HERE/'entry_plan.json'
ENTRY_LOCK = RESULTS/'entry_lock.json'
ENTRY_RULE = SOURCE.with_name('short_rotation_entry_rule.json')


def signature():
    dependencies = [ENTRY_PLAN, HERE/'entry_wallet.py', HERE/'entry_campaign.py', HERE/'ClockRotationResearch.py',
                    HERE/'ClockRotationPortfolio.py', SOURCE.with_name('short_rotation_entry_clock.py'), RESULTS/'selection.json',rulefile()]
    return {**engine_hashes(), **{f.name: digest(f) for f in dependencies}}


def receipt(stage, pool, name, bps):
    return RESULTS/'clock_cases'/f'{stage}_{pool}_{name}_{bps}bp.json'


def setup(stage, pool, name, bps):
    profiles = read_json(ENTRY_PLAN)['profiles']
    control = name in ('quality', 'v2')
    if not control and name not in profiles:
        raise ValueError('Unknown entry profile')
    if stage == 'develop':
        if pool not in ('fixed50','daily30') or bps!=5:
            raise ValueError('Invalid development cohort')
    elif stage == 'past':
        if pool not in ('early','prior') or bps!=5 or (not control and name not in read_json(RESULTS/'entry_shortlist.json')['shortlist']):
            raise ValueError('Invalid historical cohort')
    elif not control:
        lock = read_json(ENTRY_LOCK)
        if name != lock['name'] or signature()!=lock['engine'] or read_json(ENTRY_RULE)!=lock['rule']:
            raise ValueError('Evaluation profile must match development seal')
    mapped = None
    portfolio = pool == 'four'
    if stage == 'past':
        record = read_json(RESEARCH/f'standalone_short/results/cases/{pool}_fixed50_quality_published.json')
        source = WORK.parent/'standalone_short'/record['directory']
        if digest(source/'trades.parquet')!=record['ledger_sha256']:
            raise ValueError('Historical source changed')
        mapped = PRIOR if pool=='prior' else EARLY
    elif portfolio:
        source = WORK.parent/'ranking/runs/original_four_v2_comparison'
    else:
        ext = pool.startswith('outside_')
        fresh = pool.startswith('fresh_')
        mapped = FRESH if fresh else HOLD if ext else None
        source = archived('fixed50' if fresh else pool, 'v2' if name=='v2' else 'quality')
    cfg = read_json(source/'config.json')
    if not control:
        cfg.update(strategy='ClockRotationPortfolio' if portfolio else 'ClockRotationResearch', strategy_path=str(HERE))
        if stage in ('develop','past'):
            cfg['research_rotation_entry'] = profiles[name]
    if pool.startswith('fresh_'):
        manifest=read_json(RESULTS/'fresh_data.json')
        if digest(FRESH/'markets.json')!=manifest['markets'] or digest(RESULTS/'fresh_members.json')!=manifest['membership_sha256']:
            raise ValueError('Fresh market inputs changed')
        cfg['exchange']['pair_whitelist']=read_json(RESULTS/'fresh_members.json')['pools'][pool]
        cfg['datadir']=str(FRESH/'data')
    if stage=='past':
        a,b=(pd.to_datetime(s,format='%Y%m%d',utc=True) for s in cfg['timerange'].split('-'))
    else:
        a,b=map(utc,PLAN['primary'])
        if stage=='develop': b=utc(PLAN['cut'])
        if pool.startswith('outside_'): b=utc('2026-08-01')
    return cfg,mapped,a,b


def run(stage,pool,name,bps):
    cfg,mapped,a,b=setup(stage,pool,name,bps)
    report=receipt(stage,pool,name,bps)
    seal=signature()
    if pool.startswith('fresh_'):
        seal['fresh_data']=digest(RESULTS/'fresh_data.json')
    if report.exists():
        old=read_json(report)
        if old['engine']==seal and digest(PROJECT/old['directory']/'trades.parquet')==old['trades_sha256']:
            return old
        raise ValueError('Named run already exists with different inputs')
    pairs=cfg['exchange']['pair_whitelist']
    runs=CACHE/'runs'
    runs.mkdir(parents=True,exist_ok=True)
    folder=Path(mkdtemp(prefix=report.stem+'_',dir=runs))
    cfg.update(timerange=f'{int(a.timestamp())}-{int(b.timestamp())-1}',research_output=str(folder),
               research_rotation_audit_path=str(folder/'rotation.jsonl'),dry_run=True,export='none')
    save_json(folder/'config.json',cfg)
    args=Arguments(['backtesting','-c',str(folder/'config.json'),'--datadir',cfg['datadir'],'--cache','none','--no-color']).get_parsed_arg()
    config=setup_optimize_configuration(args,RunMode.BACKTEST)
    tape=MappedMinutes(mapped/'minutes') if mapped else PoolMinutes()
    with ExitStack() as stack:
        guard=CallbackGuard(logging.WARNING)
        logging.getLogger().addHandler(guard)
        stack.callback(logging.getLogger().removeHandler,guard)
        if mapped and stage!='past':
            stack.enter_context(patch.object(replay_pool,'WORK',mapped))
        ex=pinned_exchange(config) if pool=='four' else replay_pool.exchange_for(config)
        engine=(CapacityReplay if bps else DetailReplay)(config,exchange=ex)
        stack.callback(engine.cleanup)
        bot=engine.strategylist[0]
        bot.minutes=tape
        if bps:
            engine.install(bot,tape,quality=name!='v2',extra_bps=bps)
        if engine.pairlists.whitelist!=pairs:
            raise ValueError('Native universe drift')
        market,span=engine.load_bt_data()
        with auxiliary_benchmark(pairs),indexed_trade_state():
            engine.backtest_one_strategy(bot,market,span)
        native=engine.all_bt_content[cfg['strategy']]
        trades=native['results']
        if not trades.empty:
            ordered=trades.sort_values(['open_date','close_date'],kind='stable')
            if ordered.is_open.any() or not all(ordered[k].eq(.0008+bps/1e4).all() for k in ('fee_open','fee_close')):
                raise ValueError('Open inventory or native fee mismatch')
            if pool!='four':
                if not ordered.is_short.all() or (ordered.open_date.iloc[1:].to_numpy()<ordered.close_date.iloc[:-1].to_numpy()).any():
                    raise ValueError('Independent short slot exceeded')
                if name!='v2' and not ordered.enter_tag.str.startswith('quality_rotation').all():
                    raise ValueError('Entry routed to another sleeve')
                if cfg.get('turnover_schedule'):
                    ranks=pd.read_parquet(cfg['turnover_schedule'])
                    if not all(ranks.at[t.open_date.floor('D'),t.pair]<=cfg['turnover_top_n'] for t in trades.itertuples()):
                        raise ValueError('Out-of-pool trade')
            else:
                groups=ordered.enter_tag.map(sleeve)
                for group,legs in ordered.groupby(groups.str.replace(r'^H04.*','H04',regex=True)):
                    flow=pd.concat([pd.Series(1,index=legs.open_date),pd.Series(-1,index=legs.close_date)]).groupby(level=0).sum().cumsum()
                    if flow.max()>(2 if group.startswith('Pullback') else 1) or flow.min()<0:
                        raise ValueError(f'Too many simultaneous positions for {group}')
        capacity=observed_capacity(trades,tape)
        if bps and (capacity['zero_volume'] or capacity['highest_nonzero_pct']>5.000001):
            raise ValueError('Execution volume limit exceeded')
        curve,error=hourly_equity(trades,a,b,3000.,Path(cfg['datadir'])/'futures')
        balance=float(native['final_balance'])
        if not np.isclose(curve.iloc[-1],balance,rtol=1e-8,atol=.02) or not np.isclose(3000+trades.profit_abs.sum(),balance,rtol=1e-8,atol=.02):
            raise ValueError('Independent and native wallets differ')
        def periods(freq):
            bounds=pd.date_range(a,b,freq=freq).union(pd.DatetimeIndex([b]))
            return [period_metrics(trades,curve,i,j) for i,j in zip(bounds,bounds[1:])]
        trades.to_parquet(folder/'trades.parquet',index=False)
        curve.rename('equity').to_frame().to_parquet(folder/'hourly_equity.parquet')
        record=dict(stage=stage,pool=pool,policy=name,extra_bps=bps,full=period_metrics(trades,curve,a,b),years=periods('12MS'),
                    halves=periods('6MS'),months=periods('MS'),capacity=capacity,engine=seal,trades_sha256=digest(folder/'trades.parquet'),
                    directory=folder.relative_to(PROJECT).as_posix(),reconciliation=error,extra_events=dict(engine.stats) if bps else {},
                    max_delay=engine.max_delay if bps else 0)
        save_json(report,record)
        print(report.stem,record['full'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['develop','past','evaluation'])
    cli.add_argument('pool')
    cli.add_argument('name')
    cli.add_argument('bps',type=int,choices=[0,5,10])
    a=cli.parse_args()
    run(a.stage,a.pool,a.name,a.bps)
