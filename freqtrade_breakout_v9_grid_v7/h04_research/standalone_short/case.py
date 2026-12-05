"""Replay one funded short wallet through the native 1m Freqtrade engine."""
import argparse
from copy import deepcopy
from datetime import timedelta
import logging
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd

from common import ALL, BASE, CANDLES, EARLY, HERE, MappedMinutes, POOL, POOL_DATA, PROJECT, PROTOCOL, REFERENCE, RESULTS, STRATEGY, WORK, digest, read_json, save_json, utc
from accounting import account,metrics
from inputs import PoolMinutes
from native_pool import auxiliary_benchmark
from replay_pool import exchange_for
from run import Arguments, CallbackGuard, DetailReplay, RunMode, indexed_trade_state, setup_optimize_configuration
from pool_evaluation import volume

DATES=dict(dev1=PROTOCOL['development_1'],dev2=PROTOCOL['development_2'],main=PROTOCOL['main_history'],
           early=PROTOCOL['external_time'],smoke=['2023-12-01','2024-01-01'])


def pool_inputs(stage,pool):
    count=int(pool.removeprefix('daily').removeprefix('fixed'))
    if stage=='early':
        record=read_json(RESULTS/'early_inputs.json')
        all_pairs=record['pairs']
        data_dir=EARLY/'data'
        ranks=EARLY/'ranks.parquet'
        if pool=='fixed50':
            return all_pairs,None,data_dir
        if pool=='daily30':
            return all_pairs,ranks,data_dir
        raise ValueError('Unknown external-time pool')
    data_dir=WORK/'windows'/stage if stage in ('dev1','dev2','smoke') else CANDLES.parent
    if pool.startswith('fixed'):
        fixed=read_json(POOL/'turnover'/'results'/'reserve_fixed_membership.json')
        return fixed['pairs_by_size'][str(count)],None,data_dir
    if not pool.startswith('daily'):
        raise ValueError('Unknown reserve')
    pairs=REFERENCE if count<=50 else ALL
    return pairs,POOL_DATA/f'reserve_{len(pairs)}_daily_ranks.parquet',data_dir


def receipt(stage,pool,setup,exit_rule):
    return RESULTS/'cases'/f'{stage}_{pool}_{setup}_{exit_rule}.json'


def native(stage,pool,setup,exit_rule):
    trial=dict(setup=setup,exit=exit_rule)
    control=setup=='quality'
    start,end=map(utc,DATES[stage])
    pairs,ranks,data_dir=pool_inputs(stage,pool)
    target=receipt(stage,pool,setup,exit_rule)
    spec=dict(stage=stage,pool=pool,trial=trial,source=digest(STRATEGY) if not control else digest(POOL/'turnover'/'TurnoverRotationResearch.py'),
              protocol=digest(HERE/'protocol.json'),ranks=digest(ranks) if ranks else None,pairs=pairs,
              input_end_exclusive=str(end),engine=digest(Path(__file__)))
    if target.exists():
        old=read_json(target)
        ledger=WORK/old['directory']/'trades.parquet'
        if old['specification']==spec and ledger.exists() and digest(ledger)==old['ledger_sha256']:
            return old
    parent=WORK/'runs'
    parent.mkdir(parents=True,exist_ok=True)
    folder=Path(mkdtemp(prefix=f'{stage}_{pool}_{setup}_{exit_rule}_',dir=parent))
    config=deepcopy(BASE)
    strategy='TurnoverRotationResearch' if control else 'ConfirmedWeaknessShort'
    config.update(strategy=strategy,strategy_path=str(POOL/'turnover' if control else STRATEGY.parent),
                  user_data_dir=str(PROJECT/'user_data'),datadir=str(data_dir),research_output=str(folder),
                  research_rotation_audit_path=str(folder/'rotation.jsonl'),dry_run=True,export='none',
                  timerange=start.strftime('%Y%m%d')+'-'+end.strftime('%Y%m%d'))
    config['exchange']['pair_whitelist']=pairs
    config.pop('api_server',None)
    if control:
        config['rotation_pool_variant']='original'
        if ranks:
            config.update(turnover_schedule=str(ranks),turnover_top_n=int(pool[5:]))
    else:
        config.update(max_open_trades=1)
        if stage in ('dev1','dev2','smoke'):
            config['short_research_trial']=trial
        elif read_json(STRATEGY.with_name('confirmed_short_rule.json'))!=trial:
            raise ValueError('Only the frozen deployment rule may enter evaluation')
        if ranks:
            config.update(short_rank_file=str(ranks),short_pool_size=int(pool[5:]))
    path=folder/'config.json'
    save_json(path,config)
    args=Arguments(['backtesting','-c',str(path),'--datadir',str(data_dir),'--cache','none','--no-color']).get_parsed_arg()
    runtime=setup_optimize_configuration(args,RunMode.BACKTEST)
    guard=CallbackGuard(logging.WARNING)
    logging.getLogger().addHandler(guard)
    engine=DetailReplay(runtime,exchange=exchange_for(runtime))
    minutes=MappedMinutes(EARLY/'minutes') if stage=='early' else PoolMinutes()
    try:
        if set(engine.pairlists.whitelist)!=set(pairs):
            raise ValueError('Native whitelist differs')
        strat=engine.strategylist[0]
        strat.minutes=minutes
        history,span=engine.load_bt_data()
        with auxiliary_benchmark(pairs),indexed_trade_state():
            engine.backtest_one_strategy(strat,history,span)
        content=engine.all_bt_content[strategy]
        trades=content['results']
        final=float(content['final_balance'])
    finally:
        engine.cleanup()
        logging.getLogger().removeHandler(guard)
    if len(trades) and (not trades.is_short.all() or not set(trades.pair)<=set(pairs)):
        raise ValueError('Unexpected instrument or side')
    if ranks and len(trades):
        rank=pd.read_parquet(ranks)
        if any(not rank.at[t.open_date.floor('D'),t.pair]<=int(pool[5:]) for t in trades.itertuples()):
            raise ValueError('Entry outside the prior-day quote turnover pool')
    trades.to_parquet(folder/'trades.parquet',index=False)
    sha=digest(folder/'trades.parquet')
    save_json(folder/'summary.json',dict(initial=3000.,final=final,trades=len(trades),trades_sha256=sha))
    records,nav,cash=account(folder,data_dir,start,end,control)
    nav.rename('equity').to_frame().to_parquet(folder/'hourly_equity.parquet')
    output=dict(specification=spec,directory=folder.relative_to(WORK).as_posix(),ledger_sha256=sha,
                metrics=metrics(records,nav,cash,start,end),
                volume=volume(records,minutes) if len(trades) else dict(minutes=0,above10=0,above100=0))
    save_json(target,output)
    print(stage,pool,setup,exit_rule,len(trades),flush=True)
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=DATES)
    parser.add_argument('pool')
    parser.add_argument('setup')
    parser.add_argument('exit_rule')
    a=parser.parse_args()
    native(a.stage,a.pool,a.setup,a.exit_rule)
