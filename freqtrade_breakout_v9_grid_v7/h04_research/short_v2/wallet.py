"""Run a funded wallet through the published one-minute Freqtrade replay."""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import logging
from pathlib import Path
from tempfile import mkdtemp
from unittest.mock import patch

import pandas as pd

from paths import BASE,CANDLES,CHOICE,HERE,HOLD,MARKETS,MODEL,PROJECT,RESULTS,RULES,STRATEGY,V1,V1_STRATEGY,WORK,PoolMinutes,MappedMinutes,digest,read_json,save_json,utc
from case import pool_inputs
import accounting
from accounting import account,metrics,observed_capacity
from native_pool import auxiliary_benchmark
import replay_pool
from run import Arguments,CallbackGuard,DetailReplay,RunMode,indexed_trade_state,setup_optimize_configuration

DATES={'dev1':RULES['develop1'],'dev2':RULES['develop2'],'main':RULES['main'],'external':RULES['external']}
CONTROL=V1.parent/'rotation_pools'/'turnover'/'TurnoverRotationResearch.py'


def make_inputs(stage,pool):
    if stage=='external':
        members=read_json(RESULTS/'external_members.json')['baskets'][pool]
        return members,None,HOLD/'data'
    return pool_inputs(stage,pool)


def receipt(stage,pool,scope,profile):
    return RESULTS/'cases'/f'{stage}_{pool}_{scope}_{profile}.json'


def native(stage,pool,scope,profile):
    is_v2=scope not in ('v1','quality')
    control=scope=='quality'
    trial=dict(scope=scope,profile=profile)
    pairs,ranks,data=make_inputs(stage,pool)
    source=STRATEGY if is_v2 else CONTROL if control else V1_STRATEGY
    if is_v2 and stage not in ('dev1','dev2'):
        decision=read_json(RESULTS/'selection.json')
        if (decision['chosen']!=trial or read_json(CHOICE)!=trial or digest(STRATEGY)!=decision['strategy_sha256']
            or digest(MODEL)!=decision['model_sha256'] or digest(HERE/'protocol.json')!=decision['protocol_sha256']
            or digest(Path(__file__))!=decision['wallet_sha256']):
            raise ValueError('Unfrozen evaluation strategy')
    start,end=map(utc,DATES[stage])
    signatures=dict(source=digest(source),parent=digest(V1_STRATEGY),model=digest(MODEL) if is_v2 else None,
                    engine=digest(Path(__file__)),protocol=digest(HERE/'protocol.json'),ranks=digest(ranks) if ranks else None,
                    stage=stage,pool=pool,pairs=pairs,trial=trial,
                    outside_inputs=digest(RESULTS/'external'/'early_inputs.json') if stage=='external' else None)
    key=receipt(stage,pool,scope,profile)
    if key.is_file():
        old=read_json(key)
        ledger=WORK/old['directory']/'trades.parquet'
        if old['signature']==signatures and ledger.is_file() and digest(ledger)==old['ledger_sha256']:
            return old
    (WORK/'runs').mkdir(parents=True,exist_ok=True)
    folder=Path(mkdtemp(prefix=f'{stage}_{pool}_{scope}_{profile}_',dir=WORK/'runs'))
    cfg=deepcopy(BASE)
    cfg.update(strategy=source.stem,strategy_path=str(source.parent),user_data_dir=str(PROJECT/'user_data'),datadir=str(data),
               research_output=str(folder),research_rotation_audit_path=str(folder/'rotation.jsonl'),dry_run=True,export='none',
               timerange=start.strftime('%Y%m%d')+'-'+end.strftime('%Y%m%d'))
    cfg.pop('api_server',None)
    cfg['exchange']['pair_whitelist']=pairs
    if control:
        cfg['rotation_pool_variant']='original'
    else:
        cfg['max_open_trades']=1
        if ranks is not None:
            cfg.update(short_rank_file=str(ranks),short_pool_size=int(pool[5:]))
        if is_v2 and stage in ('dev1','dev2'):
            cfg['short_v2_research']=trial
    path=folder/'config.json'
    save_json(path,cfg)
    parsed=Arguments(['backtesting','-c',str(path),'--datadir',str(data),'--cache','none','--no-color']).get_parsed_arg()
    runtime=setup_optimize_configuration(parsed,RunMode.BACKTEST)
    guard=CallbackGuard(logging.WARNING)
    with ExitStack() as stack:
        logging.getLogger().addHandler(guard)
        stack.callback(logging.getLogger().removeHandler,guard)
        if stage=='external':
            stack.enter_context(patch.object(replay_pool,'WORK',HOLD))
            stack.enter_context(patch.object(accounting,'MARKETS',HOLD/'markets.json'))
        minutes=MappedMinutes(HOLD/'minutes') if stage=='external' else PoolMinutes()
        engine=DetailReplay(runtime,exchange=replay_pool.exchange_for(runtime))
        stack.callback(engine.cleanup)
        if set(engine.pairlists.whitelist)!=set(pairs):
            raise ValueError('Unexpected native whitelist')
        strategy=engine.strategylist[0]
        strategy.minutes=minutes
        history,span=engine.load_bt_data()
        with auxiliary_benchmark(pairs),indexed_trade_state():
            engine.backtest_one_strategy(strategy,history,span)
        content=engine.all_bt_content[source.stem]
        trades=content['results']
        if len(trades) and (not trades.is_short.all() or not set(trades.pair)<=set(pairs)):
            raise ValueError('Unexpected long or contract')
        if ranks is not None:
            rankings=pd.read_parquet(ranks)
            if any(not rankings.at[t.open_date.floor('D'),t.pair]<=int(pool[5:]) for t in trades.itertuples()):
                raise ValueError('Entry outside its prior-day pool')
        trades.to_parquet(folder/'trades.parquet',index=False)
        sha=digest(folder/'trades.parquet')
        save_json(folder/'summary.json',dict(initial=3000.,final=float(content['final_balance']),trades=len(trades),trades_sha256=sha))
        records,nav,cash=account(folder,data,start,end,control)
        nav.rename('equity').to_frame().to_parquet(folder/'hourly_equity.parquet')
        result=dict(signature=signatures,directory=folder.relative_to(WORK).as_posix(),ledger_sha256=sha,
                    metrics=metrics(records,nav,cash,start,end),capacity=observed_capacity(records,minutes))
    save_json(key,result)
    print(stage,pool,scope,profile,len(trades),flush=True)
    return result


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('stage','pool','scope','profile'):
        cli.add_argument(key)
    a=cli.parse_args()
    native(a.stage,a.pool,a.scope,a.profile)
