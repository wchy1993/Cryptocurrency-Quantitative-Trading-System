"""Replay a frozen or point-in-time volume-ranked pool with the original minute accounting."""
import argparse
from copy import deepcopy
import logging
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd
from turnover_inputs import BASE,CANDLES,END,HERE,MARKETS,OUT,PARENT,REFERENCE,ROOT,SIZES,TurnoverMinutes,digest,read_json,save_json
from native_pool import auxiliary_benchmark
from run import Arguments,CallbackGuard,DetailReplay,RunMode,indexed_trade_state,setup_optimize_configuration
from freqtrade.resolvers import ExchangeResolver
from pool_evaluation import load_trades, summarize, volume
from replay_case import audit_december
from replay_pool import CUT,START,hourly_equity


def specification(group,n):
    market=read_json(OUT/(group+'_membership.json'))
    if market['kind']=='static':
        return market['pairs_by_size'][str(n)],None,digest(OUT/(group+'_membership.json'))
    source=market['files_by_size'][str(n)]
    schedule=ROOT/source['file']
    if digest(schedule)!=source['sha256']:raise ValueError('Volume ranking schedule changed')
    ranks=pd.read_parquet(schedule)
    active=ranks.index.to_series().between(START,END,inclusive='left')
    chosen=[p for p in ranks if ranks.loc[active,p].le(n).any()]
    return chosen,schedule,source['sha256']


def native(group,n,variant):
    if n not in SIZES:raise ValueError('Unknown pool size')
    pairs,schedule,rank_hash=specification(group,n)
    metadata=read_json(MARKETS)
    if any((p not in metadata or metadata[p]['contractSize']!=1) for p in pairs):
        raise ValueError('A tradable contract lacks the verified linear one-unit market specification')
    # Coins first listed after the end cannot trade during this retrospective
    # window. Retain their rank, record them and do not substitute lower ranks.
    listed=[p for p in pairs if (CANDLES/(p.replace('/','_').replace(':','_')+'-1h-futures.feather')).is_file()]
    missing=set(pairs)-set(listed)
    if any(pd.Timestamp(int(metadata[p]['info']['onboardDate']),unit='ms',tz='UTC')<END for p in missing):
        raise ValueError(f'Missing candles for an in-period contract: {missing}')
    spec=dict(candidate=digest(PARENT/'results'/'selection.json'),rank_hash=rank_hash,pairs=pairs,
              ignored_after_history=sorted(missing),strategy=digest(HERE/'TurnoverRotationResearch.py'),
              backtest=digest(HERE/'volume_replay.py'),core=digest(PARENT/'reference_signals.py'))
    target=OUT/'cases'/f'{group}_{n}_{variant}.json'
    if target.exists():
        previous=read_json(target)
        if previous['specification']!=spec or digest(ROOT/previous['directory']/'trades.parquet')!=previous['ledger_sha256']:
            raise ValueError(f'Existing volume case used different evidence at {target}')
        return
    root=ROOT/'runs'
    root.mkdir(parents=True,exist_ok=True)
    folder=Path(mkdtemp(prefix=f'{group}_{n}_{variant}_',dir=root))
    cfg=deepcopy(BASE)
    cfg.update(strategy='TurnoverRotationResearch',strategy_path=str(HERE),user_data_dir=str(PARENT.parents[1]/'user_data'),
               datadir=str(CANDLES.parent),research_output=str(folder),research_rotation_audit_path=str(folder/'rotation.jsonl'),
               rotation_pool_variant=variant,timerange='20231201-20261201',export='none',dry_run=True)
    if schedule is not None:cfg.update(turnover_schedule=str(schedule),turnover_top_n=n)
    cfg['exchange']['pair_whitelist']=listed
    cfg.pop('api_server',None)
    file=folder/'config.json'
    save_json(file,cfg)
    args=Arguments(['backtesting','-c',str(file),'--datadir',cfg['datadir'],'--cache','none','--no-color']).get_parsed_arg()
    runtime=setup_optimize_configuration(args,RunMode.BACKTEST)
    exchange=ExchangeResolver.load_exchange(runtime,validate=False,load_leverage_tiers=True)
    for api in (exchange._api,exchange._api_async):
        api.set_markets(list(metadata.values()))
    exchange._markets=exchange._api.markets
    exchange.validate_config(runtime)
    guard=CallbackGuard(logging.WARNING)
    logging.getLogger().addHandler(guard)
    engine=DetailReplay(runtime,exchange=exchange)
    try:
        if set(engine.pairlists.whitelist)!=set(listed):raise ValueError('Execution whitelist differs from rank membership')
        history,span=engine.load_bt_data()
        with auxiliary_benchmark(listed),indexed_trade_state():
            engine.backtest_one_strategy(engine.strategylist[0],history,span)
        res=engine.all_bt_content[cfg['strategy']]
        trades=res['results']
        balance=float(res['final_balance'])
    finally:
        engine.cleanup()
        logging.getLogger().removeHandler(guard)
    if len(trades):
        if not (trades.is_short.all() and trades.enter_tag.str.startswith('quality_rotation').all() and set(trades.pair)<=set(listed)):
            raise ValueError('Non-rotation entry in the volume test')
        ordered=trades.sort_values('open_date')
        if (ordered.open_date.iloc[1:].to_numpy()<ordered.close_date.iloc[:-1].to_numpy()).any():
            raise ValueError('Concurrent positions in a single-slot portfolio')
        if schedule is not None:
            ranks=pd.read_parquet(schedule)
            for trade in trades.itertuples():
                if not ranks.at[trade.open_date.floor('D'),trade.pair]<=n:
                    raise ValueError('Fill on a coin outside its contemporaneous top N')
    trades.to_parquet(folder/'trades.parquet',index=False)
    sha=digest(folder/'trades.parquet')
    save_json(folder/'summary.json',dict(initial=3000.,final=balance,timerange=cfg['timerange'],trades=len(trades),trades_sha256=sha))
    audit_december(folder)
    equity,_=hourly_equity(trades,START,END,3000.,CANDLES)
    if not np.isclose(equity.iloc[-1],balance,rtol=1e-9,atol=.02):raise ValueError('Unsettled volume wallet')
    equity.rename('equity').to_frame().to_parquet(folder/'hourly_equity.parquet')
    if trades.empty:
        raise ValueError('No fills in a three-year top-N volume run')
    data=load_trades(folder)
    for bps in (5,10):
        data[f'stress{bps}']=data.R-data.notional_turnover*(bps/10000)/data.risk_usdt
    def metrics(a,b):
        record=summarize(data,equity,a,b)
        qualified=data[(data.open_date>=a)&(data.close_date<b)]
        record['outside_reference_trades']=int((~qualified.pair.isin(REFERENCE)).sum())
        return record
    halves=list(pd.date_range(START,END,freq='6MS'))
    save_json(target,dict(group=group,size=n,variant=variant,specification=spec,directory=folder.relative_to(ROOT).as_posix(),
                          ledger_sha256=sha,full=metrics(START,END),test=metrics(CUT,END),volume=volume(data,TurnoverMinutes()),
                          half_years=[metrics(a,b) for a,b in zip(halves,halves[1:])]))
    print(f'Completed {group} top {n} {variant}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group')
    parser.add_argument('size',type=int,choices=SIZES)
    parser.add_argument('variant',choices=['original','anchor_rebound'])
    args=parser.parse_args()
    native(args.group,args.size,args.variant)
