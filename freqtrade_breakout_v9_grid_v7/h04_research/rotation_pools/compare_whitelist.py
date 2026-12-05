"""Replay the original and the frozen candidate on a supplied Freqtrade whitelist."""
import argparse
from copy import deepcopy
import hashlib
import json
import logging
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd
from inputs import ALL, BASE, DATA, HERE, POOLS, RESEARCH, WORK, digest, read_json, save_json
from pool_evaluation import summarize
from replay_pool import exchange_for, receipt
from native_pool import auxiliary_benchmark, run
from audit import hourly_equity
from analyze import load_trades
from replay_case import audit_december
from run import Arguments, CallbackGuard, DetailReplay, RunMode, indexed_trade_state, setup_optimize_configuration


def read_pairs(file):
    document=read_json(file)
    if isinstance(document,dict):
        document=document.get('exchange',{}).get('pair_whitelist')
    if not isinstance(document,list) or not document or not all(isinstance(s,str) for s in document):
        raise ValueError('Expected a JSON symbol list or a Freqtrade exchange.pair_whitelist list')
    names={p.split('/')[0]:p for p in ALL}
    pairs=[]
    for item in document:
        symbol=item.strip().upper()
        if symbol.endswith('/USDT'):
            symbol+=':USDT'
        canonical=names.get(symbol,symbol)
        if canonical not in ALL:
            raise ValueError(f'Missing pinned USD-M data for {item}; prepared markets are listed in results/pools.json (p60)')
        pairs.append(canonical)
    if len(pairs)!=len(set(pairs)):
        raise ValueError('Duplicate tradable contract in the provided whitelist')
    return pairs


def run_custom(pairs,variant,timerange,first,last,*,strategy_name='PoolRotationResearch',strategy_dir=HERE,
               data_dir=DATA,exchange_factory=exchange_for,extra_config=None,output_dir=None):
    parent=WORK/'custom_runs' if output_dir is None else output_dir
    parent.mkdir(parents=True,exist_ok=True)
    folder=Path(mkdtemp(prefix=variant+'_',dir=parent))
    config=deepcopy(BASE)
    config.update(strategy=strategy_name,strategy_path=str(strategy_dir),user_data_dir=str(RESEARCH.parent/'user_data'),
                  datadir=str(data_dir),research_output=str(folder),research_rotation_audit_path=str(folder/'rotation.jsonl'),
                  rotation_pool_variant=variant,timerange=timerange,export='none',dry_run=True)
    config['exchange']['pair_whitelist']=pairs
    config.update(extra_config or {})
    config.pop('api_server',None)
    config_file=folder/'config.json'
    save_json(config_file,config)
    args=Arguments(['backtesting','-c',str(config_file),'--datadir',str(data_dir),'--cache','none','--no-color']).get_parsed_arg()
    runtime=setup_optimize_configuration(args,RunMode.BACKTEST)
    guard=CallbackGuard(logging.WARNING)
    logging.getLogger().addHandler(guard)
    engine=DetailReplay(runtime,exchange=exchange_factory(runtime))
    try:
        if set(engine.pairlists.whitelist)!=set(pairs):
            raise ValueError('Unexpected native trade whitelist')
        history,span=engine.load_bt_data()
        with indexed_trade_state():
            engine.backtest_one_strategy(engine.strategylist[0],history,span)
        result=engine.all_bt_content[config['strategy']]
        native=result['results']
        balance=float(result['final_balance'])
    finally:
        engine.cleanup()
        logging.getLogger().removeHandler(guard)
    if len(native):
        if not (native.is_short.all() and native.enter_tag.str.startswith('quality_rotation').all()
                and set(native.pair)<=set(pairs)):
            raise ValueError('Unexpected position in the custom wallet')
        ordered=native.sort_values('open_date')
        if (ordered.open_date.iloc[1:].to_numpy()<ordered.close_date.iloc[:-1].to_numpy()).any():
            raise ValueError('Overlapping short positions')
    native.to_parquet(folder/'trades.parquet',index=False)
    save_json(folder/'summary.json',dict(initial=3000.,final=balance,timerange=timerange,trades=len(native),
                                         trades_sha256=digest(folder/'trades.parquet')))
    if native.empty:
        if not np.isclose(balance,3000.,atol=.001):
            raise ValueError('An empty wallet returned a nonzero profit')
        nav=pd.Series(3000.,index=pd.date_range(first,last,freq='h'))
    else:
        audit_december(folder)
        nav,_=hourly_equity(native,first,last,3000.,data_dir/'futures')
    if not np.isclose(nav.iloc[-1],balance,rtol=1e-9,atol=.02):
        raise ValueError('Custom wallet valuation differs from the native result')
    nav.rename('equity').to_frame().to_parquet(folder/'hourly_equity.parquet')
    return folder


def compare(file,timerange):
    pairs=read_pairs(file)
    token=hashlib.sha256(json.dumps(pairs,separators=(',',':')).encode()).hexdigest()[:20]
    pool=next((p for p,coins in POOLS.items() if coins==pairs),'custom_'+token)
    first,last=[pd.to_datetime(x,format='%Y%m%d',utc=True) for x in timerange.split('-')]
    if not pd.Timestamp('2023-12-01',tz='UTC')<=first<last<=pd.Timestamp('2026-12-01',tz='UTC'):
        raise ValueError('The prepared three-year comparison covers 20231201-20261201')
    chosen=read_json(HERE/'results'/'selection.json')['selected']
    result=dict(trading_pairs=pairs,case=pool,timerange=timerange,selected=chosen,outcomes={},directories={})
    for variant in ('original',chosen):
        if pool in POOLS and receipt(pool,variant,timerange).is_file():
            run(pool,variant,timerange)
            folder=WORK/read_json(receipt(pool,variant,timerange))['directory']
        else:
            with auxiliary_benchmark(pairs):
                folder=run_custom(pairs,variant,timerange,first,last)
        result['directories'][variant]=folder.relative_to(WORK).as_posix()
        if read_json(folder/'summary.json')['trades']==0:
            result['outcomes'][variant]=dict(trades=0,wins=0,return_pct=0.,max_hourly_dd_pct=0.,mean_stress5_R=None)
            continue
        trades=load_trades(folder)
        for bps in (5,10):
            trades[f'stress{bps}']=trades.R-trades.notional_turnover*(bps/10000)/trades.risk_usdt
        nav=pd.read_parquet(folder/'hourly_equity.parquet').equity
        result['outcomes'][variant]=summarize(trades,nav,first,last)
    path=WORK/'custom_results'/f'{pool}_{timerange}.json'
    save_json(path,result)
    for name,r in result['outcomes'].items():
        stress='n/a' if r['mean_stress5_R'] is None else f"{r['mean_stress5_R']:+.3f}R"
        print(f"{name}: {r['trades']} trades, net {r['return_pct']:+.2f}%, hourly DD {r['max_hourly_dd_pct']:.2f}%, +5 bps/fill {stress}")
    print(path)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file',type=Path,help='A Freqtrade JSON configuration or JSON list of symbols')
    parser.add_argument('--timerange',default='20231201-20261201')
    args=parser.parse_args()
    compare(args.file,args.timerange)
