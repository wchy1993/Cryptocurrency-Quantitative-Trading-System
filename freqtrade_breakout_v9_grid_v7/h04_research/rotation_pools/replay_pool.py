"""Replay an isolated original or reference-ranked pool on the native minute engine."""
import argparse
from copy import deepcopy
import json
import logging
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd
from inputs import BASE, DATA, END, EXTRA, HERE, POOLS, RESEARCH, STORE, WORK, digest, read_json, save_json
from audit import hourly_equity
from replay_case import audit_december
from run import Arguments, CallbackGuard, DetailReplay, RunMode, indexed_trade_state, setup_optimize_configuration
from freqtrade.resolvers import ExchangeResolver

START = pd.Timestamp('2023-12-01',tz='UTC')
CUT = pd.Timestamp('2025-12-01',tz='UTC')
INPUT = STORE/'rotation_audit'/'runs'/'standalone_65'


def sources():
    names = ('PoolRotationResearch.py','reference_signals.py','replay_pool.py','inputs.py','protocol.json')
    return {f:digest(HERE/f) for f in names}


def receipt(pool, variant, timerange='20231201-20261201'):
    return WORK/'index'/f'{pool}_{variant}_{timerange}.json'


def completed(pool, variant):
    r = read_json(receipt(pool,variant))
    folder = WORK/r['directory']
    if digest(folder/'trades.parquet') != r['trades_sha256']:
        raise ValueError(f'Completed ledger changed at {folder}')
    return folder


def exchange_for(config):
    markets = read_json(WORK/'markets.json')
    exchange = ExchangeResolver.load_exchange(config,validate=False,load_leverage_tiers=True)
    for api in (exchange._api,exchange._api_async):
        api.set_markets(list(markets.values()))
    exchange._markets = exchange._api.markets
    exchange.validate_config(config)
    return exchange


def verify_control(folder):
    cols = ['pair','open_date','close_date','enter_tag','exit_reason','is_short','leverage',
            'open_rate','close_rate','amount','funding_fees','profit_abs']
    def economic(f):
        return pd.read_parquet(f/'trades.parquet',columns=cols).sort_values(['open_date','pair']).reset_index(drop=True)
    pd.testing.assert_frame_equal(economic(folder),economic(INPUT),check_exact=False,rtol=1e-9,atol=1e-7)
    for f in (INPUT/'signals').glob('*.feather'):
        expected = pd.read_feather(f)
        actual = pd.read_feather(folder/'signals'/f.name)
        pd.testing.assert_frame_equal(expected,actual)
    print('Reference matches the 193 archived economic trades and all 50 signal files',flush=True)


def replay(pool, variant, timerange):
    key = receipt(pool,variant,timerange)
    signature = sources()
    base_sha = digest(STORE/'shared_inputs.json')
    extra_sha = digest(WORK/'manifest.json') if set(EXTRA).intersection(POOLS[pool]) else None
    if key.is_file():
        old = read_json(key)
        if (old['sources'],old['base_sha256'],old['extra_sha256']) != (signature,base_sha,extra_sha):
            raise ValueError(f'Existing case used different evidence: {key}')
        folder = WORK/old['directory']
        if digest(folder/'trades.parquet') != old['trades_sha256']:
            raise ValueError(f'Existing ledger changed: {folder}')
        return
    runs = WORK/'runs'
    runs.mkdir(parents=True,exist_ok=True)
    out = Path(mkdtemp(prefix=f'{pool}_{variant}_',dir=runs))
    cfg = deepcopy(BASE)
    cfg.update(strategy='PoolRotationResearch',strategy_path=str(HERE),user_data_dir=str(RESEARCH.parent/'user_data'),
               datadir=str(DATA),research_output=str(out),research_rotation_audit_path=str(out/'rotation.jsonl'),
               rotation_pool_variant=variant,timerange=timerange,export='none',dry_run=True)
    cfg['exchange']['pair_whitelist'] = POOLS[pool]
    cfg.pop('api_server',None)
    file = out/'config.json'
    save_json(file,cfg)
    args = Arguments(['backtesting','-c',str(file),'--datadir',str(DATA),'--cache','none','--no-color']).get_parsed_arg()
    runtime = setup_optimize_configuration(args,RunMode.BACKTEST)
    logging.getLogger().addHandler(CallbackGuard(logging.WARNING))
    engine = DetailReplay(runtime,exchange=exchange_for(runtime))
    try:
        if set(engine.pairlists.whitelist) != set(POOLS[pool]):
            raise ValueError('Native trade whitelist differs')
        data,period = engine.load_bt_data()
        strategy = engine.strategylist[0]
        with indexed_trade_state():
            engine.backtest_one_strategy(strategy,data,period)
        result = engine.all_bt_content[cfg['strategy']]
        trades = result['results']
        if not (trades.is_short.all() and trades.enter_tag.str.startswith('quality_rotation').all()
                and set(trades.pair).issubset(POOLS[pool]) and len(trades)):
            raise ValueError('Unexpected trade or empty ledger in independent rotation wallet')
        if trades.sort_values('open_date').open_date.iloc[1:].reset_index(drop=True).lt(
                trades.sort_values('open_date').close_date.iloc[:-1].reset_index(drop=True)).any():
            raise ValueError('Two independent rotation positions overlapped')
        trades.to_parquet(out/'trades.parquet',index=False)
        sha = digest(out/'trades.parquet')
        save_json(out/'summary.json',dict(initial=3000.,final=float(result['final_balance']),
                  timerange=timerange,trades_sha256=sha,trades=len(trades)))
    finally:
        engine.cleanup()
    audit_december(out)
    begin,end = [pd.to_datetime(x,format='%Y%m%d',utc=True) for x in timerange.split('-')]
    equity,_ = hourly_equity(trades,begin,end,3000.,DATA/'futures')
    if not np.isclose(equity.iloc[-1],result['final_balance'],atol=.02,rtol=1e-9):
        raise ValueError('Market-to-market NAV differs from the native balance')
    equity.rename('equity').to_frame().to_parquet(out/'hourly_equity.parquet')
    if pool=='p50' and variant in ('original','anchor') and timerange=='20231201-20261201':
        verify_control(out)
    save_json(key,dict(directory=out.relative_to(WORK).as_posix(),trades_sha256=sha,
                       base_sha256=base_sha,extra_sha256=extra_sha,sources=signature))
    print('Verified',pool,variant,timerange,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pool',choices=POOLS)
    parser.add_argument('variant',choices=['original','anchor','anchor_rebound'])
    parser.add_argument('--timerange',default='20231201-20261201')
    args = parser.parse_args()
    replay(args.pool,args.variant,args.timerange)
