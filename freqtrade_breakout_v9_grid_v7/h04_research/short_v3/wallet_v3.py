"""Run a native 3,000-USDT independent wallet against a frozen control configuration."""
import argparse
from contextlib import ExitStack
import logging
from tempfile import mkdtemp
from unittest.mock import patch

import numpy as np
import pandas as pd

from paths_v3 import *
from audit import hourly_equity, period_metrics
from accounting import observed_capacity
from inputs import PoolMinutes
from mapped_minutes import MappedMinutes
from native_pool import auxiliary_benchmark
import replay_pool
from run import Arguments, CallbackGuard, DetailReplay, RunMode, indexed_trade_state, setup_optimize_configuration
from execution import CapacityReplay


def stage_of(pool):
    return 'external' if pool.startswith('outside_') else 'main'


def archived(pool,version):
    group=read_json(RESEARCH/'short_v2/results/comparison.json')['books'][stage_of(pool)][pool]
    item=group[version]
    directory=PROJECT/item['ledger']
    if digest(directory/'trades.parquet')!=item['sha256']:
        raise ValueError('Archived reference ledger changed')
    return directory


def lock():
    proof=read_json(OUTPUT/'lock.json')
    if (proof['strategy']!=digest(SOURCE) or proof['weights']!=digest(WEIGHTS) or proof['protocol']!=digest(HERE/'protocol.json')
            or proof['v2']!=check_v2() or proof['training']!=digest(HERE/'fit.py')):
        raise ValueError('The strategy changed after validation was frozen')
    return digest(OUTPUT/'lock.json')


def casename(version,pool,extra):
    return f'{version}_{pool}_{extra}bp'


def evaluate(version,pool,extra):
    signature=lock()
    case=casename(version,pool,extra)
    receipt=OUTPUT/'cases'/(case+'.json')
    engine_sha=digest(HERE/'execution.py')
    if receipt.exists():
        old=read_json(receipt)
        if old['seal']==signature and old['execution_source']==engine_sha and digest(PROJECT/old['directory']/'trades.parquet')==old['ledger_sha256']:
            return old
        raise ValueError('Named run has different inputs')
    candidate=version in ('v3','v3_core')
    source=archived(pool,'v2' if candidate else version)
    config=read_json(source/'config.json')
    dates=config['timerange'].split('-')
    start,end=(pd.to_datetime(val,format='%Y%m%d',utc=True) for val in dates)
    if [str(d.date()) for d in (start,end)]!=PLAN['external_window' if stage_of(pool)=='external' else 'main']:
        raise ValueError('Incorrect dated comparison')
    if candidate:
        entrypoint=SOURCE if version=='v3' else HERE/'diagnostics/CoreRiskDiagnostic.py'
        config['strategy']=entrypoint.stem
        config['strategy_path']=str(entrypoint.parent)
    runs=CACHE/'runs'
    runs.mkdir(parents=True,exist_ok=True)
    folder=Path(mkdtemp(prefix=case+'_',dir=runs))
    config.update(research_output=str(folder),research_rotation_audit_path=str(folder/'rotation.jsonl'))
    path=folder/'config.json'
    save_json(path,config)
    cli=Arguments(['backtesting','-c',str(path),'--datadir',config['datadir'],'--cache','none','--no-color']).get_parsed_arg()
    runtime=setup_optimize_configuration(cli,RunMode.BACKTEST)
    external=stage_of(pool)=='external'
    minutes=MappedMinutes(HOLD/'minutes') if external else PoolMinutes()
    with ExitStack() as stack:
        guard=CallbackGuard(logging.WARNING)
        logging.getLogger().addHandler(guard)
        stack.callback(logging.getLogger().removeHandler,guard)
        if external:
            stack.enter_context(patch.object(replay_pool,'WORK',HOLD))
        cls=CapacityReplay if extra else DetailReplay
        engine=cls(runtime,exchange=replay_pool.exchange_for(runtime))
        stack.callback(engine.cleanup)
        pairs=config['exchange']['pair_whitelist']
        if set(engine.pairlists.whitelist)!=set(pairs):
            raise ValueError('Native trading universe differs')
        strategy=engine.strategylist[0]
        strategy.minutes=minutes
        if extra:
            engine.install(strategy,minutes,version=='quality',extra)
        data,span=engine.load_bt_data()
        with auxiliary_benchmark(pairs),indexed_trade_state():
            engine.backtest_one_strategy(strategy,data,span)
        native=engine.all_bt_content[config['strategy']]
        trades=native['results']
        if trades.empty or not trades.is_short.all() or trades.is_open.any():
            raise ValueError('Unexpected direction or unsettled wallet')
        if not all(trades[k].eq(.0008+extra/10000).all() for k in ('fee_open','fee_close')):
            raise ValueError('Wrong execution cost')
        ordered=trades.sort_values(['open_date','close_date'],kind='stable')
        if (ordered.open_date.iloc[1:].to_numpy()<ordered.close_date.iloc[:-1].to_numpy()).any():
            raise ValueError('Independent positions overlapped')
        if not np.isclose(3000+trades.profit_abs.sum(),native['final_balance'],rtol=1e-9,atol=.02):
            raise ValueError('Wallet failed to settle')
        if version in ('quality','v2') and not extra:
            expected=pd.read_parquet(source/'trades.parquet')
            econ=['pair','open_date','close_date','enter_tag','exit_reason','amount','open_rate','close_rate','profit_abs','funding_fees']
            pd.testing.assert_frame_equal(trades[econ],expected[econ],check_exact=True)
        if candidate:
            if not trades.leverage.le(3).all() or not trades.enter_tag.str.startswith('cs1|').all():
                raise ValueError('V3 exposure or tags changed')
            if config.get('short_rank_file'):
                ranks=pd.read_parquet(config['short_rank_file'])
                if any(ranks.at[t.open_date.floor('D'),t.pair]>config['short_pool_size'] for t in trades.itertuples()):
                    raise ValueError('V3 traded outside the previous-day turnover membership')
        capacity=observed_capacity(trades,minutes)
        if extra and (capacity['above10'] or capacity['zero_volume'] or capacity['highest_nonzero_pct']>5.00001):
            raise ValueError('Stress matcher exceeded market participation')
        nav,error=hourly_equity(trades,start,end,3000.,Path(config['datadir'])/'futures')
        if abs(nav.iloc[-1]-native['final_balance'])>.02:
            raise ValueError('Mark-to-market ledger failed reconciliation')
        nav.rename('equity').to_frame().to_parquet(folder/'hourly_equity.parquet')
        trades.to_parquet(folder/'trades.parquet',index=False)
        def periods(freq):
            edges=list(pd.date_range(start,end,freq=freq))
            if edges[-1]!=end:
                edges.append(end)
            return [period_metrics(trades,nav,a,b) for a,b in zip(edges,edges[1:])]
        record=dict(case=case,directory=folder.relative_to(PROJECT).as_posix(),ledger_sha256=digest(folder/'trades.parquet'),
                full=period_metrics(trades,nav,start,end),years=periods('12MS'),months=periods('MS'),capacity=capacity,
                execution_events=dict(engine.stats) if extra else {},maximum_exit_delay_min=engine.max_delay if extra else 0,
                highest_flow_reconciliation_error=error,seal=signature,execution_source=engine_sha)
        save_json(receipt,record)
        print(case,record['full'],flush=True)
        return record


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('version',choices=['quality','v2','v3','v3_core'])
    cli.add_argument('pool')
    cli.add_argument('extra_bps',type=int,choices=[0,5,10])
    a=cli.parse_args()
    evaluate(a.version,a.pool,a.extra_bps)
