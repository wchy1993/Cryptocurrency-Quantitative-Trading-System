"""Run native independent or shared wallets with the locked rotation engine."""
import argparse
from contextlib import ExitStack
import logging
from tempfile import mkdtemp
from unittest.mock import patch

import numpy as np
import pandas as pd

from locations import *
from wallet_v3 import archived
from accounting import observed_capacity
from audit import hourly_equity, period_metrics, sleeve
from execution import CapacityReplay
from inputs import PoolMinutes
from mapped_minutes import MappedMinutes
from native_pool import auxiliary_benchmark
import replay_pool
from run import Arguments, CallbackGuard, DetailReplay, RunMode, indexed_trade_state, pinned_exchange, setup_optimize_configuration


def case_path(stage,pool,policy,bps):
    return RESULTS/'cases'/f'{stage}_{pool}_{policy}_{bps}bp.json'


def rulefile():
    return SOURCE.with_name('rotation_short_v4_rule.json')


def engine_hashes():
    return {path.name:digest(path) for path in [SOURCE.with_name('rotation_short_exit_v4.py'),HERE/'plan.json',HERE/'menu.json',
                    HERE/'RotationV4Research.py',HERE/'RotationV4Portfolio.py',RESEARCH/'short_v3/execution.py',HERE/'wallet4.py']}


def run(stage,pool,name,bps):
    signature=engine_hashes()
    menu={r['name']:r for r in read_json(HERE/'menu.json')}
    rule=menu.get(name)
    if name not in ('quality','v2') and not rule:
        raise ValueError('Unknown rule')
    if stage=='develop':
        if pool not in ('fixed50','daily30') or (rule and name not in read_json(RESULTS/'screen.json')['shortlist']):
            raise ValueError('Development outside the shortlist')
    elif rule:
        seal=read_json(RESULTS/'selection.json')
        if seal['rule']!=rule or read_json(rulefile())!=rule or seal['engine']!=signature:
            raise ValueError('Only the previously sealed rule can open evaluation')
    fresh=pool.startswith('fresh_')
    external=pool.startswith('outside_')
    portfolio=pool=='four'
    if fresh:
        manifest=read_json(RESULTS/'fresh_data.json')
        signature['fresh_inputs']=digest(RESULTS/'fresh_data.json')
        if digest(FRESH/'markets.json')!=manifest['markets'] or digest(RESULTS/'fresh_members.json')!=manifest['membership_sha256']:
            raise ValueError('Fresh market specification changed')
    receipt=case_path(stage,pool,name,bps)
    if receipt.exists():
        old=read_json(receipt)
        if old['engine']==signature and digest(PROJECT/old['directory']/'trades.parquet')==old['trades_sha256']:
            return old
        raise ValueError('An existing run has different inputs')
    if portfolio:
        if bps or name=='v2':
            raise ValueError('This shared run uses the published native economics')
        source=WORK.parent/'ranking/runs/original_four_v2_comparison'
    else:
        source=archived('fixed50' if fresh else pool,'v2' if name=='v2' else 'quality')
    cfg=read_json(source/'config.json')
    if rule:
        cfg.update(strategy='RotationV4Portfolio' if portfolio else 'RotationV4Research',strategy_path=str(HERE))
        if stage=='develop':
            cfg['research_rotation_v4']=rule
    if fresh:
        cfg['exchange']['pair_whitelist']=read_json(RESULTS/'fresh_members.json')['pools'][pool]
        cfg['datadir']=str(FRESH/'data')
    pairs=cfg['exchange']['pair_whitelist']
    a,b=map(utc,PLAN['primary'])
    if stage=='develop':
        b=utc(PLAN['cut'])
    elif external:
        b=utc('2026-08-01')
    cfg['timerange']=f'{int(a.timestamp())}-{int(b.timestamp())-1}'
    runs=CACHE/'runs'
    runs.mkdir(parents=True,exist_ok=True)
    folder=Path(mkdtemp(prefix=receipt.stem+'_',dir=runs))
    cfg.update(research_output=str(folder),research_rotation_audit_path=str(folder/'rotation.jsonl'),dry_run=True,export='none')
    save_json(folder/'config.json',cfg)
    cli=Arguments(['backtesting','-c',str(folder/'config.json'),'--datadir',cfg['datadir'],'--cache','none','--no-color']).get_parsed_arg()
    runtime=setup_optimize_configuration(cli,RunMode.BACKTEST)
    tape=MappedMinutes((FRESH if fresh else HOLD)/'minutes') if fresh or external else PoolMinutes()
    with ExitStack() as stack:
        guard=CallbackGuard(logging.WARNING)
        logging.getLogger().addHandler(guard)
        stack.callback(logging.getLogger().removeHandler,guard)
        if fresh or external:
            stack.enter_context(patch.object(replay_pool,'WORK',FRESH if fresh else HOLD))
        cls=CapacityReplay if bps else DetailReplay
        ex=pinned_exchange(runtime) if portfolio else replay_pool.exchange_for(runtime)
        engine=cls(runtime,exchange=ex)
        stack.callback(engine.cleanup)
        bot=engine.strategylist[0]
        bot.minutes=tape
        if bps:
            engine.install(bot,tape,quality=name!='v2',extra_bps=bps)
        if engine.pairlists.whitelist!=pairs:
            raise ValueError('Different native pair ordering')
        data,span=engine.load_bt_data()
        with auxiliary_benchmark(pairs),indexed_trade_state():
            engine.backtest_one_strategy(bot,data,span)
        native=engine.all_bt_content[cfg['strategy']]
        trades=native['results']
        if not trades.empty:
            if trades.is_open.any() or not all(trades[k].eq(.0008+bps/1e4).all() for k in ('fee_open','fee_close')):
                raise ValueError('Unsettled ledger or fee drift')
            if not portfolio:
                ordered=trades.sort_values(['open_date','close_date'],kind='stable')
                if not trades.is_short.all() or (ordered.open_date.iloc[1:].to_numpy()<ordered.close_date.iloc[:-1].to_numpy()).any():
                    raise ValueError('Short-only slot exceeded')
                if rule and not trades.enter_tag.str.startswith('quality_rotation').all():
                    raise ValueError('Different entry signal source')
                if cfg.get('turnover_schedule'):
                    ranks=pd.read_parquet(cfg['turnover_schedule'])
                    if any(not ranks.at[t.open_date.floor('D'),t.pair]<=cfg['turnover_top_n'] for t in trades.itertuples()):
                        raise ValueError('Trade is outside previous-day turnover pool')
        cap=observed_capacity(trades,tape)
        if bps and (cap['zero_volume'] or cap['highest_nonzero_pct']>5.000001):
            raise ValueError('Actual-minute capacity exceeded')
        curve,error=hourly_equity(trades,a,b,3000.,Path(cfg['datadir'])/'futures')
        balance=float(native['final_balance'])
        if not np.isclose(curve.iloc[-1],balance,rtol=1e-8,atol=.02) or not np.isclose(3000+trades.profit_abs.sum(),balance,rtol=1e-8,atol=.02):
            raise ValueError('Independent valuation and realized flows do not balance')
        if portfolio:
            groups=trades.enter_tag.map(sleeve)
            for _,group in trades.groupby(groups.str.replace(r'^H04.*','H04',regex=True)):
                flow=pd.concat([pd.Series(1,index=group.open_date),pd.Series(-1,index=group.close_date)]).groupby(level=0).sum().cumsum()
                g=sleeve(group.enter_tag.iloc[0])
                if flow.min()<0 or flow.max()>(2 if g.startswith('Pullback') else 1):
                    raise ValueError('Shared component position bound exceeded for '+g)
        def spans(freq):
            dates=pd.date_range(a,b,freq=freq).union(pd.DatetimeIndex([b]))
            return [period_metrics(trades,curve,i,j) for i,j in zip(dates,dates[1:])]
        curve.rename('equity').to_frame().to_parquet(folder/'hourly_equity.parquet')
        trades.to_parquet(folder/'trades.parquet',index=False)
        result=dict(stage=stage,pool=pool,policy=name,extra_bps=bps,full=period_metrics(trades,curve,a,b),years=spans('12MS'),
                    halves=spans('6MS'),months=spans('MS'),capacity=cap,engine=signature,trades_sha256=digest(folder/'trades.parquet'),
                    directory=folder.relative_to(PROJECT).as_posix(),reconciliation=error,extra_events=dict(engine.stats) if bps else {},
                    max_delay=engine.max_delay if bps else 0)
        save_json(receipt,result)
        print(receipt.stem,result['full'],flush=True)
        return result


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['develop','evaluation'])
    cli.add_argument('pool')
    cli.add_argument('rule')
    cli.add_argument('bps',type=int,choices=[0,5,10])
    a=cli.parse_args()
    run(a.stage,a.pool,a.rule,a.bps)
