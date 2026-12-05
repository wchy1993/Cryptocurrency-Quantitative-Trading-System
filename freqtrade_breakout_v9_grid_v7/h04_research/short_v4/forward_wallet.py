"""Replay three frozen paper accounts from their shared preannounced future decision."""
import argparse
from datetime import datetime,timezone
import logging
from unittest.mock import patch
import numpy as np
import pandas as pd
from locations import *
from entry_wallet import setup,Arguments,CallbackGuard,RunMode,setup_optimize_configuration,indexed_trade_state
from risk_wallet import FINAL,HALF,seal,strategy_name
from execution import CapacityReplay

sys.path.insert(0,str(RESEARCH/'short_v2/december'))
import market
import replay_window
from replay_window import MinuteStore,WindowReplay,exchange_for

PROTOCOL=HERE/'forward_plan.json'
START=pd.Timestamp(read_json(PROTOCOL)['start_utc'])
POLICIES=('quality','v2',HALF)

class ForwardReplay(CapacityReplay,WindowReplay):
    def time_pair_generator(self,start_date,end_date,pairs,data):
        yield from super().time_pair_generator(max(START.to_pydatetime(),start_date),end_date,pairs,data)

def freeze():
    marker=RESULTS/'forward_freeze.json'
    proof=dict(plan=digest(PROTOCOL),final=digest(FINAL),runner=digest(Path(__file__)))
    if marker.exists():
        if any(read_json(marker)[k]!=v for k,v in proof.items()):raise ValueError('Forward observation definition changed')
    else:
        now=datetime.now(timezone.utc)
        if now>=START.to_pydatetime():raise ValueError('Forward start must be registered before its first decision')
        save_json(marker,dict(**proof,registered_utc=now.isoformat()))
    if read_json(FINAL)['name']!=HALF or read_json(FINAL)['risk_engine']!=seal():raise ValueError('Final candidate changed')
    return digest(marker)

def account(policy,end,folder):
    cfg,_,_,_=setup('evaluation','fixed50','v2' if policy=='v2' else 'quality',5)
    if policy==HALF:cfg.update(strategy=strategy_name(policy,False),strategy_path=str(HERE))
    output=CACHE/'forward_accounts'/end.strftime('%Y%m%dT%H%MZ')/policy
    output.mkdir(parents=True,exist_ok=True)
    cfg.update(datadir=str(folder/'data'),timerange=f'{int((START-pd.Timedelta(hours=1)).timestamp())}-{int(end.timestamp())}',
               research_output=str(output),research_rotation_audit_path=str(output/'rotation.jsonl'),dry_run=True,export='none')
    cfg.pop('api_server',None)
    if cfg['dry_run_wallet']!=3000 or cfg['fee']!=.0008 or cfg['timeframe_detail']!='1m':
        raise ValueError('Forward wallet differs from the common baseline')
    save_json(output/'config.json',cfg)
    args=Arguments(['backtesting','-c',str(output/'config.json'),'--datadir',cfg['datadir'],'--cache','none','--no-color']).get_parsed_arg()
    runtime=setup_optimize_configuration(args,RunMode.BACKTEST)
    guard=CallbackGuard(logging.WARNING)
    logging.getLogger().addHandler(guard)
    engine=ForwardReplay(runtime,exchange=exchange_for(runtime))
    try:
        engine.cutoff=end
        bot=engine.strategylist[0]
        bot.minutes=MinuteStore(folder/'data/futures')
        engine.install(bot,bot.minutes,quality=policy!='v2',extra_bps=5)
        frames,span=engine.load_bt_data()
        if set(frames)!=set(market.PAIRS):raise ValueError('Forward universe mismatch')
        with patch.object(replay_window,'START',START),indexed_trade_state():
            engine.backtest_one_strategy(bot,frames,span)
        native=engine.all_bt_content[cfg['strategy']]
        ledger=native['results']
        rows=[]
        for t in ledger.itertuples():
            if (t.open_date<START or t.open_date>=end or not t.is_short or
                    not np.isclose(t.fee_open,.0013) or not np.isclose(t.fee_close,.0013)):
                raise ValueError('Native forward trade, fee or timestamp differs')
            mark=t.exit_reason=='force_exit'
            entry,exit_order=sorted(t.orders,key=lambda o:not o['ft_is_entry'])
            pending=exit_order['amount']*exit_order['safe_price']*t.fee_close if mark else 0.
            rows.append(dict(pair=t.pair,opened=t.open_date.isoformat(),closed=None if mark else t.close_date.isoformat(),
                             qty=entry['amount'],entry=entry['safe_price'],cover_or_mark=exit_order['safe_price'],tag=t.enter_tag,
                             reason='marked_open' if mark else t.exit_reason,funding=float(t.funding_fees),pending_close_fee=pending,
                             net=float(t.profit_abs+pending)))
        equity=3000+sum(r['net'] for r in rows)
        if not np.isclose(native['final_balance'],equity-sum(r['pending_close_fee'] for r in rows),atol=.02):
            raise ValueError('Forward funding or equity mismatch')
        ledger.to_parquet(output/'trades.parquet',index=False)
        return dict(initial=3000.,equity=equity,trades=rows,raw_offers=len(engine.offers),
                    open_positions=sum(r['closed'] is None for r in rows),execution_events=dict(engine.stats),
                    ledger_sha256=digest(output/'trades.parquet'))
    finally:
        engine.cleanup()
        logging.getLogger().removeHandler(guard)

def run(end):
    lock=freeze()
    if end is None:return
    end=pd.Timestamp(end)
    if end.tzinfo is None or end<=START or end!=end.floor('min'):raise ValueError('Use a closed minute after the freeze')
    if end>pd.Timestamp(market.api('time',{})['serverTime'],unit='ms',tz='UTC').floor('min'):raise ValueError('Future outcomes unavailable')
    end=end.tz_convert('UTC')
    market.prepare(end)
    folder=market.directory(end)
    path=RESULTS/'forward_accounts'/(end.strftime('%Y%m%dT%H%MZ')+'.json')
    manifest=digest(folder/'manifest.json')
    if path.exists():
        old=read_json(path)
        if old['freeze']!=lock or old['market']!=manifest:raise ValueError('Different forward snapshot')
        return
    accounts={name:account(name,end,folder) for name in POLICIES}
    save_json(path,dict(start=START.isoformat(),end=end.isoformat(),freeze=lock,market=manifest,accounts=accounts,
                        exchange_orders_sent=0,method='post-freeze public-candle replay, not broker fills'))
    print({s:(v['equity'],len(v['trades'])) for s,v in accounts.items()},flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--end',help='UTC ISO timestamp at an exclusive, closed minute')
    run(cli.parse_args().end)
