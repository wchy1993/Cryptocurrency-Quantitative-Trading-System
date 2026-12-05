"""Replay the one predeclared disjoint 30-market benchmark using the selected 30-coin account."""
import logging
from pathlib import Path
from tempfile import mkdtemp
import numpy as np
from inputs import ALL, DATA, END, HERE, POOLS, WORK, PoolMinutes, digest, read_json, save_json
from pool_evaluation import CUT, OUT, load_trades, summarize, volume
from replay_pool import START, completed, exchange_for, hourly_equity
from replay_case import audit_december
from run import Arguments, CallbackGuard, DetailReplay, RunMode, indexed_trade_state, setup_optimize_configuration


def main():
    decision=read_json(OUT/'selection.json')
    chosen=decision['selected']
    folder=completed('p30',chosen)
    reference=[p for p in ALL if p not in POOLS['p30']]
    if len(reference)!=30 or len(set(POOLS['p30'])&set(reference)):
        raise ValueError('Expected two disjoint sets of 30')
    source={str(f):digest(HERE/f) for f in ['reference_challenge.json','ExternalReferenceResearch.py','challenge.py']}
    source['selection']=digest(OUT/'selection.json')
    source['markets']=digest(WORK/'manifest.json')
    path=OUT/'reference_challenge_result.json'
    if path.exists():
        old=read_json(path)
        if old['sources']!=source or digest(WORK/old['directory']/'trades.parquet')!=old['ledger_sha256']:
            raise ValueError('The stored stress test or its source changed')
        return
    out=Path(mkdtemp(prefix='disjoint30_',dir=WORK/'runs'))
    cfg=read_json(folder/'config.json')
    cfg.update(strategy='ExternalReferenceResearch',rotation_reference_markets=reference,
               research_output=str(out),research_rotation_audit_path=str(out/'rotation.jsonl'))
    file=out/'config.json'
    save_json(file,cfg)
    cli=Arguments(['backtesting','-c',str(file),'--datadir',str(DATA),'--cache','none','--no-color']).get_parsed_arg()
    runtime=setup_optimize_configuration(cli,RunMode.BACKTEST)
    logging.getLogger().addHandler(CallbackGuard(logging.WARNING))
    engine=DetailReplay(runtime,exchange=exchange_for(runtime))
    try:
        if set(engine.pairlists.whitelist)!=set(POOLS['p30']):
            raise ValueError('A reference-only market could trade')
        data,span=engine.load_bt_data()
        with indexed_trade_state():
            engine.backtest_one_strategy(engine.strategylist[0],data,span)
        result=engine.all_bt_content[cfg['strategy']]
        native=result['results']
        if not (set(native.pair)<=set(POOLS['p30']) and native.is_short.all() and
                native.enter_tag.str.startswith('quality_rotation').all()):
            raise ValueError('Unexpected trades in disjoint-reference stress case')
        ordered=native.sort_values('open_date')
        if (ordered.open_date.iloc[1:].to_numpy()<ordered.close_date.iloc[:-1].to_numpy()).any():
            raise ValueError('More than one simultaneous rotation position')
        native.to_parquet(out/'trades.parquet',index=False)
        sha=digest(out/'trades.parquet')
        save_json(out/'summary.json',dict(timerange=cfg['timerange'],trades=len(native),trades_sha256=sha,
                                         initial=3000.,final=float(result['final_balance'])))
    finally:
        engine.cleanup()
    audit_december(out)
    trades=load_trades(out)
    for bps in (5,10):
        trades[f'stress{bps}']=trades.R-trades.notional_turnover*(bps/10000)/trades.risk_usdt
    equity,_=hourly_equity(native,START,END,3000.,DATA/'futures')
    if not np.isclose(equity.iloc[-1],result['final_balance'],atol=.02):
        raise ValueError('Stress wallet does not reconcile')
    equity.rename('equity').to_frame().to_parquet(out/'hourly_equity.parquet')
    save_json(path,dict(selected=chosen,sources=source,reference=reference,tradable=POOLS['p30'],
                        directory=out.relative_to(WORK).as_posix(),ledger_sha256=sha,
                        full=summarize(trades,equity,START,END),test=summarize(trades,equity,CUT,END),
                        volume_full=volume(trades,PoolMinutes())))
    print('Verified disjoint-reference stress',flush=True)


if __name__=='__main__':
    main()
