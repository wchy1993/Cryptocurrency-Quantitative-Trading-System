"""Examine the same previously observed December selloff, separately from model selection."""
import logging
import sys
import numpy as np
import pandas as pd
from locations import *
from wallet_v3 import archived
from union_wallet import POLICY
from risk_wallet import FINAL,HALF,strategy_name

sys.path.insert(0,str(RESEARCH/'short_v2/december'))
from market import PAIRS, START, directory
from replay_window import Arguments,CallbackGuard,MinuteStore,RunMode,WindowReplay,exchange_for,indexed_trade_state,setup_optimize_configuration
from assess import event,price_panel

END=pd.Timestamp('2026-12-05T12:53:00Z')


def run(name):
    result=read_json(RESEARCH/'short_v3/results/december.json')
    folder=directory(END)
    if digest(folder/'manifest.json')!=result['market_sha256']:
        raise ValueError('Original December comparison snapshot changed')
    cfg=read_json(archived('fixed50','quality')/'config.json')
    win=read_json(folder/'config.json')
    target=CACHE/'december'/name
    target.mkdir(parents=True,exist_ok=True)
    cfg.update(datadir=win['datadir'],timerange=win['timerange'],research_output=str(target),research_rotation_audit_path=str(target/'audit.jsonl'))
    if name!='quality':
        if name!=read_json(FINAL)['name']:raise ValueError('Unselected candidate')
        cfg.update(strategy=strategy_name(name,False) if name in (POLICY,HALF) else 'ClockRotationResearch',strategy_path=str(HERE))
    save_json(target/'config.json',cfg)
    args=Arguments(['backtesting','-c',str(target/'config.json'),'--datadir',cfg['datadir'],'--cache','none','--no-color']).get_parsed_arg()
    runtime=setup_optimize_configuration(args,RunMode.BACKTEST)
    guard=CallbackGuard(logging.WARNING)
    logging.getLogger().addHandler(guard)
    engine=WindowReplay(runtime,exchange=exchange_for(runtime))
    try:
        engine.cutoff=END
        bot=engine.strategylist[0]
        bot.minutes=MinuteStore(folder/'data/futures')
        data,span=engine.load_bt_data()
        if set(data)!=set(PAIRS):raise ValueError('Different markets')
        with indexed_trade_state():engine.backtest_one_strategy(bot,data,span)
        native=engine.all_bt_content[cfg['strategy']]
        ledger=native['results']
        ledger.to_parquet(target/'trades.parquet',index=False)
        markets=price_panel(folder)
        equity=pd.Series(3000.,index=markets.index)
        rows=[]
        for t in ledger.itertuples():
            buy,sell=sorted(t.orders,key=lambda o:not o['ft_is_entry'])
            opened=t.open_date
            if opened<START or not t.is_short:raise ValueError('Invalid December position')
            live=t.exit_reason=='force_exit'
            closed=END if live else t.close_date
            px,qty=buy['safe_price'],buy['amount']
            fee=px*qty*t.fee_open
            close_fee=sell['safe_price']*qty*t.fee_close
            held=(equity.index>opened)&(equity.index<=closed)
            equity.loc[held]+=qty*(px-markets.loc[held,t.pair])-fee
            total=0.
            for fund in read_json(folder/'funding'/(stem(t.pair)+'.json')):
                when=pd.to_datetime(fund['fundingTime'],unit='ms',utc=True)
                if opened<=when<closed:
                    cash=qty*float(fund['fundingRate'])*float(fund['markPrice'])
                    total+=cash
                    equity.loc[held & (equity.index>=when)]+=cash
            if not np.isclose(total,t.funding_fees,atol=.012,rtol=.0006):raise ValueError('Funding mismatch')
            if not live:equity.loc[equity.index>closed]+=t.profit_abs
            rows.append(dict(pair=t.pair,branch='model' if t.enter_tag.startswith('cs1|') else 'quality',
                             opened=opened.isoformat(),closed=None if live else closed.isoformat(),
                             entry=px,close_or_mark=sell['safe_price'],outcome='open' if live else t.exit_reason,
                             qty=qty,fees_paid=fee+(0 if live else close_fee),pending_cost=close_fee if live else 0,
                             funding=float(t.funding_fees),net=float(t.profit_abs+(close_fee if live else 0))))
        if (not np.isclose(equity.iloc[-1],3000+sum(r['net'] for r in rows),atol=.02,rtol=1e-8)
                or not np.isclose(equity.iloc[-1]-sum(r['pending_cost'] for r in rows),native['final_balance'],atol=.02,rtol=1e-8)):
            raise ValueError('Unreconciled December wallet')
        events=[event(x['event'],pd.Timestamp(x['start']),pd.Timestamp(x['end']),markets,equity,rows) for x in result['v2']['events']]
        out=dict(start=START.isoformat(),end=END.isoformat(),market_sha256=result['market_sha256'],trades=rows,
                 equity=float(equity.iloc[-1]),return_pct=100*(equity.iloc[-1]/3000-1),events=events)
        save_json(RESULTS/'shock'/(name+'.json'),out)
        print(name,out['return_pct'],len(rows),flush=True)
    finally:
        engine.cleanup()
        logging.getLogger().removeHandler(guard)


if __name__=='__main__':
    run(sys.argv[1])
