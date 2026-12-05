"""Replay V3 on the same sealed December shock and cutoff previously examined for V2."""
import logging
import sys
import numpy as np
import pandas as pd

from paths_v3 import CACHE, HERE, OUTPUT, RESEARCH, SOURCE, digest, read_json, save_json
from wallet_v3 import lock
sys.path.insert(0,str(RESEARCH/'short_v2/december'))
from market import PAIRS, START, directory, prepare
from replay_window import Arguments, CallbackGuard, MinuteStore, RunMode, WindowReplay, exchange_for, indexed_trade_state, setup_optimize_configuration
from assess import event, price_panel
from RegimeShortV3 import BTC, candidates, trend_features, trend_scores

END=pd.Timestamp('2026-12-05 12:53',tz='UTC')


def run():
    seal=lock()
    prepare(END)
    folder=directory(END)
    target=CACHE/'december'
    target.mkdir(parents=True,exist_ok=True)
    config=read_json(folder/'config.json')
    config.update(strategy=SOURCE.stem,strategy_path=str(SOURCE.parent),research_output=str(target))
    save_json(target/'config.json',config)
    args=Arguments(['backtesting','-c',str(target/'config.json'),'--datadir',config['datadir'],'--cache','none','--no-color']).get_parsed_arg()
    runtime=setup_optimize_configuration(args,RunMode.BACKTEST)
    guard=CallbackGuard(logging.WARNING)
    logging.getLogger().addHandler(guard)
    engine=WindowReplay(runtime,exchange=exchange_for(runtime))
    try:
        engine.cutoff=END
        strategy=engine.strategylist[0]
        strategy.minutes=MinuteStore(folder/'data'/'futures')
        frames,span=engine.load_bt_data()
        if set(frames)!=set(PAIRS) or any(df.date.iloc[-1]!=END.floor('h') for df in frames.values()):
            raise ValueError('Incomplete observation or wrong pool')
        raw_scores=[]
        for pair,frame in frames.items():
            _,features,atr,_=candidates(frame,frames[BTC])
            ok,x=trend_features(frame,frames[BTC],features,atr)
            decision=frame.date+pd.Timedelta(hours=1)
            mask=ok & decision.ge(START) & decision.lt(END)
            if mask.any():
                scores=trend_scores(x.loc[mask],strategy.trend).max(axis=1)
                raw_scores.extend(zip(decision[mask],scores))
        with indexed_trade_state():
            engine.backtest_one_strategy(strategy,frames,span)
        native=engine.all_bt_content[SOURCE.stem]
        ledger=native['results']
        ledger.to_parquet(target/'trades.parquet',index=False)
        markets=price_panel(folder)
        nav=pd.Series(3000.,index=markets.index)
        records=[]
        for t in ledger.itertuples():
            entry,cover=sorted(t.orders,key=lambda o:not o['ft_is_entry'])
            price=entry['safe_price']
            qty=entry['amount']
            is_open=t.exit_reason=='force_exit'
            start=t.open_date
            close=END if is_open else t.close_date
            during=(nav.index>start)&(nav.index<=close)
            fee=price*qty*t.fee_open
            exit_fee=cover['safe_price']*qty*t.fee_close
            net=qty*(price-cover['safe_price'])-fee-exit_fee+t.funding_fees
            if not np.isclose(net,t.profit_abs,atol=.005) or not t.is_short:
                raise ValueError('Unreconciled position')
            nav.loc[during]+=qty*(price-markets.loc[during,t.pair])-fee
            carried=0.
            for funding in read_json(folder/'funding'/(t.pair.replace('/','_').replace(':','_')+'.json')):
                when=pd.to_datetime(funding['fundingTime'],unit='ms',utc=True)
                if start<=when<close:
                    value=qty*float(funding['fundingRate'])*float(funding['markPrice'])
                    nav.loc[during & (nav.index>=when)]+=value
                    carried+=value
            if not np.isclose(carried,t.funding_fees,atol=.02,rtol=.0006):
                raise ValueError('Funding does not reconcile')
            if not is_open:
                nav.loc[nav.index>close]+=net
            records.append(dict(pair=t.pair,code=t.enter_tag.rsplit('|',1)[1],opened=start.isoformat(),
                        closed=None if is_open else close.isoformat(),outcome='open' if is_open else t.exit_reason,
                        entry=price,exit_or_mark=cover['safe_price'],quantity=qty,entry_fee=fee,exit_fee=exit_fee,
                        net=net+(exit_fee if is_open else 0),funding=float(t.funding_fees)))
        liquidation_cost=sum(r['exit_fee'] for r in records if not r['closed'])
        if not np.isclose(nav.iloc[-1]-liquidation_cost,native['final_balance'],atol=.015):
            raise ValueError('Minute equity does not tie to settlement')
        prior=read_json(RESEARCH/'short_v2/december/results/result.json')
        if prior['market_manifest_sha256']!=digest(folder/'manifest.json'):
            raise ValueError('Different shock observation')
        sections=[event(e['event'],pd.Timestamp(e['start']),pd.Timestamp(e['end']),markets,nav,records) for e in prior['events']]
        output=dict(start=START.isoformat(),end=END.isoformat(),seal=seal,market_sha256=prior['market_manifest_sha256'],
                    v2=dict(equity=prior['equity'],return_pct=prior['return_pct'],trades=prior['trades'],events=prior['events']),
                    v3=dict(equity=float(nav.iloc[-1]),return_pct=100*(nav.iloc[-1]/3000-1),trades=records,events=sections,
                            dd_pct=float(100*(1-nav/nav.cummax()).max()),signals=len(engine.offers),
                            trend_events=len(raw_scores),trend_accepted=sum(int(s>=strategy.trend['threshold']) for _,s in raw_scores),
                            trend_high_score=float(max(s for _,s in raw_scores)) if raw_scores else None,
                            trend_threshold=strategy.trend['threshold']),
                    ledger=digest(target/'trades.parquet'))
        save_json(OUTPUT/'december.json',output)
        print(output['v3']['return_pct'],records,flush=True)
    finally:
        engine.cleanup()
        logging.getLogger().removeHandler(guard)


if __name__=='__main__':
    run()
