"""Replay the sealed independent V2, including only completed minutes in the observation hour."""
import argparse
from copy import deepcopy
from datetime import timedelta
import logging
import sys

import numpy as np
import pandas as pd
from freqtrade.optimize.backtesting import DATE_IDX, ENTER_TAG_IDX, SHORT_IDX
from freqtrade.persistence import LocalTrade
from market import HERE, PAIRS, START, directory, prepare
from paths import BASE, CHOICE, MODEL, PROJECT, RESULTS, STRATEGY, V1_STRATEGY, digest, read_json, save_json
from replay import MinuteStore
from replay_pool import exchange_for
from run import Arguments, CallbackGuard, DetailReplay, RunMode, indexed_trade_state, setup_optimize_configuration

sys.path.insert(0,str(STRATEGY.parent))
from WeaknessRetestShort import BTC, candidates, decide, predict


class WindowReplay(DetailReplay):
    def time_pair_generator(self, start_date, end_date, pairs, data):
        # The last observed hour can still accept its preceding fully closed signal.
        # The observation ends between candles, which must not block a real hour-open entry.
        limit = self.cutoff.to_pydatetime() - timedelta(microseconds=1)
        yield from super().time_pair_generator(start_date, limit, pairs, data)

    def _time_generator_det(self, start_date, end_date):
        yield from super()._time_generator_det(start_date,min(end_date,self.cutoff-timedelta(minutes=1)))

    def get_detail_data(self,pair,row):
        if row[DATE_IDX]+timedelta(hours=1) <= self.cutoff:
            return super().get_detail_data(pair,row)
        stamps,bars = self.strategy.minutes.arrays(pair)
        first = int(row[DATE_IDX].timestamp())
        expected = np.arange(first,int(self.cutoff.timestamp()),60)
        i = stamps.searchsorted(first)
        np.testing.assert_array_equal(stamps[i:i+len(expected)],expected)
        return [[row[DATE_IDX]+timedelta(minutes=j),*values,*row[5:]]
                for j,values in enumerate(bars[i:i+len(expected),:4].tolist())]

    def _get_ohlcv_as_lists(self,processed):
        data=super()._get_ohlcv_as_lists(processed)
        self.rejected_by_slot=[]
        self.offers={(p,r[DATE_IDX]):r[ENTER_TAG_IDX] for p,rows in data.items() for r in rows
                     if r[SHORT_IDX]==1 and START<=r[DATE_IDX]<self.cutoff}
        return data

    def _collate_rejected(self,pair,row):
        self.rejected_by_slot.append(dict(pair=pair,entry=row[DATE_IDX].isoformat(),
                                          held=[t.pair for t in LocalTrade.bt_trades_open]))
        return super()._collate_rejected(pair,row)

    def handle_left_open(self,open_trades,data):
        # Only for native balance reconciliation. The report keeps these positions open.
        marked={}
        self.live_at_end=[]
        for pair,positions in open_trades.items():
            if not positions:
                continue
            stamps,bars=self.strategy.minutes.arrays(pair)
            if stamps[-1]!=int(self.cutoff.timestamp())-60:
                raise ValueError('Missing as-of valuation minute')
            close=float(bars[-1,3])
            row=list(data[pair][-1])
            row[:5]=[self.cutoff-pd.Timedelta(milliseconds=1),close,close,close,close]
            marked[pair]=[row]
            self.live_at_end.extend((pair,int(t.open_date_utc.timestamp())) for t in positions if t.has_open_position)
        return super().handle_left_open(open_trades,marked)


def frozen():
    lock=read_json(RESULTS/'validation_lock.json')
    dependencies={'source':STRATEGY,'v1_source':V1_STRATEGY,'model':MODEL,
                  'choice':CHOICE,'wallet':HERE.parent/'wallet.py','selection':RESULTS/'selection.json'}
    proof={key:digest(file) for key,file in dependencies.items()}
    if any(proof[key]!=lock[key] for key in proof) or lock['chosen']!=read_json(CHOICE):
        raise ValueError('The independent V2 or its historical selection changed')
    return proof


def observed_signals(frames,end):
    benchmark=frames[BTC]
    policy=read_json(CHOICE)
    weights=read_json(MODEL)
    raw={}
    published={}
    for pair,frame in frames.items():
        signals,features,atr,cap=candidates(frame,benchmark)
        codes=decide(signals,features,policy['scope'],policy['profile'],weights)
        for idx in signals.index[signals[policy['scope']]]:
            entry=frame.at[idx,'date']+pd.Timedelta(hours=1)
            if not START<=entry<end:
                continue
            raw[(pair,entry)]=float(predict(features.loc[[idx]],weights).max())
            if codes.at[idx]:
                price=frame.at[idx,'close']
                dist=np.clip(2.5*atr.at[idx]/price,.012,.06)
                published[pair,entry]=f'cs1|{dist:.11g}|{price:.11g}|{atr.at[idx]:.11g}|{cap.at[idx]:.11g}|{codes.at[idx]}'
    return raw,published


def replay(end):
    signature=frozen()
    prepare(end)
    folder=directory(end)
    path=folder/'config.json'
    cfg=deepcopy(BASE)
    begin=START-pd.Timedelta(hours=1)
    cfg.update(strategy=STRATEGY.stem,strategy_path=str(STRATEGY.parent),user_data_dir=str(PROJECT/'user_data'),
               datadir=str(folder/'data'),dry_run=True,export='none',max_open_trades=1,
               timerange=f'{int(begin.timestamp())}-{int(end.timestamp())}')
    cfg.pop('api_server',None)
    cfg['exchange']['pair_whitelist']=PAIRS
    if not (cfg['timeframe']=='1h' and cfg['timeframe_detail']=='1m' and cfg['dry_run_wallet']==3000
            and cfg['fee']==.0008 and cfg['tradable_balance_ratio']==.99):
        raise ValueError('Changed wallet economics')
    save_json(path,cfg)
    args=Arguments(['backtesting','-c',str(path),'--datadir',cfg['datadir'],'--cache','none','--no-color']).get_parsed_arg()
    runtime=setup_optimize_configuration(args,RunMode.BACKTEST)
    guard=CallbackGuard(logging.WARNING)
    logging.getLogger().addHandler(guard)
    engine=WindowReplay(runtime,exchange=exchange_for(runtime))
    try:
        engine.cutoff=end
        if set(engine.pairlists.whitelist)!=set(PAIRS):
            raise ValueError('Native contract membership differs from the frozen basket')
        strategy=engine.strategylist[0]
        strategy.minutes=MinuteStore(folder/'data'/'futures')
        frames,span=engine.load_bt_data()
        last_hour=(end-pd.Timedelta(minutes=1)).floor('h')
        for pair,frame in frames.items():
            if (frame.date.iloc[-1]!=last_hour or
                    len(frame.loc[frame.date<begin])<strategy.startup_candle_count):
                raise ValueError(f'Missing warm-up or observation hour for {pair}')
        raw,pub=observed_signals(frames,end)
        with indexed_trade_state():
            engine.backtest_one_strategy(strategy,frames,span)
        if pub!=engine.offers:
            raise ValueError(f'Shifted native signal differs from model on closed candles: {set(pub)^set(engine.offers)}')
        result=engine.all_bt_content[STRATEGY.stem]
        ledger=result['results'].sort_values(['open_date','close_date'],kind='stable')
        if (not ledger.is_short.all() or not ledger.fee_open.eq(.0008).all() or not ledger.fee_close.eq(.0008).all()
                or any(pub.get((t.pair,t.open_date))!=t.enter_tag for t in ledger.itertuples())
                or not np.isclose(3000+ledger.profit_abs.sum(),result['final_balance'],atol=.005,rtol=1e-10)):
            raise ValueError('Native fills, flags or wallet do not reconcile')
        if len(ledger)>1 and (ledger.open_date.iloc[1:].to_numpy()<ledger.close_date.iloc[:-1].to_numpy()).any():
            raise ValueError('Overlapping native positions')
        observed={(t.pair,int(t.open_date.timestamp())) for t in ledger[ledger.exit_reason.eq('force_exit')].itertuples()}
        if observed!=set(engine.live_at_end):
            raise ValueError('Unexpected native forced exit')
        ledger.to_parquet(folder/'trades.parquet',index=False)
        fingerprint=digest(folder/'trades.parquet')
        signals=[dict(pair=pair,entry=stamp.isoformat(),score=raw[pair,stamp],plan=pub.get((pair,stamp)))
                 for pair,stamp in sorted(raw,key=lambda x:(x[1],x[0]))]
        save_json(folder/'native.json',dict(model=signature,market_manifest=digest(folder/'manifest.json'),ledger=fingerprint,
                  end=end.isoformat(),wallet=float(result['final_balance']),signals=signals,open_positions=len(observed),
                  rejected_by_slot=engine.rejected_by_slot))
        print('Native replay done',len(ledger),'positions,',len(pub),'published signals',flush=True)
    finally:
        engine.cleanup()
        logging.getLogger().removeHandler(guard)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('end')
    replay(pd.Timestamp(cli.parse_args().end))
