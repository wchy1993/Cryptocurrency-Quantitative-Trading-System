"""Verify trailing-only indicators, native fills, stop budgets and causally eligible ranks."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from freqtrade.configuration import TimeRange
from freqtrade.data.history import load_pair_history
from freqtrade.enums import CandleType

from common import MARKETS, PROTOCOL, RESULTS, STRATEGY, WORK, read_json, save_json, utc
from case import pool_inputs,receipt
from prior_regime import EVIDENCE as PRIOR_EVIDENCE, ROOT as PRIOR_ROOT

sys.path.insert(0,str(STRATEGY.parent))
from ConfirmedWeaknessShort import BTC, MARKET_SETUPS, entry_signal, plan


def bars(data_dir,pair,begin,end):
    timerange=TimeRange.parse_timerange(begin.strftime('%Y%m%d')+'-'+end.strftime('%Y%m%d'))
    return load_pair_history(pair=pair,timeframe='1h',datadir=data_dir,data_format='feather',
                             candle_type=CandleType.FUTURES,timerange=timerange,startup_candles=720)


def verify():
    chosen=read_json(RESULTS/'selection.json')['chosen']
    markets=read_json(MARKETS)
    checks={}
    prior=read_json(PRIOR_EVIDENCE/'comparison.json')
    for stage,dates,pools in [('main',PROTOCOL['main_history'],('fixed30','daily30','fixed40','daily40','fixed50','daily50','fixed60','daily60')),
                              ('early',PROTOCOL['external_time'],('fixed50','daily30')),
                              ('prior',prior['dates'],('fixed50',))]:
        start,end=map(utc,dates)
        def sources(pool):
            if stage=='prior':
                return read_json(PRIOR_EVIDENCE/'early_inputs.json')['pairs'],None,PRIOR_ROOT/'data'
            return pool_inputs(stage,pool)
        universe,_,data_dir=sources('fixed60' if stage=='main' else 'fixed50')
        benchmark=bars(data_dir,BTC,start,end) if chosen['setup'] in MARKET_SETUPS else None
        cuts=[start+pd.DateOffset(months=n) for n in ((3,8) if stage=='prior' else (6,15))]
        feature={}
        prefixes=0
        for pair in universe:
            frame=bars(data_dir,pair,start,end)
            if frame.empty:
                continue
            funding=None
            if chosen['setup']=='crowded_unwind':
                funding=load_pair_history(pair=pair,timeframe='1h',datadir=data_dir,data_format='feather',
                                          candle_type=CandleType.FUNDING_RATE,fill_up_missing=False)
            full=entry_signal(frame,chosen['setup'],benchmark,funding)
            for cut in cuts:
                truncated=frame.loc[frame.date<cut]
                if len(truncated)<721:
                    continue
                before=entry_signal(truncated,chosen['setup'],benchmark[benchmark.date<cut] if benchmark is not None else None,
                                    funding[funding.date<cut] if funding is not None else None)
                for series,prior in zip(full,before):
                    np.testing.assert_allclose(series.iloc[:len(prior)],prior,rtol=1e-10,atol=1e-11,equal_nan=True)
                prefixes+=1
            feature[pair]=pd.DataFrame({'offer':full[0].to_numpy(),'atr':full[1].to_numpy(),
                    'capacity':full[2].to_numpy(),'price':frame.close.to_numpy()},index=pd.DatetimeIndex(frame.date)+pd.Timedelta(hours=1))
        cases={}
        for pool in pools:
            result=read_json(receipt(stage,pool,chosen['setup'],chosen['exit']))
            trades=pd.read_parquet(WORK/result['directory']/'trades.parquet').sort_values(['open_date','close_date'],kind='stable')
            pairs,schedule,_=sources(pool)
            ranks=pd.read_parquet(schedule) if schedule else None
            equity,max_risk,max_rounding,max_gap=3000.,0.,0.,0.
            for trade in trades.itertuples():
                check=feature[trade.pair].loc[trade.open_date]
                if not check.offer or not trade.is_short or trade.pair not in pairs:
                    raise ValueError(f'Unknown signal {pool} {trade.pair} {trade.open_date}')
                if ranks is not None and not ranks.at[trade.open_date.floor('D'),trade.pair]<=int(pool[5:]):
                    raise ValueError('Offer outside earlier daily ranking')
                distance,close,atr,cap=plan(trade.enter_tag)
                np.testing.assert_allclose([close,atr,cap],[check.price,check.atr,check.capacity],rtol=2e-6,atol=1e-10)
                np.testing.assert_allclose(distance,np.clip(2.5*atr/close,.012,.06),rtol=2e-6)
                price=next(o['safe_price'] for o in trade.orders if o['ft_is_entry'])
                tick=markets[trade.pair]['precision']['price']
                # Include one native tick of downward stop rounding, plus the
                # rounded entry at both native adjustments of a historical fill.
                rounding=tick+(2+2*distance)*abs(trade.open_rate-price)
                if abs(trade.stop_loss_abs-price*(1+distance))>rounding+1e-10 or abs(price-close)>.5*atr+1e-9:
                    raise ValueError('Executed entry or active stop differs from the frozen signal plan')
                notional=price*trade.amount
                risk=trade.amount*(trade.stop_loss_abs-price+price*trade.fee_open+trade.stop_loss_abs*trade.fee_close)
                if notional>min(cap,equity)*(1+1e-6) or risk>equity*.015*(1+1e-6) or trade.leverage>10:
                    raise ValueError('Native position exceeded the specified risk or notional budget')
                max_risk=max(max_risk,100*risk/equity)
                max_rounding=max(max_rounding,abs(trade.stop_loss_abs-price*(1+distance))/tick)
                max_gap=max(max_gap,abs(price-close)/atr)
                equity+=trade.profit_abs
            cases[pool]=dict(verified_trades=len(trades),max_initial_risk_pct=max_risk,
                             max_stop_rounding_ticks=max_rounding,max_entry_gap_atr=max_gap)
        checks[stage]=dict(cutoffs=[str(x) for x in cuts],asset_prefixes=prefixes,pools=cases)
    save_json(RESULTS/'verification.json',checks)
    return checks


if __name__=='__main__':
    print(verify())
