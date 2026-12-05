"""Reconcile each short fill and measure exposure in BTC's sharpest observed declines."""
import argparse

import numpy as np
import pandas as pd
from market import HERE, PAIRS, START, directory
from paths import MODEL, PROJECT, digest, read_json, save_json

OUTPUT = HERE/'results'
FEE = .0008


def stem(pair):
    return pair.replace('/','_').replace(':','_')


def candles(folder,pair):
    return pd.read_feather(folder/'data'/'futures'/(stem(pair)+'-1m-futures.feather')).set_index('date')


def price_panel(folder):
    series={}
    for pair in PAIRS:
        f=candles(folder,pair)
        values=f.close.copy()
        values.index+=pd.Timedelta(minutes=1)
        start=pd.Series([f.open.iloc[0]],index=[f.index[0]])
        series[pair]=pd.concat([start,values])
    market=pd.DataFrame(series)
    if market.isna().any().any() or market.index[0]!=START:
        raise ValueError('Misaligned market benchmarks')
    return market


def positions(folder,ledger,market,end):
    balance=pd.Series(3000.,index=market.index)
    records=[]
    for t in ledger.itertuples():
        entry,exit_order=sorted(t.orders,key=lambda o:not o['ft_is_entry'])
        amount=entry['amount']
        price=entry['safe_price']
        exit_price=exit_order['safe_price']
        is_open=t.exit_reason=='force_exit'
        tape=candles(folder,t.pair)
        executions=[entry] if is_open else [entry,exit_order]
        shares=[]
        for order in executions:
            time=pd.to_datetime(order['order_filled_timestamp'],unit='ms',utc=True)
            bar=tape.loc[time]
            if not (bar.low-1e-10<=order['safe_price']<=bar.high+1e-10 and bar.volume>0 and order['amount']<=bar.volume):
                raise ValueError(f'Fill outside the market price or volume for {t.pair} at {time}')
            shares.append(100*order['amount']/bar.volume)
        if amount!=exit_order['amount'] or not np.isclose(t.amount,amount):
            raise ValueError('Unbalanced filled quantity')
        gross=amount*(price-exit_price)
        entry_fee=amount*price*FEE
        exit_fee=amount*exit_price*FEE
        if not np.isclose(gross+t.funding_fees-entry_fee-exit_fee,t.profit_abs,atol=.005,rtol=1e-10):
            raise ValueError('Native fees, funding and realized or marked profit do not reconcile')
        after_entry=balance.index>t.open_date
        after_exit=(balance.index>t.close_date) if not is_open else np.zeros(len(balance),dtype=bool)
        during=after_entry & ~after_exit
        balance.loc[during]+=amount*(price-market.loc[during,t.pair])-entry_fee
        paid=0.
        for event in read_json(folder/'funding'/(stem(t.pair)+'.json')):
            timestamp=pd.to_datetime(event['fundingTime'],unit='ms',utc=True)
            if t.open_date<=timestamp<t.close_date:
                signed=amount*float(event['fundingRate'])*float(event['markPrice'])
                balance.loc[during & (balance.index>=timestamp)]+=signed
                paid+=signed
        if not np.isclose(paid,t.funding_fees,atol=.01,rtol=.0005):
            raise ValueError('Raw funding events differ materially from native credit')
        if not is_open:
            balance.loc[after_exit]+=t.profit_abs
        later=market.loc[market.index>t.close_date,t.pair] if not is_open else pd.Series(dtype=float)
        target=price*(1-({'Q':.8,'W':1.5}[t.enter_tag.rsplit('|',1)[-1]])*float(t.enter_tag.split('|')[1]))
        records.append(dict(pair=t.pair,opened=t.open_date.isoformat(),
                closed=None if is_open else t.close_date.isoformat(),outcome='open' if is_open else t.exit_reason,
                entry=price,exit_or_mark=exit_price,stop=t.stop_loss_abs,target=target,quantity=amount,
                margin=t.stake_amount,leverage=t.leverage,entry_notional=amount*price,
                minutes_held=((end if is_open else t.close_date)-t.open_date).total_seconds()/60,
                underlying_drop_pct=100*(1-exit_price/price),gross=gross,entry_fee=entry_fee,
                exit_fee=0. if is_open else exit_fee,estimated_exit_fee=exit_fee if is_open else 0.,
                funding=t.funding_fees,net=float(t.profit_abs+exit_fee if is_open else t.profit_abs),
                margin_return_pct=100*(t.profit_abs+exit_fee if is_open else t.profit_abs)/t.stake_amount,
                highest_fill_participation_pct=max(shares),low_after_exit=float(later.min()) if len(later) else None,
                further_decline_pct=100*(1-float(later.min())/exit_price) if len(later) else None))
    return records,balance


def event(name,a,b,market,balance,records):
    moves=100*(market.loc[b]/market.loc[a]-1)
    overlaps=[]
    for r in records:
        begin=max(a,pd.Timestamp(r['opened']))
        finish=min(b,pd.Timestamp(r['closed']) if r['closed'] else b)
        if finish>begin:
            overlaps.append(dict(pair=r['pair'],minutes=(finish-begin).total_seconds()/60))
    return dict(event=name,start=a.isoformat(),end=b.isoformat(),btc_from=market.at[a,'BTC/USDT:USDT'],
                btc_to=market.at[b,'BTC/USDT:USDT'],btc_pct=moves['BTC/USDT:USDT'],eth_pct=moves['ETH/USDT:USDT'],
                basket_median_pct=moves.median(),coins_down=int((moves<0).sum()),positions=overlaps,
                account_pnl=balance[b]-balance[a],account_pct=100*(balance[b]/balance[a]-1))


def assess(end):
    folder=directory(end)
    native=read_json(folder/'native.json')
    if native['ledger']!=digest(folder/'trades.parquet') or native['market_manifest']!=digest(folder/'manifest.json'):
        raise ValueError('Input or trade ledger changed after the native run')
    ledger=pd.read_parquet(folder/'trades.parquet')
    market=price_panel(folder)
    if market.index[-1]!=end:
        raise ValueError('Snapshot does not reach cutoff')
    records,balance=positions(folder,ledger,market,end)
    realized=sum(r['net'] for r in records if r['closed'])
    unrealized=sum(r['net'] for r in records if not r['closed'])
    pending_cost=sum(r['estimated_exit_fee'] for r in records)
    if not (np.isclose(balance.iloc[-1],3000+realized+unrealized,atol=.01,rtol=1e-10) and
            np.isclose(balance.iloc[-1]-pending_cost,native['wallet'],atol=.01,rtol=1e-10)):
        raise ValueError('Minute equity and native wallet disagree')
    btc=market['BTC/USDT:USDT']
    low=(btc/btc.cummax()).idxmin()
    high=btc.loc[:low].idxmax()
    periods=[event('month_to_date',START,end,market,balance,records),
             event('peak_to_trough',high,low,market,balance,records)]
    for minutes in (60,360,1440):
        bottom=btc.pct_change(minutes,fill_method=None).idxmin()
        periods.append(event(f'worst_{minutes}min',bottom-pd.Timedelta(minutes=minutes),bottom,market,balance,records))
    model=read_json(MODEL)
    summary=dict(start=START.isoformat(),end=end.isoformat(),timezone='Asia/Tokyo',pairs=len(PAIRS),
                 minute_candles_per_pair=len(market)-1,equity=balance.iloc[-1],
                 return_pct=100*(balance.iloc[-1]/3000-1),realized=realized,unrealized=unrealized,
                 minute_close_drawdown_pct=100*(1-balance/balance.cummax()).max(),
                 signals=native['signals'],model_threshold=model['thresholds']['rejection']['model_selective'],
                 rejected_by_slot=native['rejected_by_slot'],trades=records,events=periods,
                 native_sha256=digest(folder/'native.json'),market_manifest_sha256=native['market_manifest'],
                 ledger_sha256=native['ledger'],source_model_sha256=native['model'],
                 raw_data=folder.relative_to(PROJECT).as_posix())
    save_json(OUTPUT/'result.json',summary)
    return summary,market


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('end')
    assess(pd.Timestamp(cli.parse_args().end))
