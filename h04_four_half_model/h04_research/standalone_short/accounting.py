"""Reconcile the exact native fills and calculate period returns at a common cost."""
import numpy as np
import pandas as pd

from common import MARKETS, read_json
from analyze import load_trades
from audit import hourly_equity


def observed_capacity(trades, minutes):
    events={}
    for trade in trades.itertuples():
        for order in trade.orders:
            stamp=order['order_filled_timestamp']//60000*60
            key=(trade.pair,stamp)
            qty,ids=events.get(key,(0.,set()))
            events[key]=(qty+order['amount'],ids|{trade.Index})
    above10=above100=zero=0
    over=set()
    maximum=0.
    for (pair,stamp),(qty,ids) in events.items():
        times,bars=minutes.arrays(pair)
        i=times.searchsorted(stamp)
        if i>=len(times) or times[i]!=stamp:
            raise ValueError(f'No recorded price for an executed native fill: {pair} {stamp}')
        volume=bars[i,4]
        if volume<=0:
            zero+=1
            over.update(ids)
        else:
            share=qty/volume
            maximum=max(maximum,share)
            above10+=int(share>.1)
            above100+=int(share>1)
            if share>1:
                over.update(ids)
    return dict(minutes=len(events),above10=above10,above100=above100,zero_volume=zero,
                highest_nonzero_pct=100*maximum,affected_trades=len(over),
                affected_trade_net_usdt=float(trades.loc[list(over),'profit_abs'].sum()) if over else 0.)


def confirm_native_stop(trade,entry_price,distance,tick):
    # The exchange snapshot can have a coarser tick than historical fills.
    # Native LocalTrade rounds its average entry, floors a short stop, and
    # can reapply the after-fill stop ratio once to the rounded open rate.
    target=trade.open_rate*(1+distance)
    recalculated=target*trade.open_rate/entry_price
    if not any(-1e-5<=(value-trade.stop_loss_abs)/tick<=1.00001 for value in (target,recalculated)):
        raise ValueError(f'Native stop differs from planned absolute stop for {trade.pair} at {trade.open_date}')


def account(folder, data_dir, start, end, control):
    trades=pd.read_parquet(folder/'trades.parquet')
    if trades.empty:
        trades['R']=pd.Series(dtype=float)
        trades['notional_turnover']=pd.Series(dtype=float)
        nav=pd.Series(3000.,index=pd.date_range(start,end,freq='h'))
    else:
        if not trades.is_short.all() or not trades.fee_open.eq(.0008).all() or not trades.fee_close.eq(.0008).all():
            raise ValueError('Unexpected side or fee')
        # Native fills have minute precision. An immediate round trip can free
        # the one slot for a second trade stamped with the same entry minute.
        ordered=trades.sort_values(['open_date','close_date'],kind='stable')
        if (ordered.open_date.iloc[1:].to_numpy()<ordered.close_date.iloc[:-1].to_numpy()).any():
            raise ValueError('Positions overlap')
        if control:
            trades=load_trades(folder)
        else:
            markets=read_json(MARKETS)
            risks,notionals=[],[]
            for t in trades.itertuples():
                if not t.enter_tag.startswith('cs1|') or len(t.orders)!=2:
                    raise ValueError('Unexpected independent short or scaling')
                entry,exit_=sorted(t.orders,key=lambda x:not x['ft_is_entry'])
                price=entry['safe_price']
                size=entry['amount']
                distance=float(t.enter_tag.split('|')[1])
                if not np.isclose(size,exit_['amount']) or not t.stop_loss_abs>price:
                    raise ValueError('Missing executable stop or unbalanced quantity')
                tick=markets[t.pair]['precision']['price']
                confirm_native_stop(t,price,distance,tick)
                risks.append(size*price*(distance+t.fee_open+(1+distance)*t.fee_close))
                notionals.append(size*price+exit_['amount']*exit_['safe_price'])
            trades['risk_usdt']=risks
            trades['R']=trades.profit_abs/trades.risk_usdt
            trades['notional_turnover']=notionals
        nav,_=hourly_equity(trades,start,end,3000.,data_dir/'futures')
    final=read_json(folder/'summary.json')['final']
    if not np.isclose(nav.iloc[-1],final,rtol=1e-9,atol=.02):
        raise ValueError('Hourly equity differs from native settlement')
    if len(trades):
        orders=[(o['order_filled_timestamp'],o['safe_price']*o['amount']) for t in trades.itertuples() for o in t.orders]
        cash=pd.Series([x[1] for x in orders],index=pd.to_datetime([x[0] for x in orders],unit='ms',utc=True))
    else:
        cash=pd.Series(dtype=float,index=pd.DatetimeIndex([],tz='UTC'))
    return trades,nav,cash


def segment(trades,nav,cash,start,end):
    curve=nav.loc[start:end]
    if curve.index[0]!=start or curve.index[-1]!=end:
        raise ValueError('Missing account boundaries')
    t=trades[(trades.open_date>=start)&(trades.close_date<end)]
    turnover=float(cash[(cash.index>=start)&(cash.index<end)].sum())
    equity0=float(curve.iloc[0])
    pnl=float(curve.iloc[-1]-equity0)
    winners=t.profit_abs>0
    return dict(trades=len(t),wins=int(winners.sum()),win_pct=float(winners.mean()*100) if len(t) else None,
                return_pct=100*pnl/equity0,stressed_pct=100*(pnl-.0005*turnover)/equity0,
                stress10_pct=100*(pnl-.001*turnover)/equity0,
                dd_pct=float(100*(1-curve/curve.cummax()).max()),start_equity=equity0,
                end_equity=float(curve.iloc[-1]),turnover=turnover,mean_R=float(t.R.mean()) if len(t) else None,
                mean_stress_R=float((t.R-.0005*t.notional_turnover/t.risk_usdt).mean()) if len(t) else None,
                without_five_best_R=float(t.R.sum()-t.R.nlargest(5).sum()) if len(t)>5 else None,
                funding=float(t.funding_fees.sum()),carry_in=int(((trades.open_date<start)&(trades.close_date>=start)).sum()),
                carry_out=int(((trades.open_date<end)&(trades.close_date>=end)).sum()))


def metrics(trades,nav,cash,start,end):
    def windows(freq):
        edges=pd.date_range(start,end,freq=freq)
        return {a.strftime('%Y-%m'):segment(trades,nav,cash,a,b) for a,b in zip(edges,edges[1:])}
    return dict(full=segment(trades,nav,cash,start,end),halves=windows('6MS'),months=windows('MS'),
                years=windows('12MS'))
