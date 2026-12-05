"""Independent minute-close equity on the 50-market native wallets, using actual funding fixings."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd

from paths_v3 import OUTPUT, PROJECT, digest, read_json, save_json, stem
from inputs import PoolMinutes


@lru_cache(None)
def fixings(directory,pair):
    base=Path(directory)/'futures'
    rates=pd.read_feather(base/(stem(pair)+'-1h-funding_rate.feather'),columns=['date','open']).set_index('date').open
    marks=pd.read_feather(base/(stem(pair)+'-1h-mark.feather'),columns=['date','open']).set_index('date').open
    values=(rates*marks.reindex(rates.index)).dropna()
    return values.index.as_unit('s').asi8,values.to_numpy()


def calculate(v,minutes):
    r=read_json(OUTPUT/'cases'/f'{v}_fixed50_0bp.json')
    folder=PROJECT/r['directory']
    trades=pd.read_parquet(folder/'trades.parquet').sort_values(['open_date','close_date'],kind='stable')
    if digest(folder/'trades.parquet')!=r['ledger_sha256']:
        raise ValueError('Ledger digest mismatch')
    directory=read_json(folder/'config.json')['datadir']
    start,end=(pd.Timestamp(r['full'][k]) for k in ('start','end_exclusive'))
    n=int((end-start).total_seconds()//60)
    curve=np.full(n+1,np.nan)
    cursor=0
    capital=curve[0]=3000.
    boundary_delta=[]
    for t in trades.itertuples():
        entry,cover=sorted(t.orders,key=lambda o:not o['ft_is_entry'])
        a,b=(int(o['order_filled_timestamp']//1000) for o in (entry,cover))
        i,j=(int((when-start.timestamp())//60) for when in (a,b))
        if i<cursor or not 0<=i<=j<n:
            raise ValueError('Fill order or minute outside window')
        qty,px=entry['amount'],entry['safe_price']
        if not np.isclose(qty,cover['amount']):
            raise ValueError('Incomplete short round trip')
        curve[cursor+1:i+1]=capital
        ft,fx=fixings(directory,t.pair)
        left,right=ft.searchsorted([a,b],side='left')
        if b>a:
            times,bars=minutes.arrays(t.pair)
            h,k=times.searchsorted([a,b])
            held=times[h:k]
            if not np.array_equal(held,np.arange(a,b,60)):
                raise ValueError(f'Minute valuation gap {t.pair} {t.open_date}')
            fund=np.zeros(len(held))
            np.add.at(fund,(ft[left:right]-a)//60,qty*fx[left:right])
            curve[i+1:j+1]=capital+qty*(px-bars[h:k,3])-qty*px*t.fee_open+fund.cumsum()
        boundary_delta.append(abs(qty*fx[left:right].sum()-t.funding_fees))
        capital+=t.profit_abs
        cursor=j
    curve[cursor+1:]=capital
    if not np.isfinite(curve).all() or not np.isclose(capital,r['full']['end_equity'],atol=.015):
        raise ValueError('Minute wallet balance failed reconciliation')
    dd=1-curve/np.maximum.accumulate(curve)
    low=int(dd.argmax())
    peak=int(curve[:low+1].argmax())
    return dict(dd_pct=float(dd[low]*100),peak=(start+pd.Timedelta(minutes=peak)).isoformat(),
                trough=(start+pd.Timedelta(minutes=low)).isoformat(),peak_equity=float(curve[peak]),trough_equity=float(curve[low]),
                max_funding_timing_settlement_adjustment=float(max(boundary_delta)),minutes=n)


if __name__=='__main__':
    source=PoolMinutes()
    vals={v:calculate(v,source) for v in ('quality','v2','v3')}
    save_json(OUTPUT/'minute_risk.json',vals)
    print(vals)
