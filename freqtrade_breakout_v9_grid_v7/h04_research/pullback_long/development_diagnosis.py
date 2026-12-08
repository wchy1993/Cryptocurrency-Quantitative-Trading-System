"""Characterize the incumbent's pre-entry conditions using only trades closed before 2026."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'user_data/strategies'))
from h04_priority_four.legacy.long_signal_math import indicators


def main():
    rec=json.loads((HERE/'results/original_5bp_20260101.json').read_text())
    folder=ROOT/rec['directory']
    ledger=pd.read_parquet(folder/'trades.parquet')
    stop=pd.Timestamp('2026-01-01',tz='UTC')
    assert (ledger.close_date<stop).all()
    data=Path(json.loads((folder/'config.json').read_text())['datadir'])/'futures'
    rows=[]
    for pair, group in ledger.groupby('pair'):
        raw=pd.read_feather(data/(pair.replace('/','_').replace(':','_')+'-1h-futures.feather'))
        f=indicators(raw.loc[raw.date<stop]).set_index('date')
        for trade in group.itertuples():
            t=trade.open_date-pd.Timedelta(hours=1)
            c=f.loc[t]
            prior=f.loc[:t].tail(7).iloc[:-1]
            rows.append(dict(year=t.year,pair=pair,not_extended=c.close<=c.ema21+3*c.atr,
                mature_uptrend=c.trend4==True,participation=c.volume_ratio<=3.,
                absorbed=c.low>=prior.low.min(),orderly_retest=(c.high-c.low)<=1.5*c.atr,
                relative_calm=c.atr/c.close<=.025,win=trade.profit_abs>0,
                net_r=trade.profit_abs/(trade.amount*abs(trade.open_rate-trade.initial_stop_loss_abs))))
    frame=pd.DataFrame(rows)
    out=[]
    for label in frame.columns[2:-2]:
        for (year,passes),g in frame.groupby(['year',label]):
            out.append(dict(condition=label,year=int(year),passes=bool(passes),trades=len(g),
                            wins=int(g.win.sum()),net_r=float(g.net_r.sum())))
    path=HERE/'results/development_conditions.json'
    path.write_text(json.dumps(out,indent=2)+'\n')
    for label in frame.columns[2:-2]:
        print(label,frame.groupby([label,'year']).agg(n=('win','size'),win=('win','mean'),r=('net_r','sum')).round(2).to_dict())


if __name__=='__main__':
    main()
