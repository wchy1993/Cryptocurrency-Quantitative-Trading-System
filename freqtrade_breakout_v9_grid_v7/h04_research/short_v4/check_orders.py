"""Match every filled short to its native pre-order amount, initial stop and margin clearance."""
import json
import numpy as np
import pandas as pd

from locations import *
from validation import selected
from risk_wallet import FINAL,HALF
from WeaknessRetestShort import read_plan,plan


def verify(r,factor):
    folder=PROJECT/r['directory']
    ledger=pd.read_parquet(folder/'trades.parquet')
    levels=read_json(MARKETS)
    fee=float(read_json(folder/'config.json')['fee'])
    approvals={}
    for line in (folder/'actual_order_sizing.jsonl').open(encoding='utf-8'):
        row=json.loads(line)
        if row.get('reason')=='accepted':
            approvals.setdefault((row['pair'],pd.Timestamp(row['time']),row['entry_tag']),[]).append(row)
    fills=pd.read_json(folder/'rotation_fills.jsonl',lines=True)
    fills['stamp']=pd.to_datetime(fills.time,utc=True)
    fillmap={(r.pair,r.stamp):r for r in fills[fills.side.eq('sell')].itertuples()}
    mpath=folder/'short_v2_fills.jsonl'
    info={}
    if mpath.exists():
        for line in mpath.open(encoding='utf-8'):
            row=json.loads(line);info[row['pair'],pd.Timestamp(row['time'])]=row
    max_model_risk=0.
    clearance=[]
    counts={'quality':0,'model':0}
    previous_close=None
    for t in ledger.sort_values(['open_date','close_date'],kind='stable').itertuples():
        if not t.is_short or len(t.orders)!=2 or (previous_close is not None and t.open_date<previous_close):
            raise ValueError('Stacked or overlapping short')
        previous_close=t.close_date
        ent,cover=sorted(t.orders,key=lambda o:not o['ft_is_entry'])
        matched=[x for x in approvals.get((t.pair,t.open_date,t.enter_tag),[]) if np.isclose(x['quantity'],ent['amount'],rtol=1e-9)]
        if not matched:raise ValueError(f'Missing pre-order approval {t.pair} {t.open_date}')
        last=matched[-1]['trials'][-1]
        fill=fillmap[t.pair,t.open_date]
        model_trade=t.enter_tag.startswith('cs1|')
        # Freqtrade rounds the position's mean entry to contract tick precision,
        # while the original market candle can retain a finer historical price.
        expected=last['stop']
        if model_trade:
            distance=plan(read_plan(t.enter_tag)[0])[0]
            if not np.isclose(last['stop'],ent['safe_price']*(1+distance),atol=1e-10,rtol=1e-8):
                raise ValueError('Pre-order short stop disagrees with the executable lot')
            expected=t.open_rate*(1+distance)
        if not (np.isclose(fill.initial_stop,expected,rtol=1e-8,atol=1e-10) and fill.initial_stop>ent['safe_price'] and last['buffered_liquidation']>fill.initial_stop):
            raise ValueError(f'Protective stop mismatch at {t.pair} {t.open_date}: planned {last["stop"]}, stored {fill.initial_stop}, entry {ent["safe_price"]}, liquidation {last["buffered_liquidation"]}')
        if not np.isclose(ent['amount'],cover['amount']) or not np.isclose(ent['amount'],t.amount):
            raise ValueError('Unbalanced round-trip quantity')
        clearance.append((last['buffered_liquidation']/fill.initial_stop-1)*100)
        if model_trade:
            child=info[t.pair,t.open_date]
            dist,close,atr,volume=plan(read_plan(t.enter_tag)[0])
            eq=child['tradable_equity']
            cap=factor*min(eq,volume,.015*eq/(dist+fee*(2+dist)))
            notional=ent['safe_price']*ent['amount']
            if notional>cap*(1+1e-8) or abs(ent['safe_price']-close)>.5*atr+1e-8:
                raise ValueError('Native model crossed its frozen risk or entry-gap bound')
            if abs(fill.stop_loss-t.open_rate*(1+dist))>levels[t.pair]['precision']['price']*1.01:
                raise ValueError('Unprotected model fill')
            max_model_risk=max(max_model_risk,notional*(dist+.0008*(2+dist))/eq*100)
            counts['model']+=1
        else:
            counts['quality']+=1
    return dict(approved=len(ledger),branches=counts,min_buffer_pct=float(min(clearance)),
                highest_planned_model_equity_risk_pct=max_model_risk)


if __name__=='__main__':
    name=read_json(FINAL)['name']
    result=verify(selected('fixed50',0),.5 if name==HALF else 1.)
    save_json(RESULTS/'order_check.json',result)
    print(result)
