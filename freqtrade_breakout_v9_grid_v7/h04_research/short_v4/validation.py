"""Independent minute valuations and exchange-tape checks for the nominated ledger."""
import argparse
import hashlib
from unittest.mock import patch
import pandas as pd

from locations import *
from inputs import PoolMinutes
from union_wallet import POLICY
from risk_wallet import FINAL, HALF, path
from entry_wallet import receipt
import tick_check
import minute_risk


def selected(pool,bps):
    name=read_json(FINAL)['name']
    p=path('evaluation',pool,name,bps) if name in (POLICY,HALF) else receipt('evaluation',pool,name,bps)
    result=read_json(p)
    if digest(PROJECT/result['directory']/'trades.parquet')!=result['trades_sha256']:
        raise ValueError('Selected native trade ledger changed')
    return result


def minutes():
    src=selected('fixed50',0)
    # Feed the independently audited V3 valuation code the new ledger using its
    # expected schema. All pool prices, real funding fixings and order checks remain active.
    legacy=dict(src,ledger_sha256=src['trades_sha256'])
    read=minute_risk.read_json
    with patch.object(minute_risk,'read_json',lambda path:legacy if path.name=='v4_fixed50_0bp.json' else read(path)):
        result=minute_risk.calculate('v4',PoolMinutes())
    save_json(RESULTS/'minute_risk.json',result)
    print(result)


def ticks():
    src=selected('fixed50',0)
    trades=pd.read_parquet(PROJECT/src['directory']/'trades.parquet')
    rows=[]
    trades['priority']=[hashlib.sha256(f'v3-execution-sample|{p}|{s}'.encode()).hexdigest() for p,s in zip(trades.pair,trades.open_timestamp)]
    for _,g in trades.groupby(trades.open_date.dt.strftime('%Y-%m')):
        t=g.sort_values(['priority','pair']).iloc[0]
        for order in t.orders:
            if t.exit_reason=='force_exit' and not order['ft_is_entry']:continue
            rows.append(dict(version='v4',pair=t.pair,t=int(order['order_filled_timestamp']),price=float(order['safe_price']),
                       qty=float(order['amount']),leg='entry' if order['ft_is_entry'] else 'cover',
                       signal='entry' if order['ft_is_entry'] else t.exit_reason))
    # Same sampling salt, side, delays and participation rules as the benchmark.
    with patch.multiple(tick_check,sample=lambda:rows,VERSIONS=('v4',),OUTPUT=RESULTS,CACHE=CACHE):
        tick_check.run()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['minute','ticks'])
    a=p.parse_args()
    (minutes if a.mode=='minute' else ticks)()
