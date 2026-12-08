"""Diagnose post-breakout profit giveback on the original 2024-25 funded continuations."""
import json

import numpy as np
import pandas as pd

from assess_breakout import Wallet, minute_tape
from funded import PROJECT, RESULTS, save_json


def main():
    wallet = Wallet('original','dev')
    journal = PROJECT / wallet.receipt['directory'] / 'rebuild_execution.jsonl'
    records = [json.loads(line) for line in journal.read_text(encoding='utf-8').splitlines()]
    initial = {(r['pair'],r['time']):r for r in records if r.get('entries')==1}
    rows = []
    for t in wallet.book.loc[wallet.book.enter_tag.eq('bo_rebuild_continuation_long')].itertuples():
        plan = initial[(t.pair,t.open_date.isoformat())]
        times, bars = minute_tape().arrays(t.pair)
        i,j = times.searchsorted([int(t.open_date.timestamp()),int(t.close_date.timestamp())])
        if j<=i:
            one,three = False,False
        else:
            unit = abs(plan['anchor']-plan['stop'])
            above = bars[i:j,3] >= plan['anchor']+unit
            one = bool(above.any())
            three=bool((above[:-2] & above[1:-1] & above[2:] & ((times[i+2:j]-times[i:j-2])==120)).any()) if len(above)>=3 else False
        rows.append(dict(pair=t.pair,opened=t.open_date.isoformat(),initial_anchor=plan['anchor'],
                         first_stop=plan['stop'],net_usdt=t.profit_abs,one=one,three=three))
    data=pd.DataFrame(rows)
    def counts(flag):
        cohort=data.loc[data[flag]]
        return dict(ever=len(cohort),ended_flat_or_negative=int(cohort.net_usdt.le(0).sum()),
                    ended_profitable=int(cohort.net_usdt.gt(0).sum()))
    save_json(RESULTS/'development_giveback.json',dict(native_continuations=len(data),one_completed_close=counts('one'),
              three_consecutive_completed_closes=counts('three'),baseline_trade_sha256=wallet.receipt['trades_sha256']))
    print(len(data),counts('one'),counts('three'))


if __name__=='__main__':
    main()

