"""Matched native one-minute entry-delay comparison for the original and blended strategies."""
import argparse
from pathlib import Path
from unittest.mock import patch
import pandas as pd

from latency_wallet import DelayHourly
from wallet import HERE, RESULTS, WORK, PROJECT, START, END, native, digest, read_json, sleeve


def run(model):
    a,b = pd.to_datetime([START,END],utc=True)
    if model=='dual':
        base,trial=[read_json(RESULTS/f'{m}_5bp_20260101.json') for m in ('old','dual')]
        if not all(x['return_pct']>y['return_pct'] for x,y in zip(trial['years'],base['years'],strict=True)):
            raise ValueError('Development result does not qualify')
    cfg,_,_,_=native.setup('evaluation','four','quality',5)
    cfg.update(strategy='DelayedOld' if model=='old' else 'DelayedDual',strategy_path=str(HERE))
    files=[Path(__file__)]+[HERE/f for f in ('DelayedComparison.py','DelayedBasis.py','latency_wallet.py','RecoveryOnly.py','DualOnly.py','basis.py','dual_plan.json')]
    sig={p.name:digest(p) for p in files}
    key=RESULTS/f'{model}_5bp_20261201_delay60.json'
    with patch.multiple(native,setup=lambda *args:(cfg,None,a,b),receipt=lambda *args:key,CACHE=WORK,
                        signature=lambda:sig,CapacityReplay=DelayHourly,sleeve=sleeve):
        native.run('evaluation','four','v2',5)
    book=read_json(key)
    df=pd.read_parquet(PROJECT/book['directory']/'trades.parquet')
    times=pd.DatetimeIndex(df.open_date).as_unit('s').asi8
    if not len(times) or not ((times%3600)==60).all():
        raise ValueError('A delayed order did not fill at the required minute')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',choices=('old','dual'))
    run(p.parse_args().model)
