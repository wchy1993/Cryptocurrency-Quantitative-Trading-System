"""Separate the effect of limiting entry times from the effect of forcing an exit."""
import argparse
from pathlib import Path
from unittest.mock import patch
import pandas as pd

from wallet import HERE, RESULTS, WORK, START, END, native, SharedCapacity, digest, read_json, sleeve


def run(model):
    cfg, _, _, _ = native.setup('evaluation','four','quality',5)
    a,b = pd.to_datetime([START,END],utc=True)
    clock = WORK/'quiet_5bp.parquet'
    cfg.update(strategy_path=str(HERE), recovery_quiet_hours=str(clock), basis_selection=str(HERE/'basis_selection.json'))
    names = {'old':'IdleEntryOld','basis':'IdleEntryBasis','dual':'IdleEntryDual','protect':'IdleEntryProtected'}
    cfg['strategy'] = names[model]
    files = [clock,Path(__file__)] + [HERE/f for f in ('IdleEntry.py','RecoveryOnly.py','quiet.py','basis_selection.json','BasisOnly.py','basis.py','DualOnly.py','ProtectedContinuation.py')]
    if model=='protect':
        lock = HERE/'protected_selection.json'
        selection = read_json(lock)
        if not selection['eligible']:
            raise ValueError('No qualified protective exit')
        cfg.update(protection_trail_atr=selection['distance'], protection_stall=selection['stall'])
        model=f"protect{selection['distance']}_{int(selection['stall'])}"
        files.append(lock)
    if model=='dual':
        base,trial=[read_json(RESULTS/f'{s}_5bp_20260101.json') for s in ('old','dual')]
        if not all(y['return_pct']>b0['return_pct'] for y,b0 in zip(trial['years'],base['years'],strict=True)):
            raise ValueError('No qualified dual signal')
    sig={p.name:digest(p) for p in files}
    key=RESULTS/f'{model}_5bp_20261201_entryidle.json'
    with patch.multiple(native,setup=lambda *args:(cfg,None,a,b),receipt=lambda *args:key,CACHE=WORK,
                        signature=lambda:sig,CapacityReplay=SharedCapacity,sleeve=sleeve):
        native.run('evaluation','four','v2',5)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',choices=('old','basis','dual','protect'))
    run(parser.parse_args().model)
