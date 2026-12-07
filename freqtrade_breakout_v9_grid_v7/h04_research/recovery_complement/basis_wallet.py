"""Reconstruct the frozen dislocation nominee with the same native matcher as Recovery."""
import argparse
from pathlib import Path
from unittest.mock import patch
import pandas as pd

from wallet import HERE, RESULTS, WORK, PROJECT, START, END, native, SharedCapacity, digest, read_json, sleeve


def evaluate(bps, quiet=False):
    a,b = pd.to_datetime([START,END],utc=True)
    cfg, _, _, _ = native.setup('evaluation','four','quality',bps)
    rule = HERE/'basis_selection.json'
    selected = read_json(rule)
    if not all(digest(HERE/f)==v for f,v in selected['sources'].items()):
        raise ValueError('The post-development candidate changed')
    cfg.update(strategy='BasisOnly',strategy_path=str(HERE),basis_selection=str(rule))
    files=[rule,HERE/'BasisOnly.py',HERE/'basis.py',HERE/'quiet.py',HERE/'RecoveryOnly.py',Path(__file__)]
    if quiet:
        calendar=WORK / f'quiet_{bps}bp.parquet'
        cfg['recovery_quiet_hours']=str(calendar)
        files.append(calendar)
    key=RESULTS/f"basis_{bps}bp_20261201{'_quiet' if quiet else ''}.json"
    signature={p.name:digest(p) for p in files}
    with patch.multiple(native,setup=lambda *args:(cfg,None,a,b),receipt=lambda *args:key, CACHE=WORK,
                        signature=lambda:signature, CapacityReplay=SharedCapacity, sleeve=sleeve):
        native.run('evaluation','four','v2',bps)
    record=read_json(key)
    trades=pd.read_parquet(PROJECT/record['directory']/'trades.parquet')
    if trades.is_open.any() or not trades.enter_tag.str.startswith('recovery_').all() or not len(trades):
        raise ValueError('Unexpected trade in independent fourth wallet')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bps',type=int,choices=(0,5))
    p.add_argument('--quiet',action='store_true')
    args=p.parse_args()
    evaluate(args.bps,args.quiet)
