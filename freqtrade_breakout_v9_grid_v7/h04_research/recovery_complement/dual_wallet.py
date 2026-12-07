"""Test a fixed priority rule with a single common wallet, position limit and cooldown."""
import argparse
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from wallet import HERE, RESULTS, WORK, PROJECT, START, END, native, SharedCapacity, digest, read_json, sleeve


def run(bps, quiet, end):
    a, b = pd.to_datetime([START,end], utc=True)
    cfg, _, _, _ = native.setup('evaluation','four','quality',bps)
    cfg.update(strategy='DualOnly', strategy_path=str(HERE))
    files = [Path(__file__)] + [HERE/f for f in ('DualOnly.py','dual_plan.json','RecoveryOnly.py','basis.py',
                                                  'quiet.py','basis_selection.json')]
    if end == END:
        base, trial = [read_json(RESULTS/f'{s}_5bp_20260101.json') for s in ('old','dual')]
        if any(t['return_pct'] <= c['return_pct'] for t,c in zip(trial['years'], base['years'], strict=True)):
            raise ValueError('Both development years must improve before final evaluation')
    if quiet:
        path = WORK/f'quiet_{bps}bp.parquet'
        cfg['recovery_quiet_hours'] = str(path)
        files.append(path)
    sig = {p.name:digest(p) for p in files}
    key = RESULTS/f"dual_{bps}bp_{b:%Y%m%d}{'_quiet' if quiet else ''}.json"
    with patch.multiple(native, setup=lambda *args:(cfg,None,a,b), receipt=lambda *args:key, CACHE=WORK,
                        signature=lambda:sig, CapacityReplay=SharedCapacity, sleeve=sleeve):
        native.run('evaluation','four','v2',bps)
    book = read_json(key)
    df = pd.read_parquet(PROJECT/book['directory']/'trades.parquet')
    if not len(df) or df.is_open.any() or not df.enter_tag.str.startswith('recovery_').all():
        raise ValueError('Invalid one-slot ledger')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bps', type=int, choices=(0,5))
    p.add_argument('--end', choices=('2026-01-01',END), default=END)
    p.add_argument('--quiet', action='store_true')
    args = p.parse_args()
    run(args.bps, args.quiet, args.end)
