"""Run all prespecified development arms or the single frozen continuation nominee."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from wallet import HERE, RESULTS, WORK, PROJECT, START, END, native, SharedCapacity, digest, read_json, sleeve


def net_expectancy(book):
    df = pd.read_parquet(PROJECT / book['directory'] / 'trades.parquet').sort_values('close_date')
    equity_at_trade = 3000. + df.profit_abs.cumsum().shift(fill_value=0.)
    rel = df.profit_abs / equity_at_trade
    return float(rel.mean()), float(rel[rel > 0].mean() / -rel[rel < 0].mean())


def evaluate(distance, stall, bps, end, quiet=False):
    cfg, _, _, _ = native.setup('evaluation', 'four', 'quality', bps)
    cfg.update(strategy='ProtectedContinuation', strategy_path=str(HERE), protection_trail_atr=distance,
               protection_stall=bool(stall))
    a, b = pd.to_datetime([START, end], utc=True)
    files = [Path(__file__), HERE/'ProtectedContinuation.py', HERE/'RecoveryOnly.py', HERE/'quiet.py',
             HERE/'continuation_plan.json']
    if end == END:
        lock = HERE/'protected_selection.json'
        choice = read_json(lock)
        if (distance, bool(stall)) != (choice['distance'], choice['stall']) or not choice['eligible']:
            raise ValueError('Only the frozen, development-qualified continuation may be evaluated')
        if any(digest(HERE/f) != sha for f, sha in choice['sources'].items()):
            raise ValueError('Continuation source changed after selection')
        files.append(lock)
    if quiet:
        path = WORK / f'quiet_{bps}bp.parquet'
        cfg['recovery_quiet_hours'] = str(path)
        files.append(path)
    sig = {p.name:digest(p) for p in files}
    key = RESULTS / f"protect{distance}_{int(stall)}_{bps}bp_{b:%Y%m%d}{'_quiet' if quiet else ''}.json"
    with patch.multiple(native, setup=lambda *args:(cfg,None,a,b), receipt=lambda *args:key,
                        CACHE=WORK, signature=lambda:sig, CapacityReplay=SharedCapacity, sleeve=sleeve):
        native.run('evaluation', 'four', 'v2', bps)
    book = read_json(key)
    df = pd.read_parquet(PROJECT / book['directory'] / 'trades.parquet')
    if not len(df) or df.is_open.any() or not df.enter_tag.str.startswith('recovery_').all():
        raise ValueError('Missing or foreign positions in single-slot replay')
    return book


def select():
    lock = HERE/'protected_selection.json'
    if lock.exists():
        raise ValueError('Nominee already selected')
    base = read_json(RESULTS/'old_5bp_20260101.json')
    baseline = np.array([x['return_pct'] for x in base['years']])
    rows = []
    for distance in (1, 2):
        for stall in (False, True):
            book = read_json(RESULTS/f'protect{distance}_{int(stall)}_5bp_20260101.json')
            annual = [y['return_pct'] for y in book['years']]
            expectancy, payoff = net_expectancy(book)
            rows.append(dict(distance=distance, stall=stall, returns=annual, eligible=bool(np.all(annual > baseline)),
                             expectancy=expectancy, payoff=payoff, trades=book['full']['trades']))
    best = max(rows, key=lambda r:(r['eligible'], r['expectancy'], r['payoff']))
    summary = dict(**best, development=rows, baseline=list(baseline), end_exclusive='2026-01-01',
                   sources={f:digest(HERE/f) for f in ('protected_wallet.py', 'ProtectedContinuation.py', 'continuation_plan.json')})
    lock.write_text(json.dumps(summary, indent=2)+'\n', encoding='utf8')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('development','select','evaluation'))
    p.add_argument('--distance', type=int, choices=(1,2))
    p.add_argument('--stall', action='store_true')
    p.add_argument('--quiet', action='store_true')
    p.add_argument('--bps', type=int, choices=(0,5), default=5)
    args = p.parse_args()
    if args.mode == 'select':
        select()
    elif args.mode == 'development':
        evaluate(args.distance, args.stall, 5, '2026-01-01')
    else:
        choice = read_json(HERE/'protected_selection.json')
        evaluate(choice['distance'], choice['stall'], args.bps, END, args.quiet)
