"""Reproduce source data and side-by-side short-rotation turnover comparisons."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from math import isclose
import os
from pathlib import Path
from shutil import copy2
import subprocess
import sys
from tempfile import TemporaryDirectory
from turnover_inputs import HERE,OUT,PARENT,ROOT,SIZES,read_json


def replay(command, log, target, group):
    recorded = read_json(target) if target.is_file() else None
    books = ('trades.parquet', 'rotation_fills.jsonl', 'hourly_equity.parquet', 'summary.json')
    if recorded is None or all((ROOT / recorded['directory'] / book).is_file() for book in books):
        with (nullcontext(subprocess.DEVNULL) if recorded else log.open('w', encoding='utf-8')) as output:
            subprocess.run(command, check=True, stdout=output, stderr=None if recorded else subprocess.STDOUT)
        return

    # A cloned report contains the economic receipts but not this machine's raw ledgers.
    # Preserve the published receipt until the independent native replay reconciles.
    with TemporaryDirectory(prefix='.rebuild-', dir=target.parent) as temporary:
        staging = Path(temporary)
        membership = OUT / (group + '_membership.json')
        copy2(membership, staging / membership.name)
        env = dict(os.environ, ROTATION_RESERVE_RESULTS=str(staging))
        with log.open('w', encoding='utf-8') as output:
            subprocess.run(command, check=True, env=env, stdout=output, stderr=subprocess.STDOUT)
        receipt = staging / 'cases' / target.name
        regenerated = read_json(receipt)
        for period in ('full', 'test'):
            for metric in ('trades', 'wins', 'return_pct', 'max_hourly_dd_pct', 'mean_stress5_R'):
                expected, actual = recorded[period][metric], regenerated[period][metric]
                if expected == actual:
                    continue
                if expected is None or actual is None or not isclose(expected, actual, rel_tol=1e-7, abs_tol=1e-7):
                    raise ValueError(f'Rebuilt {target.name} differs from the published {period} {metric}')
        receipt.replace(target)


def main(groups,workers):
    chosen=read_json(PARENT/'results'/'selection.json')['selected']
    def run(case):
        group,n,v=case
        command=([sys.executable,'-X','utf8',str(HERE/'liquidity_replay.py'),group,str(n)]
                 if v=='persistent_liquidity' else
                 [sys.executable,'-X','utf8',str(HERE/'volume_replay.py'),group,str(n),v])
        path=ROOT/f'{group}_{n}_{v}.log'
        target=OUT/'cases'/f'{group}_{n}_{v}.json'
        try:
            replay(command, path, target, group)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f'Failed {group} top {n} {v}; see {path}') from error
        print(f'Verified {group} top {n} {v}',flush=True)
    jobs=[(g,n,v) for g in groups for n in SIZES for v in ('original',chosen,'persistent_liquidity')]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(run,jobs))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('groups',nargs='+',choices=('reserve_fixed','reserve_daily'))
    a.add_argument('--jobs',choices=(1,2,3),type=int,default=2)
    args=a.parse_args()
    main(args.groups,args.jobs)
