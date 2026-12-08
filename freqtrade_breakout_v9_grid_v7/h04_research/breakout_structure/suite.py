"""Reproduce independent funded wallets, each in a fresh Freqtrade process."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
WORK = PROJECT / 'research/h04_deep/breakout_structure'


def run_one(case):
    profile, window = case
    log = WORK / f'{profile}_{window}.log'
    environment = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    print('Starting', profile, window, flush=True)
    with log.open('w', encoding='utf-8') as stream:
        result = subprocess.run([sys.executable, '-X', 'utf8', '-u', str(HERE/'extended.py'), profile, window],
                                cwd=PROJECT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'{profile} {window} failed. See {log}.')
    print('Completed', profile, window, flush=True)


def main():
    from freqtrade.configuration.directory_operations import create_userdata_dir
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', nargs='+', help='profile/window')
    parser.add_argument('--jobs', type=int, default=1, choices=(1, 2, 3))
    args = parser.parse_args()
    cases = [tuple(case.split('/')) for case in args.cases]
    profiles = [*json.loads((HERE/'protocol.json').read_text())['profiles'], json.loads((HERE/'extension.json').read_text())['name']]
    if len(set(cases)) != len(cases) or any(len(c) != 2 or c[0] not in ['original', *profiles] for c in cases):
        parser.error('Expected unique profile/window pairs')
    WORK.mkdir(parents=True, exist_ok=True)
    create_userdata_dir(str(PROJECT/'user_data'))
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run_one, cases))


if __name__ == '__main__':
    main()
