"""Run or resume the native comparisons. Each wallet runs in a separate process."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys

from pool_evaluation import DEV_POOLS, evaluate, select
from inputs import HERE, POOLS, PROTOCOL, WORK
from replay_pool import receipt


def run_case(case):
    pool,variant = case
    command = [sys.executable,'-X','utf8',str(HERE/'replay_pool.py'),pool,variant]
    # The replay validates code and market hashes even on a cache hit.
    path = WORK/f'{pool}_{variant}.log'
    if receipt(pool,variant).exists():
        subprocess.run(command,check=True,stdout=subprocess.DEVNULL)
    else:
        with path.open('w',encoding='utf-8') as stream:
            result = subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'Native replay failed for {pool} {variant}; see {path}')
    print(f'Complete {pool} {variant}',flush=True)


def suite(jobs):
    if not (WORK/'manifest.json').exists():
        from inputs import prepare_extra
        prepare_extra()
    development = [(p,v) for v in ('original',*PROTOCOL['variants']) for p in DEV_POOLS]
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        list(executor.map(run_case,development))
    decision = select()
    chosen = decision['selected']
    print(f'Frozen using first 24 months only: {chosen}',flush=True)
    validation = [(p,v) for p in POOLS if p not in DEV_POOLS for v in ('original',chosen)]
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        list(executor.map(run_case,validation))
    print(evaluate()['criteria'],flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,choices=(1,2,3),default=2)
    suite(parser.parse_args().jobs)
