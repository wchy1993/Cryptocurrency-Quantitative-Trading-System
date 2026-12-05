"""Run independent funded wallets in isolated Freqtrade processes."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
LOGS = ROOT/'research/h04_deep/short_v3/logs'
CASES = ([('v3','fixed50',0),('quality','fixed50',5),('v2','fixed50',0),('quality','fixed50',0)]
         + [('v3',p,0) for p in ('daily30','daily40','outside_a','outside_b')]
         + [(v,'fixed50',b) for b in (5,10) for v in ('v3','v2','quality') if (v,b)!=('quality',5)]
         + [(v,p,5) for p in ('outside_a','outside_b') for v in ('v3','v2','quality')])


def replay(case):
    v,p,b=case
    name=f'{v}_{p}_{b}bp'
    LOGS.mkdir(parents=True,exist_ok=True)
    with (LOGS/(name+'.log')).open('w', encoding='utf-8') as log:
        cmd=[sys.executable,'-X','utf8',str(HERE/'wallet_v3.py'),v,p,str(b)]
        code=subprocess.call(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                             env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
    return name,code


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=3)
    parser.add_argument('--skip-first-two',action='store_true')
    parser.add_argument('--daily-stress',action='store_true')
    args=parser.parse_args()
    cases=CASES[2:] if args.skip_first_two else CASES
    if args.daily_stress:
        cases=[(v,p,5) for p in ('daily30','daily40') for v in ('v3','quality','v2')]
    failed=[]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for future in as_completed([pool.submit(replay,case) for case in cases]):
            name,code=future.result()
            print(name,code,flush=True)
            if code:
                failed.append(name)
    if failed:
        raise SystemExit('failed: '+', '.join(failed))
