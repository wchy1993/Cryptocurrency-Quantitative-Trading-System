"""Start fresh untouched-asset test wallets after completion of BOTH model and profile selection."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
from unittest.mock import patch

import wallet
from paths import HERE,RESULTS,WINDOWS,WORK,read_json,save_json


def single(pool,scope,profile):
    # Reuse the entire original external engine and exchange. Substitute only
    # the timerange and receipt destination, leaving the 32-month wallets intact.
    key=wallet.receipt('forward',pool,scope,profile)
    with patch.dict(wallet.DATES,external=WINDOWS['forward']),patch.object(wallet,'receipt',return_value=key):
        r=wallet.native('external',pool,scope,profile)
    cfg=read_json(WORK/r['directory']/'config.json')
    if cfg['timerange']!='-'.join(d.replace('-','') for d in WINDOWS['forward']):
        raise ValueError('Forward wallet date mismatch')


def run(workers):
    chosen=read_json(RESULTS/'selection.json')['chosen']
    jobs=[(p,*v) for p in ('outside_a','outside_b') for v in (('quality','original'),('v1','original'),(chosen['scope'],chosen['profile']))]
    def launch(job):
        log=WORK/'logs'/('forward_'+'_'.join(job)+'.log')
        with log.open('w',encoding='utf8') as stream:
            subprocess.run([sys.executable,'-X','utf8',str(HERE/'forward.py'),'--case',*job],stdout=stream,stderr=subprocess.STDOUT,check=True)
        print('Verified forward',*job,flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(launch,jobs))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',nargs=3)
    parser.add_argument('--workers',type=int,default=2)
    a=parser.parse_args()
    if a.case:
        single(*a.case)
    else:
        run(a.workers)
