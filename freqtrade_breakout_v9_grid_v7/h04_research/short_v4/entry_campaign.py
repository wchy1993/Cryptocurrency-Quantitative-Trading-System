"""Keep development comparisons and reserved markets temporally separate."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import subprocess
import sys
import numpy as np

from locations import *
from entry_wallet import ENTRY_LOCK, ENTRY_PLAN, ENTRY_RULE, receipt, signature
from wallet4 import case_path


def batch(cases,jobs):
    logdir=CACHE/'clock_logs'
    logdir.mkdir(parents=True,exist_ok=True)
    def one(case):
        stage,pool,name,bps=case
        key=receipt(*case).stem
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
        with (logdir/(key+'.log')).open('w',encoding='utf-8') as log:
            code=subprocess.call([sys.executable,'-X','utf8',str(HERE/'entry_wallet.py'),stage,pool,name,str(bps)],
                                 cwd=PROJECT,env=env,stdout=log,stderr=subprocess.STDOUT)
        return key,code
    failures=[]
    with ThreadPoolExecutor(max_workers=jobs) as group:
        for f in as_completed([group.submit(one,c) for c in cases]):
            name,code=f.result()
            print(name,code,flush=True)
            if code: failures.append(name)
    if failures:
        raise ValueError('Wallets failed: '+', '.join(failures))


def develop(jobs):
    profiles=read_json(ENTRY_PLAN)['profiles']
    selected=read_json(RESULTS/'selection.json')['rule']['name']
    pools=('fixed50','daily30')
    batch([('develop',p,n,5) for n in profiles if n!='base' for p in pools],jobs)
    ranked=[]
    for name in profiles:
        delta=[]
        for pool in pools:
            bench=read_json(case_path('develop',pool,'quality',5))
            trial=read_json(case_path('develop',pool,selected,5) if name=='base' else receipt('develop',pool,name,5))
            for x,y in zip(trial['halves'],bench['halves']):
                delta.append(dict(pool=pool,from_utc=x['start'],ret=x['return_pct']-y['return_pct'],
                                  dd=x['hourly_drawdown_pct']-y['hourly_drawdown_pct']))
        ups=[x['ret'] for x in delta]
        ranked.append(dict(name=name,wins_risk=sum(x['ret']>0 and x['dd']<=0 for x in delta),wins=sum(x>0 for x in ups),
                           worst=min(ups),median=float(np.median(ups)),blocks=delta))
    ranked.sort(key=lambda r:(r['wins_risk'],r['wins'],r['worst'],r['median']),reverse=True)
    names=[r['name'] for r in ranked[:2]]
    save_json(RESULTS/'entry_shortlist.json',dict(shortlist=names,development=ranked,engine=signature()))
    batch([('past',p,n,5) for n in ('quality',*names) for p in ('prior','early')],jobs)
    finalists=[]
    for name in names:
        edges=[]
        for pool in ('prior','early'):
            bench=read_json(receipt('past',pool,'quality',5))
            trial=read_json(receipt('past',pool,name,5))
            edges.extend([x['return_pct']-y['return_pct'] for x,y in zip(trial['years'],bench['years'])])
        if len(edges)!=3: raise ValueError('Expected three preceding annual comparisons')
        finalists.append(dict(name=name,past_annual_uplift=edges,positive=sum(v>0 for v in edges)))
    finalists.sort(key=lambda f:-f['positive'])
    name=finalists[0]['name']
    rule=dict(name=name,parameters=profiles[name])
    lock=dict(name=name,rule=rule,past=finalists,engine=signature(),shortlist_sha=digest(RESULTS/'entry_shortlist.json'))
    if ENTRY_LOCK.exists() and read_json(ENTRY_LOCK)!=lock:
        raise ValueError('Existing evaluation profile differs')
    save_json(ENTRY_RULE,rule)
    save_json(ENTRY_LOCK,lock)
    print('Sealed',name,flush=True)


def evaluate(jobs,part):
    name=read_json(ENTRY_LOCK)['name']
    if part=='known':
        cases=[('evaluation',p,name,b) for b in (0,5,10) for p in ('fixed50','daily30','daily40','outside_a','outside_b') if b!=10 or p=='fixed50']
    elif part=='fresh':
        cases=[('evaluation',p,v,b) for b in (0,5) for p in ('fresh_c','fresh_d') for v in (name,'quality','v2')]
    else:
        cases=[('evaluation','four',name,0)]
    batch(cases,jobs)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['develop','known','fresh','four'])
    parser.add_argument('--jobs',type=int,default=3)
    args=parser.parse_args()
    if args.stage=='develop':
        develop(args.jobs)
    else:
        evaluate(args.jobs,args.stage)
