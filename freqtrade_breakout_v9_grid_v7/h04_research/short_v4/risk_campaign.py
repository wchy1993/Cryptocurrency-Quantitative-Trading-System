"""Freeze one economically admissible replacement before opening the reserved markets."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import os,subprocess,sys
import numpy as np
from locations import *
from submission import select as initial_nomination
from union_wallet import POLICY,LOCK,case as union_case
from entry_wallet import ENTRY_LOCK,receipt
from risk_wallet import FINAL,HALF,path,seal
from wallet4 import case_path


def batch(cases,jobs):
    folder=CACHE/'final_logs'
    folder.mkdir(parents=True,exist_ok=True)
    def worker(case):
        stage,pool,name,bps=case
        runner='risk_wallet.py' if name in (HALF,POLICY) else 'entry_wallet.py'
        label=f'{stage}_{pool}_{name}_{bps}bp'
        with (folder/(label+'.log')).open('w',encoding='utf-8') as log:
            code=subprocess.call([sys.executable,'-X','utf8',str(HERE/runner),stage,pool,name,str(bps)],cwd=PROJECT,
                        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT)
        return label,code
    failed=[]
    with ThreadPoolExecutor(max_workers=jobs) as group:
        for f in as_completed([group.submit(worker,c) for c in cases]):
            name,code=f.result()
            print(name,code,flush=True)
            if code: failed.append(name)
    if failed:raise ValueError('Failed native wallets: '+', '.join(failed))


def choose():
    initial_nomination()
    first=read_json(LOCK)
    clock=first['clock']
    exit_name=read_json(RESULTS/'selection.json')['rule']['name']
    archive=read_json(RESEARCH/'short_v3/results/comparison.json')['panels']
    ranking=[]
    for name in (clock,POLICY,HALF):
        pools={}
        for p in ('fixed50','daily30'):
            control=read_json(case_path('develop',p,'quality',5))['full']
            # These two consecutive annual periods come from one continuing V2
            # wallet, so their compounded return is the 2-year development return.
            v2=archive[p]['v2']['5']['years'][:2]
            v2_return=100*(v2[-1]['end_equity']/v2[0]['initial_equity']-1)
            if name==HALF:file=path('develop',p,HALF,5)
            elif name==POLICY:file=union_case('develop',p,5)
            elif name=='base':file=case_path('develop',p,exit_name,5)
            else:file=receipt('develop',p,name,5)
            metrics=read_json(file)['full']
            leaf=dict(return_pct=metrics['return_pct'],dd=metrics['hourly_drawdown_pct'],
                      quality_return=control['return_pct'],quality_dd=control['hourly_drawdown_pct'],v2_return=v2_return)
            leaf['uplift']=metrics['return_pct']-max(v2_return,control['return_pct'])
            leaf['dd_ratio']=leaf['dd']/leaf['quality_dd']
            pools[p]=leaf
        ranking.append(dict(name=name,pools=pools,qualified=all(v['uplift']>0 for v in pools.values()),
                       worst_risk_ratio=max(v['dd_ratio'] for v in pools.values()),worst_uplift=min(v['uplift'] for v in pools.values())))
    eligible=sorted((r for r in ranking if r['qualified']),key=lambda r:(r['worst_risk_ratio'],-r['worst_uplift']))
    name=eligible[0]['name'] if eligible else first['name']
    lock=dict(name=name,ranking=ranking,development_qualified=bool(eligible),initial_nominee=first['name'],
              risk_engine=seal(),initial_seal=digest(LOCK),fresh=digest(RESULTS/'fresh_members.json'))
    if FINAL.exists() and read_json(FINAL)!=lock:raise ValueError('Final submission has changed')
    save_json(FINAL,lock)
    print('Final submission',name,flush=True)


def evaluate(jobs):
    choose()
    n=read_json(FINAL)['name']
    cases=[('fixed50',n,0),('fixed50',n,5),('fresh_c',n,5),('fresh_d',n,5)]
    for p in ('outside_a','outside_b','daily30','daily40','fresh_c','fresh_d','daily50','daily60'):
        for b in (0,5):
            cases.extend((p,v,b) for v in ((n,'quality','v2') if p.startswith('fresh_') else (n,)))
    cases.extend([('fixed50',n,10),('four',n,0)])
    batch([('evaluation',p,v,b) for p,v,b in dict.fromkeys(cases)],jobs)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['develop','select','evaluate','past'])
    parser.add_argument('--jobs',type=int,default=3)
    a=parser.parse_args()
    if a.stage=='develop':batch([('develop',p,HALF,5) for p in ('fixed50','daily30')],a.jobs)
    elif a.stage=='select':choose()
    elif a.stage=='past':batch([('past',p,HALF,5) for p in ('prior','early')],a.jobs)
    else:evaluate(a.jobs)
