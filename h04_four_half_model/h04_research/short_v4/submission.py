"""Nominate one strategy using development data before testing genuinely new markets."""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from locations import *
from union_wallet import case as union_case, signature as union_signature, POLICY, LOCK
from entry_wallet import ENTRY_LOCK,receipt,signature
from wallet4 import case_path


def batch(cases,jobs):
    logs=CACHE/'joint_logs'
    logs.mkdir(parents=True,exist_ok=True)
    def one(case):
        program,stage,pool,name,bps=case
        runner='union_wallet.py' if program=='union' else 'entry_wallet.py'
        args=[stage,pool,*([name] if program!='union' else []),str(bps)]
        label='_'.join(map(str,case))
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
        with (logs/(label+'.log')).open('w',encoding='utf-8') as log:
            code=subprocess.call([sys.executable,'-X','utf8',str(HERE/runner),*args],
                                 cwd=PROJECT,env=env,stdout=log,stderr=subprocess.STDOUT)
        return label,code
    failures=[]
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        for f in as_completed([ex.submit(one,c) for c in cases]):
            label,code=f.result()
            print(label,code,flush=True)
            if code: failures.append(label)
    if failures:raise ValueError('Failed: '+', '.join(failures))


def select():
    chosen=read_json(ENTRY_LOCK)['name']
    exit_rule=read_json(RESULTS/'selection.json')['rule']['name']
    rows=[]
    for name in (chosen,POLICY):
        blocks=[]
        for pool in ('fixed50','daily30'):
            base=read_json(case_path('develop',pool,'quality',5))
            source=(union_case('develop',pool,5) if name==POLICY else
                    case_path('develop',pool,exit_rule,5) if name=='base' else receipt('develop',pool,name,5))
            trial=read_json(source)
            for t,b in zip(trial['halves'],base['halves']):
                blocks.append(dict(start=t['start'],pool=pool,ret=t['return_pct']-b['return_pct'],dd=t['hourly_drawdown_pct']-b['hourly_drawdown_pct']))
        returns=[i['ret'] for i in blocks]
        rows.append(dict(name=name,wins_risk=sum(i['ret']>0 and i['dd']<=0 for i in blocks),wins=sum(i>0 for i in returns),
                         worst=min(returns),median=float(np.median(returns)),blocks=blocks))
    rows.sort(key=lambda r:(r['wins_risk'],r['wins'],r['worst'],r['median']),reverse=True)
    lock=dict(name=rows[0]['name'],comparisons=rows,clock=chosen,clock_sources=signature(),
              union_sources=union_signature(),entry_lock=digest(ENTRY_LOCK),fresh_members=digest(RESULTS/'fresh_members.json'))
    if LOCK.exists() and lock!=read_json(LOCK):
        raise ValueError('Historical nomination changed')
    save_json(LOCK,lock)
    print('Nominated',lock['name'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['union_dev','union_past','select','known','fresh','four'])
    p.add_argument('--jobs',type=int,default=3)
    a=p.parse_args()
    if a.stage=='select':
        select()
    elif a.stage.startswith('union_'):
        stage='develop' if a.stage=='union_dev' else 'past'
        pools=('fixed50','daily30') if stage=='develop' else ('prior','early')
        batch([('union',stage,p,POLICY,5) for p in pools],a.jobs)
    else:
        lock=read_json(LOCK)
        n=lock['name']
        if not (lock['union_sources']==union_signature() and lock['clock_sources']==signature()):
            raise ValueError('Submission signature has changed')
        if a.stage=='known':
            cases=[(p,n,b) for b in (0,5,10) for p in ('fixed50','daily30','daily40','outside_a','outside_b') if b!=10 or p=='fixed50']
        elif a.stage=='four':
            cases=[('four',n,0)]
        else:
            cases=[(p,v,b) for b in (0,5) for p in ('fresh_c','fresh_d') for v in (n,'quality','v2')]
        batch([('union' if v==POLICY else 'clock','evaluation',p,v,b) for p,v,b in cases],a.jobs)
