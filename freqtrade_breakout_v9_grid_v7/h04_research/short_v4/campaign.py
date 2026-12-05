"""Stage funded development, freeze one policy, then run published and reserved evaluations."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse
import os
import subprocess
import sys
import numpy as np
from locations import *
from wallet4 import case_path, engine_hashes, rulefile


def batch(cases,jobs):
    logs=CACHE/'logs'
    logs.mkdir(parents=True,exist_ok=True)
    def one(case):
        stage,pool,rule,bps=case
        name=case_path(*case).stem
        env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
        with (logs/(name+'.log')).open('w',encoding='utf-8') as output:
            code=subprocess.call([sys.executable,'-X','utf8',str(HERE/'wallet4.py'),stage,pool,rule,str(bps)],
                          cwd=PROJECT,stdout=output,stderr=subprocess.STDOUT,env=env)
        return name,code
    failed=[]
    with ThreadPoolExecutor(max_workers=jobs) as threads:
        for f in as_completed([threads.submit(one,c) for c in cases]):
            name,code=f.result()
            print(name,code,flush=True)
            if code: failed.append(name)
    if failed:
        raise RuntimeError('Failed wallets: '+', '.join(failed))


def select():
    shortlist=read_json(RESULTS/'screen.json')['shortlist']
    order=[]
    for name in shortlist:
        comparisons=[]
        for pool in ('fixed50','daily30'):
            bench=read_json(case_path('develop',pool,'quality',5))
            mine=read_json(case_path('develop',pool,name,5))
            if mine['engine']!=engine_hashes() or bench['engine']!=mine['engine']:
                raise ValueError('Development uses different wallet engines')
            for x,y in zip(mine['halves'],bench['halves']):
                comparisons.append(dict(pool=pool,from_utc=x['start'],return_difference=x['return_pct']-y['return_pct'],
                       dd_difference=x['hourly_drawdown_pct']-y['hourly_drawdown_pct']))
        gains=[r['return_difference'] for r in comparisons]
        order.append(dict(name=name,wins_risk=sum(r['return_difference']>0 and r['dd_difference']<=0 for r in comparisons),
                wins=sum(v>0 for v in gains),worst=min(gains),median=float(np.median(gains)),comparisons=comparisons))
    order.sort(key=lambda r:(r['wins_risk'],r['wins'],r['worst'],r['median']),reverse=True)
    chosen=next(row for row in read_json(HERE/'menu.json') if row['name']==order[0]['name'])
    record=dict(rule=chosen,development=order,engine=engine_hashes(),screen_sha256=digest(RESULTS/'screen.json'),
                selection_code=digest(Path(__file__)))
    if (RESULTS/'selection.json').exists() and read_json(RESULTS/'selection.json')!=record:
        raise ValueError('Existing evaluation selection differs')
    save_json(rulefile(),chosen)
    save_json(RESULTS/'selection.json',record)
    print('Selected',chosen,flush=True)
    return chosen['name']


def develop(jobs):
    policies=read_json(RESULTS/'screen.json')['shortlist']
    batch([('develop',pool,v,5) for pool in ('fixed50','daily30') for v in ('quality',*policies)],jobs)
    select()


def evaluate(jobs):
    name=read_json(RESULTS/'selection.json')['rule']['name']
    batch([('evaluation',p,name,b) for b in (0,5,10) for p in ('fixed50','daily30','daily40','outside_a','outside_b') if b!=10 or p=='fixed50'],jobs)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['develop','select','evaluate','fresh','portfolio'])
    p.add_argument('--jobs',type=int,default=3)
    a=p.parse_args()
    if a.stage=='develop': develop(a.jobs)
    elif a.stage=='select': select()
    elif a.stage=='evaluate': evaluate(a.jobs)
    else:
        name=read_json(RESULTS/'selection.json')['rule']['name']
        if a.stage=='portfolio':
            batch([('evaluation','four',name,0)],a.jobs)
        else:
            batch([('evaluation',p,v,b) for p in ('fresh_c','fresh_d') for b in (0,5) for v in (name,'quality','v2')],a.jobs)
