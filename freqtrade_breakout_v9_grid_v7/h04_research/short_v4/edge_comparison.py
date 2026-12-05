"""Seal a descriptive audit and launch bounded native comparison jobs."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime,timezone
from pathlib import Path

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
RESULTS=HERE/'results'
CACHE=PROJECT/'research/h04_deep/short_v4'

def digest(file):
    with file.open('rb') as data:
        return hashlib.file_digest(data,'sha256').hexdigest()

def seal():
    path=RESULTS/'edge_comparison_freeze.json'
    state=dict(protocol=digest(HERE/'edge_comparison_plan.json'),weights=digest(RESULTS/'edge_weights.json'),
               decision=digest(RESULTS/'edge_decision.json'),members=digest(RESULTS/'edge_members.json'),
               runner=digest(HERE/'edge_full_wallet.py'))
    if path.exists():
        old=json.loads(path.read_bytes())
        if any(old.get(k)!=v for k,v in state.items()):raise ValueError('The comparison seal is already fixed')
        return
    if any(list((RESULTS/folder).glob('cohort_*')) for folder in ('edge_final','edge_comparison')):
        raise ValueError('External strategy results existed before registration')
    receipt=dict(**state,registered_utc=datetime.now(timezone.utc).isoformat(),new_market_results_at_freeze=0)
    path.write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')

def cases(part):
    prior=[(p,'edge_gate',b) for p in ('fixed50','daily30','daily40','outside_a','outside_b')
           for b in ((0,5,10) if p=='fixed50' else (0,5))]
    external=[(p,s,b) for b in (5,0) for p in ('cohort_e','cohort_f') for s in ('edge_gate','quality','v2')]
    return {'main':prior,'external':external,'outside':[c for c in reversed(prior) if c[0].startswith('outside_')],
            'all':prior+external}[part]

def run(part,jobs):
    seal()
    if part=='seal':return
    logs=CACHE/'edge_logs'
    logs.mkdir(parents=True,exist_ok=True)
    def one(case):
        p,s,b=case
        label=f'{p}_{s}_{b}bp'
        with (logs/(label+'.log')).open('w',encoding='utf-8') as f:
            code=subprocess.call([sys.executable,'-X','utf8',str(HERE/'edge_full_wallet.py'),p,s,str(b),'--comparison'],
                    cwd=PROJECT,env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'},
                    stdout=f,stderr=subprocess.STDOUT)
        return label,code
    with ThreadPoolExecutor(max_workers=jobs) as exe:
        errors=[]
        for fut in as_completed([exe.submit(one,c) for c in cases(part)]):
            name,code=fut.result()
            print(name,code,flush=True)
            if code:errors.append(name)
    if errors:raise RuntimeError('Failed comparisons: '+', '.join(errors))

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('part',choices=('seal','main','external','outside','all'))
    cli.add_argument('--jobs',type=int,default=2)
    args=cli.parse_args()
    run(args.part,args.jobs)
