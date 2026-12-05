"""Select only on the two historical development years, then replay an immutable model and rule."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import subprocess
import sys

from paths import CHOICE,HERE,MODEL,RESULTS,RULES,STRATEGY,WORK,digest,read_json,save_json
from wallet import receipt


def run(jobs,workers):
    def launch(job):
        logs=WORK/'logs'
        logs.mkdir(parents=True,exist_ok=True)
        log=logs/('_'.join(job)+'.log')
        with log.open('w',encoding='utf8') as stream:
            r=subprocess.run([sys.executable,'-X','utf8',str(HERE/'wallet.py'),*job],stdout=stream,stderr=subprocess.STDOUT)
        if r.returncode:
            raise RuntimeError(f'Wallet failed {job}: {log}')
        result=read_json(receipt(*job))
        print('Verified',*job,result['metrics']['full']['trades'],flush=True)
        return result
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(launch,jobs))


def develop(workers):
    first=list(product(['dev1'],['fixed50'],RULES['signals'],RULES['profiles']))
    rows=run(first,workers)
    stage1=[]
    for job,r in zip(first,rows):
        info=r['metrics']['full']
        stage1.append(dict(scope=job[2],profile=job[3],trades=info['trades'],
                           worst_half=min(v['stressed_pct'] for v in r['metrics']['halves'].values()),
                           annual_score=info['stressed_pct']-.5*info['dd_pct'],ledger=r['ledger_sha256']))
    stage1.sort(key=lambda v:(v['worst_half'],v['annual_score']),reverse=True)
    finalists=[]
    seen=set()
    for row in stage1:
        if row['trades']>=24 and row['ledger'] not in seen:
            finalists.append(row)
            seen.add(row['ledger'])
        if len(finalists)==4:
            break
    if not finalists:
        raise ValueError('Insufficiently traded development profiles')
    save_json(RESULTS/'development1.json',dict(all=stage1,finalists=finalists))
    pools=('daily30','daily40','daily50')
    jobs=[('dev2',p,v['scope'],v['profile']) for v in finalists for p in pools]
    second=run(jobs,workers)
    stage2=[]
    for candidate in finalists:
        group={j[1]:r['metrics']['full'] for j,r in zip(jobs,second) if tuple(j[2:])==(candidate['scope'],candidate['profile'])}
        stage2.append(dict(scope=candidate['scope'],profile=candidate['profile'],pools=group,
            minimum=min(v['trades'] for v in group.values()),
            worst_score=min(v['stressed_pct']-v['dd_pct'] for v in group.values()),
            worst_stress=min(v['stressed_pct'] for v in group.values()),
            mean_win=sum(v['win_pct'] or 0 for v in group.values())/len(pools)))
    stage2.sort(key=lambda r:(r['minimum']>=15,r['worst_score'],r['worst_stress'],r['mean_win']),reverse=True)
    if stage2[0]['minimum']<15:
        raise ValueError('No finalist qualifies on the development pools')
    chosen={k:stage2[0][k] for k in ('scope','profile')}
    lock=dict(chosen=chosen,development2=stage2,model_sha256=digest(MODEL),strategy_sha256=digest(STRATEGY),
              protocol_sha256=digest(HERE/'protocol.json'),wallet_sha256=digest(HERE/'wallet.py'),
              ledgers={'_'.join(j):r['ledger_sha256'] for j,r in [*zip(first,rows),*zip(jobs,second)]})
    file=RESULTS/'selection.json'
    if file.is_file() and read_json(file)!=lock:
        raise ValueError('Previously sealed decision differs')
    save_json(CHOICE,chosen)
    save_json(file,lock)
    print('Frozen',chosen,flush=True)


def validate(stage,workers):
    chosen=read_json(RESULTS/'selection.json')['chosen']
    pair=(chosen['scope'],chosen['profile'])
    if stage=='main':
        jobs=[(stage,p,*pair) for p in ('daily30','daily40','fixed50','fixed30','fixed40','daily50','fixed60','daily60')]
    else:
        jobs=[(stage,p,*v) for p in ('outside_a','outside_b') for v in (('quality','original'),('v1','original'),pair)]
    run(jobs,workers)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('step',choices=['develop','main','external'])
    cli.add_argument('--workers',type=int,choices=range(1,7),default=4)
    a=cli.parse_args()
    if a.step=='develop':
        develop(a.workers)
    else:
        validate(a.step,a.workers)
