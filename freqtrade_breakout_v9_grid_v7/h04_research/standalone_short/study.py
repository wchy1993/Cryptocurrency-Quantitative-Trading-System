"""Run the registered time-ordered selection and then the independent tests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import re
import subprocess
import sys

from common import HERE, PROTOCOL, RESULTS, STRATEGY, WORK, digest, read_json, save_json
from case import receipt
from stage_data import build


def run(jobs,workers):
    def launch(job):
        stage,pool,setup,exit_rule=job
        logdir=WORK/'logs'
        logdir.mkdir(parents=True,exist_ok=True)
        log=logdir/('_'.join(job)+'.log')
        cmd=[sys.executable,'-X','utf8',str(HERE/'case.py'),*job]
        with log.open('w',encoding='utf-8') as stream:
            process=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT)
        if process.returncode:
            raise RuntimeError(f'Native replay failed for {job}: {log}')
        r=read_json(receipt(*job))
        if r['specification']['stage']!=stage:
            raise ValueError('Wrong evidence window')
        print('Verified',*job,flush=True)
        return r
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(launch,jobs))


def develop(workers):
    build()
    first=list(product(['dev1'],['fixed50'],PROTOCOL['setups'],PROTOCOL['exits']))
    book=run(first,workers)
    table=[]
    for (_,_,setup,exit_rule),result in zip(first,book):
        m=result['metrics']
        table.append(dict(setup=setup,exit=exit_rule,trades=m['full']['trades'],
                          worst_half=min(s['stressed_pct'] for s in m['halves'].values()),
                          annual=m['full']['stressed_pct']))
    table.sort(key=lambda x:(x['trades']>=25,x['worst_half'],x['annual']),reverse=True)
    finalists=[]
    for row in table:
        if all(x['setup']!=row['setup'] for x in finalists):
            finalists.append(row)
        if len(finalists)==3:
            break
    save_json(RESULTS/'development_1.json',dict(profiles=table,finalists=finalists))
    second=[('dev2',p,r['setup'],r['exit']) for r in finalists for p in ('daily30','daily40','daily50')]
    result=run(second,workers)
    table2=[]
    for i,row in enumerate(finalists):
        group={p: result[i*3+j]['metrics']['full'] for j,p in enumerate(('daily30','daily40','daily50'))}
        vals=[s['stressed_pct'] for s in group.values()]
        table2.append(dict(setup=row['setup'],exit=row['exit'],pools=group,worst=min(vals),
                           avg=sum(vals)/len(vals),min_trades=min(s['trades'] for s in group.values())))
    table2.sort(key=lambda r:(r['min_trades']>=15,r['worst'],r['avg']),reverse=True)
    chosen={key:table2[0][key] for key in ('setup','exit')}
    lock=dict(chosen=chosen,development=table2,protocol_sha256=digest(HERE/'protocol.json'),
              strategy_sha256=digest(STRATEGY),native_runner_sha256=digest(HERE/'case.py'),
              dev1_sha256=digest(RESULTS/'development_1.json'),
              ledgers={r['directory']:r['ledger_sha256'] for r in [*book,*result]})
    decision=RESULTS/'selection.json'
    if decision.exists():
        def fingerprint(record):
            # An independently repeated run has a new temporary directory but
            # must reproduce every logical wallet and its complete trade file.
            return dict(record,ledgers={re.sub(r'_[a-z0-9_]{8}$','',Path(k).name):v
                                        for k,v in record['ledgers'].items()})
        if fingerprint(read_json(decision))!=fingerprint(lock):
            raise ValueError('The frozen decision differs from this development run')
    else:
        save_json(decision,lock)
    save_json(STRATEGY.with_name('confirmed_short_rule.json'),chosen)
    print('Frozen',chosen,flush=True)


def validate(workers,window='all'):
    lock=read_json(RESULTS/'selection.json')
    chosen=lock['chosen']
    if (digest(STRATEGY)!=lock['strategy_sha256'] or digest(HERE/'protocol.json')!=lock['protocol_sha256']
        or digest(HERE/'case.py')!=lock['native_runner_sha256'] or
        read_json(STRATEGY.with_name('confirmed_short_rule.json'))!=chosen):
        raise ValueError('Independent test requires the unchanged frozen source and rule')
    primary=['fixed30','daily30','fixed40','daily40','fixed50','daily50','fixed60','daily60']
    jobs=[('main',p,chosen['setup'],chosen['exit']) for p in primary] if window in ('all','main') else []
    if window in ('all','early'):
        jobs.extend(('early',p,s,e) for p in ('fixed50','daily30') for s,e in
                    [('quality','published'),(chosen['setup'],chosen['exit'])])
    run(jobs,workers)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step',choices=('develop','validate'))
    parser.add_argument('--jobs',type=int,choices=range(1,7),default=3)
    parser.add_argument('--window',choices=('all','main','early'),default='all')
    args=parser.parse_args()
    if args.step=='develop':
        develop(args.jobs)
    else:
        validate(args.jobs,args.window)
