"""Replay the predefined development-year control on the selected entry family."""
import argparse
import sys

from paths import PROJECT,RESULTS,read_json,save_json
sys.path.append(str(PROJECT))
from h04_research.short_v2.study import run

def compare(workers):
    chosen=read_json(RESULTS/'selection.json')['chosen']
    other='model_balanced' if chosen['profile']=='rule_quick' else 'rule_quick'
    jobs=[('dev2',p,chosen['scope'],other) for p in ('daily30','daily40','daily50')]
    values=run(jobs,workers)
    out=dict(scope=chosen['scope'],chosen=chosen['profile'],control=other,
             pools={j[1]:z['metrics']['full'] for j,z in zip(jobs,values)})
    save_json(RESULTS/'ablation.json',out)
    return out

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=2)
    compare(cli.parse_args().workers)
