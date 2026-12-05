"""A separately reserved historical year after discovery of the native stop callback error."""
import argparse
from unittest.mock import patch

import case
import prepare_early
from common import HERE, RESULTS, STRATEGY, WORK, MappedMinutes, default_source, digest, read_json, save_json, utc

# Fixed before this year's returns were computed. The shortlist, risk, exits and
# selection protocol are exactly those registered for the main experiment.
WARM,START,END=map(utc,('2020-10-01','2020-12-01','2021-12-01'))
ROOT=WORK/'prior_year'
EVIDENCE=RESULTS/'prior_year'


def prepare():
    with patch.multiple(prepare_early,EARLY=ROOT,RESULTS=EVIDENCE,FIRST=WARM,START=START,END=END):
        prepare_early.prepare(default_source())


def check():
    manifest=read_json(EVIDENCE/'early_inputs.json')
    lock=read_json(RESULTS/'selection.json')
    if digest(STRATEGY)!=lock['strategy_sha256'] or digest(HERE/'case.py')!=lock['native_runner_sha256']:
        raise ValueError('Changed native runner or strategy since development')
    selected=lock['chosen']
    scores={}
    dates=[START.strftime('%Y-%m-%d'),END.strftime('%Y-%m-%d')]
    with patch.dict(case.DATES,prior=dates), patch.object(case,'pool_inputs',return_value=(manifest['pairs'],None,ROOT/'data')), \
            patch.object(case,'PoolMinutes',return_value=MappedMinutes(ROOT/'minutes')):
        for name,s,e in [('quality','quality','published'),('new',selected['setup'],selected['exit'])]:
            r=case.native('prior','fixed50',s,e)
            scores[name]=dict(metrics=r['metrics']['full'],volume=r['volume'],
                              ledger_sha256=r['ledger_sha256'],directory=r['directory'])
    a,b=scores['quality']['metrics'],scores['new']['metrics']
    out=dict(dates=dates,markets=len(manifest['pairs']),wallets=scores,selection_sha256=digest(RESULTS/'selection.json'),
             inputs_sha256=digest(EVIDENCE/'early_inputs.json'),
             beats_and_stress_positive=b['return_pct']>a['return_pct'] and b['stressed_pct']>0,has20=b['trades']>=20)
    save_json(EVIDENCE/'comparison.json',out)
    print(out,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('step',choices=['prepare','check'])
    if cli.parse_args().step=='prepare':
        prepare()
    else:
        check()
