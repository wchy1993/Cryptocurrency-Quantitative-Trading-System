"""Replay the first complete three days after the primary window using the same frozen engine."""
from unittest.mock import patch

import numpy as np
import pandas as pd

import case
from common import REFERENCE, RESULTS, STRATEGY, WORK, MappedMinutes, digest, read_json, save_json, stem


def run():
    root=WORK.parent/'ranking'/'december'
    sources=read_json(root/'sources.json')
    lock=read_json(RESULTS/'selection.json')
    if digest(STRATEGY)!=lock['strategy_sha256'] or digest(case.HERE/'case.py')!=lock['native_runner_sha256']:
        raise ValueError('Changed strategy or native runner')
    for pair in REFERENCE:
        for suffix in ('1m-futures','1h-futures','1h-mark','1h-funding_rate'):
            rel='data/futures/'+stem(pair)+'-'+suffix+'.feather'
            if digest(root/rel)!=sources['files'][rel]:
                raise ValueError(f'Fresh history differs from its verified source: {rel}')
        tape=pd.read_feather(root/'data'/'futures'/(stem(pair)+'-1m-futures.feather'))
        folder=root/'minutes'/stem(pair)
        np.testing.assert_array_equal(np.load(folder/'time.npy'),pd.DatetimeIndex(tape.date).as_unit('s').asi8)
        np.testing.assert_array_equal(np.load(folder/'ohlcv.npy'),tape[['open','high','low','close','volume']].to_numpy())
    dates=[sources['start'][:10],sources['end_exclusive'][:10]]
    chosen=lock['chosen']
    checks={}
    # Supply only the requested dates, immutable data and their memory map.
    # Wallets, callback chain, strategy classes and all fills use case.native.
    with patch.dict(case.DATES,december=dates), patch.object(case,'pool_inputs',return_value=(REFERENCE,None,root/'data')), \
            patch.object(case,'PoolMinutes',return_value=MappedMinutes(root/'minutes')):
        for key,setup,exit_rule in [('quality','quality','published'),('new',chosen['setup'],chosen['exit'])]:
            record=case.native('december','fixed50',setup,exit_rule)
            checks[key]=dict(ledger_sha256=record['ledger_sha256'],metrics=record['metrics']['full'])
    output=dict(dates=dates,source_sha256=digest(root/'sources.json'),wallets=checks)
    save_json(RESULTS/'december.json',output)
    return output


if __name__=='__main__':
    print(run())
