"""Supply auxiliary BTC history when the independent trade list excludes BTC."""
import argparse
from contextlib import contextmanager
import importlib
from unittest.mock import patch

from inputs import BASE, HERE, POOLS, WORK, digest, read_json, save_json
from replay_pool import receipt, replay

BTC = 'BTC/USDT:USDT'


@contextmanager
def auxiliary_benchmark(pairs):
    if BTC in pairs:
        yield
        return
    # The dormant long sleeve computes a BTC context during Freqtrade startup.
    # Feed BTC only to that context builder. Neither the exchange whitelist nor
    # the rotation runtime's membership, breadth, candidates or weights change.
    name=BASE.get('box_math_module','long_signal_math')
    module=importlib.import_module('h04_priority_four.legacy.'+name)
    original=module.prepare_context
    def prepare(root,members,params):
        history=list(dict.fromkeys([*members,BTC]))
        return original(root,history,params)
    with patch.object(module,'prepare_context',prepare):
        yield


def run(pool,variant,timerange):
    key=receipt(pool,variant,timerange)
    proof=key.with_suffix('.context.json')
    observed=dict(whitelist=POOLS[pool],helper=digest(HERE/'native_pool.py'),informative_only=BTC)
    if BTC not in POOLS[pool] and key.is_file() and (not proof.is_file() or read_json(proof)!=observed):
        raise ValueError('Missing or changed benchmark-only context receipt')
    with auxiliary_benchmark(POOLS[pool]):
        replay(pool,variant,timerange)
    if BTC not in POOLS[pool]:
        save_json(proof,observed)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pool',choices=POOLS)
    parser.add_argument('variant',choices=('original','anchor','anchor_rebound'))
    parser.add_argument('--timerange',default='20231201-20261201')
    args=parser.parse_args()
    run(args.pool,args.variant,args.timerange)
