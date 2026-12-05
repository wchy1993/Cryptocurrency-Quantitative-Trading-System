"""Funded development validation of the pre-2022-12 cost-aware entry gate."""
import argparse
from unittest.mock import patch
import entry_wallet as native
from locations import *
from risk_wallet import seal
from union_wallet import UnionCapacity


def run(pool):
    if pool not in ('fixed50','daily30'):raise ValueError('Not a registered development pool')
    cfg,mapped,a,b=native.setup('develop',pool,'quality',5)
    cfg.update(strategy='EdgeGateResearch',strategy_path=str(HERE))
    key=RESULTS/'edge_cases'/f'develop_{pool}_5bp.json'
    hashes={**seal(),**{f:digest(HERE/f) for f in ('edge_plan.json','expected_short_edge.py','fit_edge.py',
                          'EdgeGateResearch.py','edge_wallet.py')},'weights':digest(RESULTS/'edge_weights.json')}
    write=native.save_json
    def save(file,record):
        if file==key:record['policy']='edge_gate'
        return write(file,record)
    with patch.multiple(native,setup=lambda *args:(cfg,mapped,a,b),receipt=lambda *args:key,signature=lambda:hashes,
                        CapacityReplay=UnionCapacity,save_json=save):
        return native.run('develop',pool,'v2',5)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('pool')
    run(p.parse_args().pool)
