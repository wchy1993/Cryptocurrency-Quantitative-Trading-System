"""Fund both rules on a pre-study period or 39 other contracts omitted from development."""
import argparse
import json
from unittest.mock import patch

import pandas as pd

from replay_long import HERE, PROJECT, RESULTS, WORK, SharedCapacity, digest, native, read_json, sleeve
from locations import EARLY, FRESH, REFERENCE
from pullback_refinement import REFINEMENTS


def run(rule, cohort):
    cfg, _, _, _ = native.setup('evaluation', 'four', 'quality', 5)
    if cohort == 'early':
        mapped = EARLY
        pairs = [p for p in REFERENCE if (mapped/'data/futures'/(
            p.replace('/', '_').replace(':', '_')+'-1h-futures.feather')).is_file()]
        start, end = '2021-12-01', '2023-12-01'
    else:
        mapped = FRESH
        pools = read_json(HERE.parent/'short_v4/results/fresh_members.json')['pools']
        pairs = pools['fresh_c'] + pools['fresh_d']
        assert len(set(pairs)) == len(pairs) == 39 and not set(pairs).intersection(REFERENCE)
        start, end = '2024-01-01', '2026-12-01'
    if rule != 'original' and cohort == 'outside':
        lock = read_json(HERE/'nominee.json')
        assert lock['rule'] == rule and all(digest(PROJECT/k)==v for k,v in lock['model_sha256'].items())
    cfg.update(strategy='RefinedCohort' if rule in REFINEMENTS else 'CohortLong', strategy_path=str(HERE), pullback_rule=rule,
               datadir=str(mapped/'data'), h04_minute_cache=str(mapped/'minutes'))
    cfg['exchange']['pair_whitelist'] = pairs
    a,b = pd.to_datetime([start,end],utc=True)
    key = RESULTS/f'{rule}_{cohort}_5bp.json'
    deps = [HERE/'cohort.py', HERE/'CohortLong.py', HERE/'OptimizedLong.py', HERE/'LongOnly.py',
            PROJECT/'user_data/strategies/pullback_policy.py']
    if rule in REFINEMENTS:
        deps.extend([HERE/'RefinedCohort.py',PROJECT/'user_data/strategies/pullback_refinement.py'])
    sig = {f.name:digest(f) for f in deps}
    sig.update(cohort=cohort, rule=rule, dates=[start,end], pairs=pairs)
    # Use the full exchange specs for the pinned original contracts, or the
    # independent archive's contract specs for the other 39.
    exchange = native.pinned_exchange if cohort=='early' else native.replay_pool.exchange_for
    with patch.multiple(native, setup=lambda *unused:(cfg,mapped,a,b), receipt=lambda *unused:key,
                        CACHE=WORK, signature=lambda:sig, CapacityReplay=SharedCapacity, sleeve=sleeve,
                        pinned_exchange=exchange):
        native.run('evaluation','four','v2',5)
    result=read_json(key)
    trades=pd.read_parquet(PROJECT/result['directory']/'trades.parquet')
    assert not trades.is_short.any() and trades.enter_tag.eq('grid_box_long').all()
    assert set(trades.pair).issubset(pairs) and not trades.is_open.any()
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rule')
    parser.add_argument('cohort',choices=('early','outside'))
    args=parser.parse_args()
    run(args.rule,args.cohort)
