"""Fund the registered tier-specific alternatives using the unchanged native wallet."""
import argparse
from pathlib import Path
from unittest.mock import patch

from replay_long import HERE, PROJECT, RESULTS, WORK, END, STUDY_CUT, START, DelayHourly, SharedCapacity, digest, native, pd, read_json, sleeve
from pullback_refinement import REFINEMENTS


def run(rule, bps, end, delay=False, top=50):
    assert rule in REFINEMENTS
    cfg, _, _, _ = native.setup('evaluation','four','quality',bps)
    cfg.update(strategy='DelayedRefinedLong' if delay else 'RefinedLong',strategy_path=str(HERE),pullback_rule=rule)
    a,b=pd.to_datetime([START,end],utc=True)
    files=[Path(__file__),HERE/'LongOnly.py',HERE/'RefinedLong.py',PROJECT/'user_data/strategies/pullback_policy.py',
           PROJECT/'user_data/strategies/pullback_refinement.py']
    if end==END:
        lock=read_json(HERE/'nominee.json')
        assert lock['rule']==rule and all(digest(PROJECT/k)==v for k,v in lock['model_sha256'].items())
        files.append(HERE/'nominee.json')
    if delay:
        assert bps==5
        files.extend([HERE.parent/'recovery_complement/latency_wallet.py',HERE.parent/'recovery_complement/DelayedBasis.py'])
    if top!=50:
        ranks=WORK/'published50_prior_day_turnover.parquet'
        cfg.update(pullback_daily_ranks=str(ranks),pullback_top_n=top)
        files.append(ranks)
    key=RESULTS/f"{rule}_{bps}bp_{b:%Y%m%d}{'_delay60' if delay else ''}{'_top'+str(top) if top!=50 else ''}.json"
    sig={p.name:digest(p) for p in files}
    with patch.multiple(native, setup=lambda *args:(cfg,None,a,b), receipt=lambda *args:key, CACHE=WORK,
                        signature=lambda:sig, CapacityReplay=DelayHourly if delay else SharedCapacity, sleeve=sleeve):
        native.run('evaluation','four','v2',bps)
    result=read_json(key)
    trades=pd.read_parquet(PROJECT/result['directory']/'trades.parquet')
    assert len(trades) and not trades.is_short.any() and not trades.is_open.any() and trades.enter_tag.eq('grid_box_long').all()
    assert not delay or (pd.DatetimeIndex(trades.open_date).as_unit('s').asi8%3600==60).all()
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('rule',choices=REFINEMENTS)
    p.add_argument('bps',type=int,choices=(0,5))
    p.add_argument('--end',choices=(END,STUDY_CUT),default=END)
    p.add_argument('--delay',action='store_true')
    p.add_argument('--top',type=int,choices=(30,40,50),default=50)
    a=p.parse_args()
    run(a.rule,a.bps,a.end,a.delay,a.top)
