"""Matched funded accounts for the original long sleeve and frozen research nominees."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'recovery_complement'))
from wallet import PROJECT, START, END, native, SharedCapacity, digest, read_json, sleeve
from latency_wallet import DelayHourly

RESULTS = HERE/'results'
WORK = PROJECT/'research/h04_deep/pullback_long'
STUDY_CUT = '2026-01-01'


def evaluate(rule, bps, delay=False, end=END, top=50):
    RESULTS.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    a,b = pd.to_datetime([START,end],utc=True)
    cfg, _, _, _ = native.setup('evaluation','four','quality',bps)
    files = [Path(__file__),HERE/'LongOnly.py']
    if rule=='original':
        cls = 'DelayedLong' if delay else 'LongOnly'
    else:
        from pullback_policy import PROFILES
        if rule not in PROFILES:
            raise ValueError(f'Unknown pullback profile {rule}')
        cls = 'DelayedOptimizedLong' if delay else 'OptimizedLong'
        cfg['pullback_rule'] = rule
        files += [HERE/'OptimizedLong.py', PROJECT/'user_data/strategies/pullback_policy.py']
        if end==END:
            lock = HERE/'nominee.json'
            saved = read_json(lock)
            if saved['rule']!=rule or any(digest(PROJECT/f)!=v for f,v in saved['model_sha256'].items()):
                raise ValueError('Only an unchanged development nominee can use the last eleven months')
            files.append(lock)
    cfg.update(strategy=cls,strategy_path=str(HERE))
    if delay:
        if bps!=5:
            raise ValueError('Latency checks use the stressed wallet')
        files.extend([HERE/'DelayedLong.py',HERE.parent/'recovery_complement/latency_wallet.py',
                      HERE.parent/'recovery_complement/DelayedBasis.py'])
    if top!=50:
        ranks = WORK/'published50_prior_day_turnover.parquet'
        cfg.update(pullback_daily_ranks=str(ranks),pullback_top_n=top)
        files.append(ranks)
    key = RESULTS/f"{rule}_{bps}bp_{b:%Y%m%d}{'_delay60' if delay else ''}{'_top'+str(top) if top!=50 else ''}.json"
    sig = {p.name:digest(p) for p in files}
    with patch.multiple(native, setup=lambda *args:(cfg,None,a,b), receipt=lambda *args:key, CACHE=WORK,
                        signature=lambda:sig, CapacityReplay=DelayHourly if delay else SharedCapacity, sleeve=sleeve):
        native.run('evaluation','four','v2',bps)
    rec = read_json(key)
    df = pd.read_parquet(PROJECT/rec['directory']/'trades.parquet')
    if not len(df) or df.is_open.any() or df.is_short.any() or not df.enter_tag.eq('grid_box_long').all():
        raise ValueError('Invalid isolated pullback wallet')
    if delay and not (pd.DatetimeIndex(df.open_date).as_unit('s').asi8%3600==60).all():
        raise ValueError('Wrong delayed execution time')
    return rec


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rule')
    parser.add_argument('bps',type=int,choices=(0,5))
    parser.add_argument('--delay',action='store_true')
    parser.add_argument('--end',choices=(STUDY_CUT,END),default=END)
    parser.add_argument('--top',type=int,choices=(30,40,50),default=50)
    args=parser.parse_args()
    evaluate(args.rule,args.bps,args.delay,args.end,args.top)
