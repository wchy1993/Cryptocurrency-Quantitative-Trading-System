"""Replay the fixed edge model under its promotion or descriptive comparison protocol."""
import argparse
from unittest.mock import patch
import pandas as pd
from locations import *
import entry_wallet as native
from union_wallet import UnionCapacity
from shared_stress import SharedCapacity
from edge_markets import ROOT


def run(pool,name,bps,comparison=False):
    decision=read_json(RESULTS/'edge_decision.json')
    if decision['weights']!=digest(RESULTS/'edge_weights.json'):
        raise ValueError('Frozen model weights changed')
    if comparison:
        stamp=read_json(RESULTS/'edge_comparison_freeze.json')
        if (stamp['protocol']!=digest(HERE/'edge_comparison_plan.json') or stamp['weights']!=decision['weights']
                or stamp['decision']!=digest(RESULTS/'edge_decision.json') or stamp['runner']!=digest(Path(__file__))):
            raise ValueError('The supplementary comparison seal changed')
    elif not decision['passed']:
        raise ValueError('Development did not authorize independent-market evaluation')
    if name not in ('edge_gate','v2','quality'):raise ValueError('Unknown comparison strategy')
    new=pool in ('cohort_e','cohort_f')
    if pool.startswith(('fresh_','cohort_')) and not new:raise ValueError('The previous reserved pools are closed')
    src='v2' if name=='v2' else 'quality'
    cfg,mapped,a,b=native.setup('evaluation','fixed50' if new else pool,src,bps)
    extra={}
    if new:
        inputs=read_json(RESULTS/'edge_markets.json')
        schedule=ROOT/(pool+'.parquet')
        if digest(schedule)!=inputs['schedules'][pool] or digest(ROOT/'markets.json')!=inputs['markets']:
            raise ValueError('Point-in-time market data changed')
        cfg['exchange']['pair_whitelist']=read_json(RESULTS/'edge_members.json')['pools'][pool]
        cfg.update(datadir=str(ROOT/'data'))
        if name=='v2':cfg.update(short_rank_file=str(schedule),short_pool_size=1)
        else:cfg.update(turnover_schedule=str(schedule),turnover_top_n=1)
        mapped=ROOT
        extra={'market_inputs':digest(RESULTS/'edge_markets.json')}
    if name=='edge_gate':
        cfg.update(strategy='EdgeGatePortfolio' if pool=='four' else 'EdgeGateResearch',strategy_path=str(HERE))
    key=RESULTS/('edge_comparison' if comparison else 'edge_final')/f'{pool}_{name}_{bps}bp.json'
    check={**read_json(RESULTS/'edge_cases/develop_fixed50_5bp.json')['engine'],**extra,
           'decision':digest(RESULTS/'edge_decision.json'),'runner':digest(Path(__file__)),
           'shared':digest(HERE/'shared_stress.py'),'portfolio':digest(HERE/'EdgeGatePortfolio.py')}
    if comparison:check['comparison_freeze']=digest(RESULTS/'edge_comparison_freeze.json')
    write=native.save_json
    to_sleeve=native.sleeve
    def group(tag):
        return 'Short rotation' if str(tag).startswith('cs1|') else to_sleeve(tag)
    def save(file,record):
        if file==key:
            record['policy']=name
            if comparison:record['purpose']='descriptive_after_failed_development_admission'
            if new:
                dates=read_json(RESULTS/'edge_members.json')['active_from']
                ledger=pd.read_parquet(PROJECT/record['directory']/'trades.parquet')
                if not all(t.open_date>=pd.Timestamp(dates[t.pair]) for t in ledger.itertuples()):raise ValueError('Entry before admission')
        return write(file,record)
    cap=SharedCapacity if pool=='four' else UnionCapacity if name=='edge_gate' else native.CapacityReplay
    role=name if pool=='four' else 'v2' if name in ('v2','edge_gate') else 'quality'
    with patch.multiple(native,setup=lambda *args:(cfg,mapped,a,b),receipt=lambda *args:key,signature=lambda:check,
                        CapacityReplay=cap,save_json=save,sleeve=group):
        return native.run('evaluation',pool,role,bps)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('pool');p.add_argument('name');p.add_argument('bps',type=int)
    p.add_argument('--comparison',action='store_true')
    a=p.parse_args();run(a.pool,a.name,a.bps,a.comparison)
