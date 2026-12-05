"""Decide whether the new edge model earns an independent market test."""
from locations import *
from risk_wallet import FINAL


def run():
    scores=read_json(RESULTS/'edge_validation.json')
    basis=read_json(FINAL)
    anchor=next(r for r in basis['ranking'] if r['name']=='half_model')['pools']
    pools={}
    for p in ('fixed50','daily30'):
        x=read_json(RESULTS/'edge_cases'/f'develop_{p}_5bp.json')['full']
        bench=anchor[p]
        pools[p]=dict(full=x,minimum_return=max(bench['v2_return'],bench['quality_return']),maximum_drawdown=bench['dd'],
                      beats_return=x['return_pct']>max(bench['quality_return'],bench['v2_return']),
                      contains_drawdown=x['hourly_drawdown_pct']<=bench['dd'])
    passed=scores['passed'] and all(r['beats_return'] and r['contains_drawdown'] for r in pools.values())
    output=dict(passed=passed,validation=scores,pools=pools,weights=digest(RESULTS/'edge_weights.json'),plan=digest(HERE/'edge_plan.json'))
    save_json(RESULTS/'edge_decision.json',output)
    print('Qualified',passed,pools,flush=True)


if __name__=='__main__':run()
