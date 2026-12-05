"""Apply a single predefined joint-policy adapter to the same native wallet experiment."""
import argparse
from unittest.mock import patch
import pandas as pd

import entry_wallet as native
from locations import *
from paths_v3 import check_v2

POLICY='quality_plus_model'
LOCK=RESULTS/'submission.json'


class UnionCapacity(native.CapacityReplay):
    def install(self,strategy,minutes,quality,extra_bps):
        # Both independent branches pass the native stake cap. The incumbent
        # also needs its exact-lot plan resized before confirmation.
        return super().install(strategy,minutes,quality=True,extra_bps=extra_bps)


def case(stage,pool,bps):
    return RESULTS/'union_cases'/f'{stage}_{pool}_{POLICY}_{bps}bp.json'


def signature():
    names=['union_plan.json','union_wallet.py','QualityModelSlot.py','UnionRotationResearch.py','UnionRotationPortfolio.py','submission.py']
    return {**native.signature(),**check_v2(),**{f:digest(HERE/f) for f in names},
            'V2 portfolio':digest(RESEARCH/'short_v2_portfolio/H04ShortV2Portfolio.py')}


def run(stage,pool,bps):
    if stage=='evaluation' and read_json(LOCK)['name']!=POLICY:
        raise ValueError('Only the development winner can enter evaluation')
    cfg,mapped,a,b=native.setup(stage,pool,'quality',bps)
    cfg.update(strategy='UnionRotationPortfolio' if pool=='four' else 'UnionRotationResearch',strategy_path=str(HERE))
    key=case(stage,pool,bps)
    seals=signature()
    if stage=='evaluation' and seals!=read_json(LOCK)['union_sources']:
        raise ValueError('The union sources have changed since selection')
    write=native.save_json

    def save(path,value):
        if path==key:
            value['policy']=POLICY
            ledger=pd.read_parquet(PROJECT/value['directory']/'trades.parquet')
            belongs=ledger.enter_tag.str.startswith(('quality_rotation','cs1|'))
            if pool!='four' and not belongs.all():
                raise ValueError('Unexpected short strategy')
            value['short_contribution']={label:dict(trades=int(len(part)),pnl=float(part.profit_abs.sum()))
                    for label,part in ledger[belongs].groupby(ledger.loc[belongs,'enter_tag'].str.startswith('cs1|').map({True:'model',False:'quality'}))}
            if set(value['short_contribution'])!={'quality','model'}:
                raise ValueError('Joint policy excluded one of its branches')
        return write(path,value)
    # Inject the experiment inputs at the configuration boundary. Passing the model
    # role selects the shared, tag-agnostic short-only accounting checks. All fill,
    # wallet, funding and valuation code runs unchanged in its own worker process.
    incumbent_sleeve=native.sleeve
    def group(tag):
        return 'Short rotation' if str(tag).startswith('cs1|') else incumbent_sleeve(tag)
    with patch.multiple(native,setup=lambda *args:(cfg,mapped,a,b),receipt=lambda *args:key,signature=lambda:seals,
                        CapacityReplay=UnionCapacity,save_json=save,sleeve=group):
        return native.run(stage,pool,'v2',bps)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['develop','past','evaluation'])
    p.add_argument('pool')
    p.add_argument('bps',type=int)
    a=p.parse_args()
    run(a.stage,a.pool,a.bps)
