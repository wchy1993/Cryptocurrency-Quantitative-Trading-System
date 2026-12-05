"""Execute the nominated hybrid in a complete funded wallet at its specified risk."""
import argparse
from unittest.mock import patch
import pandas as pd
import entry_wallet as native
from locations import *
from union_wallet import POLICY, UnionCapacity, signature as union_signature

HALF='half_model'
FINAL=RESULTS/'final.json'


def seal():
    files=['risk_plan.json','risk_wallet.py','risk_campaign.py','HalfModelRotation.py','HalfModelResearch.py','HalfModelPortfolio.py']
    return {**union_signature(),**{f:digest(HERE/f) for f in files}}


def path(stage,pool,profile,bps):
    return RESULTS/'risk_cases'/f'{stage}_{pool}_{profile}_{bps}bp.json'


def strategy_name(profile,portfolio):
    prefix='HalfModel' if profile==HALF else 'UnionRotation'
    return prefix+('Portfolio' if portfolio else 'Research')


def run(stage,pool,profile,bps):
    if profile not in (HALF,POLICY):raise ValueError('Invalid risk profile')
    if stage=='evaluation':
        chosen=read_json(FINAL)
        if profile!=chosen['name'] or chosen['risk_engine']!=seal():raise ValueError('Risk profile is not the final submission')
    cfg,mapped,a,b=native.setup(stage,pool,'quality',bps)
    cfg.update(strategy=strategy_name(profile,pool=='four'),strategy_path=str(HERE))
    key=path(stage,pool,profile,bps)
    hashes=seal()
    write=native.save_json
    to_sleeve=native.sleeve
    def group(tag):
        return 'Short rotation' if str(tag).startswith('cs1|') else to_sleeve(tag)
    def save(filename,record):
        if filename==key:
            record['policy']=profile
            ledger=pd.read_parquet(PROJECT/record['directory']/'trades.parquet')
            short=ledger[ledger.enter_tag.str.startswith(('quality_rotation','cs1|'))]
            if pool!='four' and len(short)!=len(ledger):raise ValueError('Unexpected branch in one-slot wallet')
            record['short_contribution']={label:dict(trades=len(g),pnl=float(g.profit_abs.sum())) for label,g in
                    short.groupby(short.enter_tag.str.startswith('cs1|').map({True:'model',False:'quality'}))}
        return write(filename,record)
    with patch.multiple(native,setup=lambda *args:(cfg,mapped,a,b),receipt=lambda *args:key,signature=lambda:hashes,
                        CapacityReplay=UnionCapacity,save_json=save,sleeve=group):
        return native.run(stage,pool,'v2',bps)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['develop','past','evaluation'])
    p.add_argument('pool')
    p.add_argument('profile')
    p.add_argument('bps',type=int)
    a=p.parse_args()
    run(a.stage,a.pool,a.profile,a.bps)
