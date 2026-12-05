"""Use the identical four-sleeve capacity matcher for the final frozen risk profile."""
from unittest.mock import patch
import pandas as pd
from locations import *
import entry_wallet as native
from risk_wallet import FINAL,HALF,seal,strategy_name
from union_wallet import POLICY
from shared_stress import SharedCapacity


def run():
    name=read_json(FINAL)['name']
    cfg,mapped,a,b=native.setup('evaluation','four','quality',5)
    cfg.update(strategy=strategy_name(name,True) if name in (POLICY,HALF) else 'ClockRotationPortfolio',strategy_path=str(HERE))
    key=RESULTS/'shared'/f'{name}_5bp.json'
    signatures=dict(shared=digest(HERE/'shared_stress.py'),account=native.signature(),raw=seal(),config=cfg['strategy'],
                    leakage='Use only past volume for sizing. Match all sleeves and collateral against shared minute capacity.')
    write=native.save_json
    category=native.sleeve
    def group(tag):
        return 'Short rotation' if str(tag).startswith('cs1|') else category(tag)
    def save(file,record):
        if file==key:
            trades=pd.read_parquet(PROJECT/record['directory']/'trades.parquet')
            record['sleeves']={s:dict(trades=len(g),pnl=float(g.profit_abs.sum())) for s,g in trades.groupby(trades.enter_tag.map(group))}
        return write(file,record)
    with patch.multiple(native,setup=lambda *args:(cfg,mapped,a,b),receipt=lambda *args:key,
                        signature=lambda:signatures,CapacityReplay=SharedCapacity,save_json=save,sleeve=group):
        return native.run('evaluation','four',name,5)


if __name__=='__main__':run()
