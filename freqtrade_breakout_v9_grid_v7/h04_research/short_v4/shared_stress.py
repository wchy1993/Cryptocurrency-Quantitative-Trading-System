"""Rerun the incumbent and nominee with a common whole-account market-volume budget."""
import argparse
from unittest.mock import patch
import pandas as pd
from freqtrade.optimize.backtesting import OPEN_IDX
import entry_wallet as native
from union_wallet import POLICY
from risk_wallet import HALF,FINAL,seal as risk_signature,strategy_name
from locations import *


class SharedCapacity(native.CapacityReplay):
    def _get_close_rate(self,row,trade,current_time,exit_,trade_dur):
        price=super()._get_close_rate(row,trade,current_time,exit_,trade_dur)
        if not trade.is_short and exit_.exit_type.value in ('stop_loss','trailing_stop_loss') and row[OPEN_IDX]<=trade.stop_loss:
            return min(price,float(row[OPEN_IDX]))
        return price


def run(name):
    if name not in ('quality','v2') and name!=read_json(FINAL)['name']:
        raise ValueError('Unselected replacement')
    cfg,mapped,a,b=native.setup('evaluation','four','quality',5)
    if name=='v2':
        cfg.update(strategy='H04ShortV2Portfolio',strategy_path=str(RESEARCH/'short_v2_portfolio'))
    elif name in (POLICY,HALF):
        cfg.update(strategy=strategy_name(name,True),strategy_path=str(HERE))
    elif name!='quality':
        cfg.update(strategy='ClockRotationPortfolio',strategy_path=str(HERE))
    key=RESULTS/'shared'/f'{name}_5bp.json'
    seal=dict(shared=digest(Path(__file__)),account=native.signature(),raw=risk_signature() if name in (POLICY,HALF) else None,
              config=cfg['strategy'],leakage='Use only past volume for sizing. Match all sleeves and collateral against shared minute capacity.')
    write=native.save_json
    old_sleeve=native.sleeve
    def group(tag):
        return 'Short rotation' if str(tag).startswith('cs1|') else old_sleeve(tag)
    def save(path,data):
        if path==key:
            data['policy']=name
            df=pd.read_parquet(PROJECT/data['directory']/'trades.parquet')
            df['sleeve']=df.enter_tag.map(group)
            data['sleeves']={s:dict(pnl=float(g.profit_abs.sum()),trades=len(g)) for s,g in df.groupby('sleeve')}
        return write(path,data)
    with patch.multiple(native,setup=lambda *args:(cfg,mapped,a,b),receipt=lambda *args:key,
                        signature=lambda:seal,CapacityReplay=SharedCapacity,save_json=save,sleeve=group):
        return native.run('evaluation','four',name,5)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    run(parser.parse_args().name)
