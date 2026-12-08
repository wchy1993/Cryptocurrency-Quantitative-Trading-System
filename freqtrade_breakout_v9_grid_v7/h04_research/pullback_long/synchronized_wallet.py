"""Replay the entire calendar while holding cash until the closed batch can actually publish."""
import argparse
from unittest.mock import patch
import numpy as np
import pandas as pd

from replay_long import HERE, PROJECT, RESULTS, WORK, START, END, SharedCapacity, digest, native, read_json, sleeve
from locations import save_json


def schedule(cfg):
    root=PROJECT/'research/h04_deep/data/futures'
    closed=pd.date_range(pd.Timestamp(START,tz='UTC')-pd.Timedelta(hours=1),
                         pd.Timestamp(END,tz='UTC')-pd.Timedelta(hours=2),freq='h')
    pairs=cfg['exchange']['pair_whitelist']
    eligible=np.ones(len(closed),dtype=bool)
    for pair in pairs:
        filename=pair.replace('/','_').replace(':','_')+'-1h-futures.feather'
        hours=pd.DatetimeIndex(pd.read_feather(root/filename,columns=['date']).date)
        eligible &= closed.isin(hours)
    out=WORK/'strict_all50_closed_hour.parquet'
    pd.DataFrame({'eligible':eligible},index=closed).to_parquet(out)
    save_json(RESULTS/'all50_membership.json',dict(hours=len(closed),complete_hours=int(eligible.sum()),
        first_order_time=(closed[eligible][0]+pd.Timedelta(hours=1)).isoformat(),sha256=digest(out)))


def run(rule):
    cfg,_,_,_=native.setup('evaluation','four','quality',5)
    if rule=='prepare':
        return schedule(cfg)
    source=WORK/'strict_all50_closed_hour.parquet'
    files=[HERE/'synchronized_wallet.py',HERE/'SynchronizedLong.py',HERE/'LongOnly.py',source]
    if rule!='original':
        lock=read_json(HERE/'nominee.json')
        assert lock['rule']==rule and all(digest(PROJECT/k)==v for k,v in lock['model_sha256'].items())
        files.extend([HERE/'nominee.json',HERE/'RefinedLong.py',PROJECT/'user_data/strategies/pullback_refinement.py'])
    cfg.update(strategy='SynchronizedLong' if rule=='original' else 'SynchronizedRefinedLong',strategy_path=str(HERE),
               closed_batch_schedule=str(source),pullback_rule=rule)
    a,b=pd.to_datetime([START,END],utc=True)
    sig={p.name:digest(p) for p in files}
    key=RESULTS/f'{rule}_all50ready_5bp.json'
    with patch.multiple(native, setup=lambda *args:(cfg,None,a,b), receipt=lambda *args:key,
                        CACHE=WORK, signature=lambda:sig, CapacityReplay=SharedCapacity,sleeve=sleeve):
        native.run('evaluation','four','v2',5)
    receipt=read_json(key)
    ledger=pd.read_parquet(PROJECT/receipt['directory']/'trades.parquet')
    eligible=pd.read_parquet(source).iloc[:,0]
    assert eligible.reindex(pd.DatetimeIndex(ledger.open_date)-pd.Timedelta(hours=1)).eq(True).all()
    assert ledger.enter_tag.eq('grid_box_long').all() and not ledger.is_short.any()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rule')
    run(parser.parse_args().rule)
