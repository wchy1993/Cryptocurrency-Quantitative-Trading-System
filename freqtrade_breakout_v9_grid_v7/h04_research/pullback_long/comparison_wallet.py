"""A predeclared comparison of the simpler existing exit rule on new independent data."""
import argparse
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from replay_long import HERE, PROJECT, RESULTS, WORK, START, END, native, SharedCapacity, DelayHourly, digest, read_json, sleeve
from locations import PRIOR, HOLD, FRESH, REFERENCE


def run(rule, case):
    seal=read_json(HERE/'comparison_seal.json')
    assert rule in seal['rules'] and all(digest(PROJECT/k)==v for k,v in seal['model_sha256'].items())
    alt=rule!='original'
    mapped=None
    a,b=pd.to_datetime([START,END],utc=True)
    bps=0 if case=='published' else 5
    cfg,_,_,_=native.setup('evaluation','four','quality',bps)
    cls='RefinedLong' if alt else 'LongOnly'
    exchange=native.pinned_exchange
    if case in ('new40','prior27'):
        mapped=HOLD if case=='new40' else PRIOR
        root=mapped/'data/futures'
        symbols=sorted(f.name.removesuffix('-1h-futures.feather').replace('_USDT_USDT','/USDT:USDT') for f in root.glob('*-1h-futures.feather'))
        if case=='new40':
            previously_seen=read_json(HERE.parent/'short_v4/results/fresh_members.json')['pools']
            symbols=[p for p in symbols if p!='BTC/USDT:USDT']
            assert len(symbols)==40 and not set(symbols)&set(REFERENCE+previously_seen['fresh_c']+previously_seen['fresh_d'])
            b=pd.Timestamp('2026-08-01',tz='UTC')
            exchange=native.replay_pool.exchange_for
        else:
            assert len(symbols)==27 and set(symbols).issubset(REFERENCE)
            a,b=pd.to_datetime(['2020-12-01','2021-12-01'],utc=True)
        cfg['exchange']['pair_whitelist']=symbols
        cfg.update(datadir=str(mapped/'data'),h04_minute_cache=str(mapped/'minutes'))
        cls='RefinedCohort' if alt else 'CohortLong'
    elif case=='strict':
        cls='SynchronizedRefinedLong' if alt else 'SynchronizedLong'
        cfg.update(closed_batch_schedule=str(WORK/'strict_all50_closed_hour.parquet'))
    elif case=='restart':
        a=pd.Timestamp('2026-01-01',tz='UTC')
    elif case=='delay':
        cls='DelayedRefinedLong' if alt else 'DelayedLong'
    elif case in ('top30','top40'):
        cfg.update(pullback_daily_ranks=str(WORK/'published50_prior_day_turnover.parquet'),pullback_top_n=int(case[3:]))
    elif case not in ('stress','published'):
        raise ValueError(case)
    cfg.update(strategy=cls,strategy_path=str(HERE),pullback_rule=rule)
    folder=RESULTS/'confirmation'
    folder.mkdir(exist_ok=True)
    key=folder/f'{rule}_{case}.json'
    signature=dict(file=digest(Path(__file__)),lock=digest(HERE/'comparison_seal.json'),
                   rule=rule,case=case,pairs=cfg['exchange']['pair_whitelist'],dates=[a.isoformat(),b.isoformat()])
    with patch.multiple(native,setup=lambda *args:(cfg,mapped,a,b),receipt=lambda *args:key,
                        CACHE=WORK,signature=lambda:signature,CapacityReplay=DelayHourly if case=='delay' else SharedCapacity,
                        sleeve=sleeve,pinned_exchange=exchange):
        native.run('evaluation','four','v2',bps)
    result=read_json(key)
    df=pd.read_parquet(PROJECT/result['directory']/'trades.parquet')
    assert not df.is_short.any() and df.enter_tag.eq('grid_box_long').all() and not df.is_open.any()
    if case=='delay':
        assert (pd.DatetimeIndex(df.open_date).as_unit('s').asi8%3600==60).all()
    if case=='strict':
        complete=pd.read_parquet(cfg['closed_batch_schedule']).iloc[:,0]
        assert complete.reindex(pd.DatetimeIndex(df.open_date)-pd.Timedelta(hours=1)).eq(True).all()
    if case in ('top30','top40'):
        ranks=pd.read_parquet(cfg['pullback_daily_ranks'])
        assert all(ranks.at[t.open_date.floor('D'),t.pair]<=cfg['pullback_top_n'] for t in df.itertuples())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('rule');p.add_argument('case')
    a=p.parse_args()
    run(a.rule,a.case)
