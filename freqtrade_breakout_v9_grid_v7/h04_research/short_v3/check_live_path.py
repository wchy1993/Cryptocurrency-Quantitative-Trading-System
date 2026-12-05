"""Compare the strategy resolved by Freqtrade in dry mode to historical closed-candle decisions."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
from freqtrade.configuration import Configuration
from freqtrade.enums import RunMode
from freqtrade.resolvers import StrategyResolver

from paths_v3 import OUTPUT, PROJECT, REFERENCE, SOURCE, read_json, save_json, stem
from wallet_v3 import lock
from RegimeShortV3 import BRACKETS, volume_budget
from inputs import PoolMinutes


class Feed:
    def __init__(self):
        self.btc=None
        self.minute=None

    def current_whitelist(self):
        return list(REFERENCE)

    def get_pair_dataframe(self,pair,timeframe,candle_type):
        return self.minute if timeframe=='1m' else self.btc


def run():
    lock()
    cfg=Configuration.from_files([str(PROJECT/'config.regime-v3.paper.json')])
    cfg.update(runmode=RunMode.DRY_RUN,user_data_dir=PROJECT/'user_data',strategy_path=str(SOURCE.parent))
    paper=StrategyResolver.load_strategy(cfg)
    if (not cfg['dry_run'] or cfg['dry_run_wallet']!=3000 or cfg['max_open_trades']!=1 or
            not paper.can_short or paper.historical or not paper.order_types['stoploss_on_exchange']):
        raise ValueError('Paper strategy runtime is not the intended short-only wallet')
    feed=paper.dp=Feed()
    infos=paper.gather_informative_pairs()
    if len(infos)!=51 or {p for p,tf,_ in infos if tf=='1m'}!=set(REFERENCE):
        raise ValueError('Wrong live BTC benchmark or minute subscriptions')
    r=read_json(OUTPUT/'cases/v3_fixed50_0bp.json')
    folder=PROJECT/r['directory']
    data=read_json(folder/'config.json')['datadir']
    from pathlib import Path
    def hours(pair):
        x=pd.read_feather(Path(data)/'futures'/(stem(pair)+'-1h-futures.feather'))
        return x.loc[x.date.ge(pd.Timestamp('2023-11-01',tz='UTC'))].reset_index(drop=True)
    tape=PoolMinutes()
    btc=hours('BTC/USDT:USDT')
    ledger=pd.read_parquet(folder/'trades.parquet').sort_values('open_date')
    # Include one actual trade per calendar month and its preceding hour.
    selected=ledger.groupby(ledger.open_date.dt.strftime('%Y-%m')).first().reset_index(drop=True)
    counts=dict(prefix=0,traded=0,controls=0,finite_lookback=0,finite_signal_differences=0,volume_matches=0)
    for pair,items in selected.groupby('pair'):
        df=hours(pair)
        feed.btc=btc
        full=paper.populate_indicators(df.copy(),dict(pair=pair))
        times,bars=tape.arrays(pair)
        for t in items.itertuples():
            signal_time=t.open_date-pd.Timedelta(hours=1)
            i=int(df.date.searchsorted(signal_time))
            if full.entry_plan.iloc[i]!=t.enter_tag:
                raise ValueError(f'Historical entry differs from dry-mode signal for {pair}')
            for idx in (i,i-1):
                stamp=df.date.iloc[idx]
                feed.btc=btc.loc[btc.date.le(stamp)]
                closed=paper.populate_indicators(df.iloc[:idx+1].copy(),dict(pair=pair))
                got=closed.entry_plan.iloc[-1]
                if got!=full.entry_plan.iloc[idx]:
                    raise ValueError('Future rows changed a closed signal')
                counts['prefix']+=1
                counts['traded' if idx==i else 'controls']+=1
                feed.btc=feed.btc.tail(720)
                short=paper.populate_indicators(df.iloc[max(0,idx-719):idx+1].copy(),dict(pair=pair))
                counts['finite_lookback']+=1
                def code(v):
                    return v.rsplit('|',1)[-1] if v else None
                counts['finite_signal_differences']+=int(code(short.entry_plan.iloc[-1])!=code(got))
            stamp=int(t.open_date.timestamp())
            j=int(times.searchsorted(stamp))
            # Simulate an open minute reported by a feed, with an impossible volume, as a leakage check.
            feed.minute=pd.DataFrame({'date':pd.to_datetime(np.r_[times[j-8:j],stamp],unit='s',utc=True),
                                      'volume':np.r_[bars[j-8:j,4],1e18]})
            cap=paper._minute_budget(pair,t.open_date)
            expected=volume_budget(times,bars[:,4],stamp)
            if not np.isclose(cap,expected) or cap<=0:
                raise ValueError('Minute capacity differs from causal historical tape')
            counts['volume_matches']+=1
    now=pd.Timestamp('2026-01-01',tz='UTC')
    if volume_budget(np.array([0,60,120,240,300]),np.ones(5),360)!=0:
        raise ValueError('Gapped minute history offered a budget')
    for code,(target,hrs) in BRACKETS.items():
        tag=f'cs1|0.02|100|2|2500|{code}'
        trade=SimpleNamespace(enter_tag=tag,open_rate=100.,leverage=3.,open_date_utc=now,calc_profit_ratio=lambda price:price)
        if (not np.isclose(paper.custom_stoploss('BTC',trade,now,100.,0.,True),.06) or
                not np.isclose(paper.custom_roi('BTC',trade,now,0,tag,'short'),100*(1-target*.02)) or
                paper.custom_exit('BTC',trade,now+pd.Timedelta(hours=hrs,seconds=-1),100.,0.) or
                paper.custom_exit('BTC',trade,now+pd.Timedelta(hours=hrs),100.,0.)!='time_exit'):
            raise ValueError('Exit callbacks do not implement the sealed stop, target or time limit')
    result=dict(orders_sent=0,provider='historical candles exposed through the dry-run callbacks',informative_pairs=len(infos),
                counts=counts,brackets_tested=list(BRACKETS),startup=paper.startup_candle_count,expiry_sec=paper.ignore_buying_expired_candle_after)
    save_json(OUTPUT/'live_path.json',result)
    print(result)


if __name__=='__main__':
    run()
