"""One read-only market-data refresh with the candidate's actual Freqtrade dry-run configuration."""
from datetime import datetime, timezone
from time import perf_counter
from types import SimpleNamespace

import pandas as pd
from freqtrade.configuration import Configuration
from freqtrade.data.dataprovider import DataProvider
from freqtrade.enums import CandleType, RunMode
from freqtrade.resolvers import ExchangeResolver, StrategyResolver

from paths_v3 import OUTPUT, PROJECT, SOURCE, save_json


def probe():
    config=Configuration.from_files([str(PROJECT/'config.regime-v3.paper.json')])
    config.update(runmode=RunMode.DRY_RUN,user_data_dir=PROJECT/'user_data',strategy_path=str(SOURCE.parent))
    if not config['dry_run'] or any(config['exchange'].get(k) for k in ('key','secret','password')):
        raise ValueError('This probe requires unauthenticated dry mode')
    strategy=StrategyResolver.load_strategy(config)
    exchange=ExchangeResolver.load_exchange(config,validate=True,load_leverage_tiers=False)
    try:
        all_pairs=config['exchange']['pair_whitelist']
        markets=exchange.get_markets(futures_only=True,active_only=True)
        valid=[p for p in all_pairs if p in markets]
        feed=DataProvider(config,exchange,SimpleNamespace(whitelist=valid))
        strategy.dp=feed
        since=pd.Timestamp.now(tz='UTC')
        t0=perf_counter()
        feed.refresh([(p,'1h',CandleType.FUTURES) for p in valid],strategy.gather_informative_pairs())
        fetched=perf_counter()
        strategy.analyze(valid)
        analyzed=perf_counter()
        entries=[]
        for p in valid:
            minute=feed.get_pair_dataframe(p,'1m',CandleType.FUTURES)
            hour,_=feed.get_analyzed_dataframe(p,'1h')
            entries.append(dict(pair=p,hour_rows=len(hour),minute_rows=len(minute),
                                last_hour=None if hour.empty else hour.date.iloc[-1].isoformat(),
                                last_minute=None if minute.empty else minute.date.iloc[-1].isoformat(),
                                offers_available='enter_short' in hour and 'entry_plan' in hour))
        complete=sum(r['hour_rows']>=strategy.startup_candle_count and r['minute_rows']>=5 and r['offers_available'] for r in entries)
        out=dict(start=since.isoformat(),end=datetime.now(timezone.utc).isoformat(),mode='public market data only',
                 valid=len(valid),complete=complete,missing=[p for p in all_pairs if p not in valid],
                 subscriptions=len(set([(p,'1h',CandleType.FUTURES) for p in valid]+strategy.gather_informative_pairs())),
                 cold_refresh_sec=fetched-t0,analysis_sec=analyzed-fetched,records=entries,orders_sent=0)
        save_json(OUTPUT/'public_feed.json',out)
        print({k:v for k,v in out.items() if k!='records'})
    finally:
        exchange.close()


if __name__=='__main__':
    probe()
