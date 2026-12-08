"""Exercise the Freqtrade dry-run router on archived public bars, in an isolated account."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path
import logging
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from freqtrade.commands import Arguments
from freqtrade.configuration import Configuration
from freqtrade.data.dataprovider import DataProvider
from freqtrade.enums import CandleType, RunMode
from freqtrade.persistence import Trade, init_db
from freqtrade.resolvers import StrategyResolver
from freqtrade.wallets import Wallets

from replay_long import HERE, PROJECT, RESULTS, native, read_json
from locations import save_json
from h04_priority_four import legacy_runtime
from h04_priority_four.legacy import long_signal_math
import pullback_solo_runtime as live


def main(floor_only=False):
    paper='config.pullback-floor.paper.json' if floor_only else 'config.pullback-long.paper.json'
    opts=Arguments(['trade','-c',paper]).get_parsed_arg()
    cfg=Configuration(opts,RunMode.DRY_RUN).get_config()
    logging.getLogger().setLevel(logging.WARNING)
    rule='normal_trail' if floor_only else read_json(HERE/'nominee.json')['rule']
    receipt=read_json(RESULTS/'confirmation/normal_trail_stress.json' if floor_only else RESULTS/f'{rule}_5bp_20261201.json')
    directory=PROJECT/receipt['directory']
    root=Path(read_json(directory/'config.json')['datadir'])/'futures'
    ledger=pd.read_parquet(directory/'trades.parquet').sort_values('open_date')
    actual=ledger.drop_duplicates('open_date')
    pairs=cfg['exchange']['pair_whitelist']
    raw={p:pd.read_feather(root/(p.replace('/','_').replace(':','_')+'-1h-futures.feather')) for p in pairs}
    first_all=max(f.date.iloc[0] for f in raw.values())+pd.Timedelta(hours=1)
    actual=actual.loc[actual.open_date>=first_all]
    samples=actual.iloc[np.linspace(0,len(actual)-1,4,dtype=int)]
    tape=native.PoolMinutes()
    # Simulate the true UTC wall clock only; market orders never leave this process.
    class Clock(datetime):
        tick=samples.open_date.iloc[0].to_pydatetime()
        @classmethod
        def now(cls,tz=None):
            return cls.tick.astimezone(tz) if tz else cls.tick.replace(tzinfo=None)

    with TemporaryDirectory() as temp,ExitStack() as env:
        state=Path(temp)
        cfg.update(db_url='sqlite://',priority_four_state_dir=str(state/'state'),research_output=str(state/'evidence'))
        init_db(cfg['db_url'])
        for mod in (live,legacy_runtime):
            env.enter_context(patch.object(mod,'datetime',Clock))
        ex=native.pinned_exchange(cfg)
        env.callback(ex.close)
        # Native paper exchange reads candles and tickers from the archived feed.
        def archived(pair,timeframe,since_ms,candle_type,**kwargs):
            f=raw[pair]
            bounds=pd.to_datetime([since_ms,kwargs['until_ms']],unit='ms',utc=True)
            return f.loc[f.date.between(*bounds)].copy()
        env.enter_context(patch.object(ex,'get_historic_ohlcv',archived))
        def quote(pair,**kwargs):
            t,b=tape.arrays(pair)
            i=t.searchsorted(int(Clock.tick.timestamp()))
            return {'last':float(b[i,0])}
        env.enter_context(patch.object(ex,'fetch_ticker',quote))
        env.enter_context(patch.object(ex,'create_order',side_effect=AssertionError('No order transport in the archived check')))
        bot=StrategyResolver.load_strategy(cfg)
        assert bot.PULLBACK_RULE==rule and bot.order_types['stoploss_on_exchange'] and cfg['dry_run']
        dp=DataProvider(cfg,ex,SimpleNamespace(whitelist=pairs))
        bot.dp=dp
        env.enter_context(patch.object(dp,'ticker',quote))
        bot.wallets=Wallets(cfg,ex)
        bot.bot_start()
        cleanup=env.enter_context(ExitStack())
        cleanup.callback(bot.ft_bot_cleanup)
        core,p=bot.math_core,bot.box_p
        normal=core.parameters_for_tier(p,'normal')
        assert (normal.trail_atr,normal.hold_hours)==(3.,72)
        assert (p.trail_atr,p.hold_hours)==((3.,72) if floor_only else (4.,96))
        # Ordinary financial reports do not test that bounded live prefix math
        # and the retrospective full-frame implementation publish identical signals.
        full=long_signal_math.build_context(raw,p)
        expected={k:core.features(v,raw['BTC/USDT:USDT'],p,context=full,pair=k).set_index('date') for k,v in raw.items()}
        del full
        rows=[];accepted=0
        for trade in samples.itertuples():
            Clock.tick=trade.open_date.to_pydatetime()
            target=trade.open_date-pd.Timedelta(hours=1)
            stamp=int(trade.open_date.timestamp())
            for pair in pairs:
                subset=raw[pair].loc[raw[pair].date<=target].tail(96).copy()
                if subset.empty:
                    # A future-listed contract supplies no candles. A live batch
                    # must fail closed; prefix parity is tested once all 50 exist.
                    break
                ex._klines[pair,'1h',CandleType.FUTURES]=subset
                ts,prices=tape.arrays(pair)
                i=ts.searchsorted(stamp)
                minute=pd.DataFrame(prices[max(0,i-12):i],columns=['open','high','low','close','volume'])
                minute.insert(0,'date',pd.to_datetime(ts[max(0,i-12):i],unit='s',utc=True))
                ex._klines[pair,'1m',CandleType.FUTURES]=minute
            if any((pair,'1h',CandleType.FUTURES) not in ex._klines or ex._klines[pair,'1h',CandleType.FUTURES].date.iloc[-1]!=target for pair in pairs):
                rows.append({'timestamp':str(trade.open_date),'archived_batch_complete':False})
                continue
            start=monotonic()
            bot.analyze(pairs)
            assert bot.four_ready_at==stamp, ('Live native batch did not publish',target)
            scores=bot.box_candidates.get(stamp,{})
            truth={pair:float(f.at[target,'fb_score_long']) for pair,f in expected.items() if target in f.index and f.at[target,'fb_long']}
            assert scores.keys()==truth.keys() and all(abs(scores[p][0]-truth[p])<1e-8 for p in truth)
            for pair in pairs:
                got=bot._box_features(pair).loc[target]
                ref=expected[pair].loc[target]
                assert got.fb_tier==ref.fb_tier and np.allclose(
                    [got.fb_atr,got.fb_fixed_stop,got.fb_risk_scale],
                    [ref.fb_atr,ref.fb_fixed_stop,ref.fb_risk_scale],equal_nan=True)
            assert trade.pair in scores
            rate=trade.open_rate
            lev=bot.leverage(trade.pair,Clock.tick,rate,5.,5.,'grid_box_long','long')
            stake=bot.custom_stake_amount(trade.pair,Clock.tick,rate,3000.,1.,3000.,lev,'grid_box_long','long')
            chosen=bot.box_plans.get(trade.pair)
            confirmed=bool(chosen and stake>0 and bot.confirm_trade_entry(trade.pair,'market',chosen['amount'],
                                                                     rate,'GTC',Clock.tick,'grid_box_long','long'))
            if confirmed:
                accepted+=1
                assert (bot.four_state_dir/'entry_plans.json').is_file()
            assert not bot.confirm_trade_entry(trade.pair,'market',1.,rate,'GTC',Clock.tick,'quality_rotation_short','short')
            rows.append(dict(timestamp=str(trade.open_date),archived_batch_complete=True,pairs=len(pairs),
                             ranked_signals=len(truth),reference_trade=trade.pair,confirmed=confirmed,
                             runtime_seconds=round(monotonic()-start,3)))
        assert accepted>=1
        assert sum(x['archived_batch_complete'] for x in rows)>=2
        # Stale batch or incomplete minute history never grants fresh admission.
        pair=samples.pair.iloc[-1]
        t=Clock.tick
        key=(pair,'1m',CandleType.FUTURES)
        ex._klines[key]=ex._klines[key].iloc[:-2]
        assert bot._available_units(pair,t)==0
        assert not bot.confirm_trade_entry(pair,'market',1.,1.,'GTC',t,'grid_box_long','long')
        assert bot._entry_signal_clock(pd.Timestamp(t)+pd.Timedelta(hours=1)) is None
        # Force one normal position through an unfinished minute, then through
        # its completed gain, and reload its original durable stop from SQLite.
        position=Trade(pair=pair,exchange='binance',open_rate=100.,stake_amount=100.,amount=1.,
                       open_date=t,leverage=1.,is_short=False,enter_tag='grid_box_long',fee_open=.0008,fee_close=.0008)
        Trade.session.add(position)
        Trade.commit()
        initial=dict(signal_tier='normal',entry_rate=100.,initial_distance=1.,atr=.8,stop=99.,box_id=0,
                     peak_signed=100.,last_managed_bar=None,target=103.)
        position.set_custom_data(bot.BOX_STATE_KEY,initial)
        def observed(stamp,price):
            return {'date':pd.Timestamp(stamp),'open':100.,'low':99.9,'high':max(price,100.),'close':price,'volume':100.}
        t=pd.Timestamp(t)
        ex._klines[key]=pd.DataFrame([observed(t,100.2),observed(t+pd.Timedelta(minutes=1),101.)])
        assert bot._managed_box_state(pair,position,t+pd.Timedelta(minutes=1))['stop']==99.
        # Include a currently forming bar; real providers may supply either form.
        ex._klines[key]=pd.concat([ex._klines[key],pd.DataFrame([observed(t+pd.Timedelta(minutes=2),100.1)])],ignore_index=True)
        tightened=bot._managed_box_state(pair,position,t+pd.Timedelta(minutes=2))['stop']
        assert np.isclose(tightened,100.25)
        assert bot._managed_box_state(pair,position,t+pd.Timedelta(minutes=3))['stop']==tightened
        trade_id=position.id
        Trade.commit()
        Trade.session.expire_all()
        assert Trade.session.get(Trade,trade_id).get_custom_data(bot.BOX_STATE_KEY)['stop']==tightened
        plans=read_json(bot.four_state_dir/'entry_plans.json')['plans']
        cleanup.close()
        restarted=StrategyResolver.load_strategy(cfg)
        restarted.dp=dp
        restarted.wallets=bot.wallets
        restarted.bot_start()
        try:
            assert restarted._durable_entry_plans==plans and restarted.box_p.hold_hours==p.hold_hours
        finally:
            restarted.ft_bot_cleanup()
        other='H04PullbackLong' if floor_only else 'H04PullbackNormalFloor'
        mismatched=StrategyResolver.load_strategy(dict(cfg,strategy=other))
        mismatched.dp=dp
        mismatched.wallets=bot.wallets
        try:
            mismatched.bot_start()
        except ValueError as error:
            assert 'another pullback rule' in str(error)
        else:
            raise AssertionError('A different rule reopened the same account')
        proof='runtime_floor_verification.json' if floor_only else 'runtime_verification.json'
        save_json(RESULTS/proof,dict(
            dry_run=True,actual_exchange_orders=0,rule=rule,samples=rows,confirmed_shadow_orders=accepted,
            isolated_sqlite=True,stale_inputs_blocked=True,stop_survives_reload=True,forming_minute_ignored=True,
            restart_restored_entry_plans=len(plans),wrong_rule_blocked=True,
            stop_refresh_seconds=bot.order_types['stoploss_on_exchange_interval']))
        print('Validated native runtimes:',rows,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--floor-only',action='store_true')
    main(parser.parse_args().floor_only)
