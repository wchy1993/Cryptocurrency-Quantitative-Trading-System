"""Recompute actual offers with all subsequent candles removed at fixed historical cutoffs."""
from dataclasses import replace
import numpy as np
import pandas as pd
from locations import *
from entry_wallet import ENTRY_LOCK
from union_wallet import POLICY
from risk_wallet import FINAL,HALF
from validation import selected
from h04_priority_four.legacy.QualityRotationRuntime import build_rotation_book
from h04_priority_four.legacy.QualityRotationPolicy import Parameters, policy
from QualityModelSlot import LiquidRejection
from H04ShortV2Portfolio import BenchmarkHistory


def run():
    nominated=read_json(FINAL)['name']
    result=selected('fixed50',0)
    folder=PROJECT/result['directory']
    cfg=read_json(folder/'config.json')
    pairs=sorted(cfg['exchange']['pair_whitelist'])
    src=Path(cfg['datadir'])/'futures'
    frames={p:pd.read_feather(src/(stem(p)+'-1h-futures.feather')) for p in pairs}
    params=Parameters(**read_json(SOURCE.parent/'h04_priority_four/legacy/quality_rotation_p2_extension25.json'))
    if nominated not in (POLICY,HALF): params=replace(params,**read_json(ENTRY_LOCK)['rule']['parameters'])
    ledger=pd.read_parquet(folder/'trades.parquet')
    offers=ledger[ledger.enter_tag.str.startswith('quality_rotation')].copy()
    monthly=offers.groupby(offers.open_date.dt.strftime('%Y-%m')).first().reset_index(drop=True)
    # Four actual offers across the run, including nonsignalling neighbours. Replay
    # every market in the basket at each cutoff so cross-sectional ranks are tested.
    ix=np.unique(np.linspace(0,len(monthly)-1,4,dtype=int))
    cuts=[(monthly.iloc[i].open_date-pd.Timedelta(hours=1),monthly.iloc[i].pair) for i in ix]
    full=build_rotation_book(frames,pairs)
    data=policy(full,params)
    fields=['entry_short','score_short','rank_short','regime_exit_short','target_atr_short']
    cn=0
    for stop,pair in cuts:
        prefix=build_rotation_book(frames,pairs,end=stop)
        sig=policy(prefix,params)
        i=int(np.searchsorted(full['times'],int(stop.timestamp())))
        if len(prefix['times'])<2 or prefix['times'][-1]!=full['times'][i]:raise ValueError('Missing prefix')
        for f in fields:
            np.testing.assert_allclose(sig[f][-2:],data[f][i-1:i+1],equal_nan=True,rtol=1e-10)
        if not sig['entry_short'][-1,pairs.index(pair)]:raise ValueError('Native trade missing from causal quality signal')
        cn+=2*len(pairs)
    model_rows=0
    if nominated in (POLICY,HALF):
        sample=ledger[ledger.enter_tag.str.startswith('cs1|')].copy()
        sample=sample.groupby(sample.open_date.dt.strftime('%Y-%m')).first().reset_index(drop=True)
        model=LiquidRejection(dict(cfg,runmode='backtest'))
        benchmark=frames['BTC/USDT:USDT']
        for row in sample.itertuples():
            t=row.open_date-pd.Timedelta(hours=1)
            # The historical short uses exactly 720 warmup rows before the requested start.
            # Match that seed once, then independently truncate at each order.
            first=pd.Timestamp(result['full']['start'])-pd.Timedelta(hours=model.startup_candle_count)
            btc=benchmark[benchmark.date.ge(first)]
            asset=frames[row.pair][frames[row.pair].date.ge(first)]
            model.dp=BenchmarkHistory(btc)
            full_offers=model.populate_indicators(asset.copy(),dict(pair=row.pair))
            model.dp=BenchmarkHistory(btc[btc.date<=t])
            prefix=model.populate_indicators(asset[asset.date<=t].copy(),dict(pair=row.pair))
            expected=full_offers.loc[full_offers.date.eq(t),'entry_plan'].iloc[0]
            if prefix.entry_plan.iloc[-1]!=expected or row.enter_tag!=expected:
                raise ValueError(f'Native model offer changed at {row.pair} {t}')
            model_rows+=1
    report=dict(quality_market_hours=cn,native_quality_samples=len(cuts),quality_fields=fields,model_offers=model_rows,
                months_observed=len(ledger.groupby(ledger.open_date.dt.strftime('%Y-%m'))),sent_orders=0)
    save_json(RESULTS/'causal_check.json',report)
    print(report)


if __name__=='__main__':run()
