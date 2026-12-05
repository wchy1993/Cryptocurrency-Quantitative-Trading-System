"""Compare the separately registered turnover veto with unchanged market membership and risk."""
import argparse
import numpy as np
import pandas as pd
from freqtrade.resolvers import ExchangeResolver
from turnover_inputs import CANDLES,END,HERE,MARKETS,OUT,PARENT,REFERENCE,ROOT,SIZES,TurnoverMinutes,digest,read_json,save_json
from compare_whitelist import run_custom
from native_pool import auxiliary_benchmark
from pool_evaluation import load_trades,summarize,volume
from replay_pool import CUT,START
from volume_replay import specification


def exchange(config):
    metadata=read_json(MARKETS)
    result=ExchangeResolver.load_exchange(config,validate=False,load_leverage_tiers=True)
    for api in (result._api,result._api_async):
        api.set_markets(list(metadata.values()))
    result._markets=result._api.markets
    result.validate_config(config)
    return result


def main(group,n):
    pairs,schedule,rank_hash=specification(group,n)
    metadata=read_json(MARKETS)
    listed=[p for p in pairs if (CANDLES/(p.replace('/','_').replace(':','_')+'-1h-futures.feather')).is_file()]
    missing=set(pairs)-set(listed)
    if any(pd.Timestamp(int(metadata[p]['info']['onboardDate']),unit='ms',tz='UTC')<END for p in missing):
        raise ValueError('An in-period contract lacks candles')
    if any(metadata[p]['contractSize']!=1 for p in listed):raise ValueError('Unexpected contract multiplier')
    quote=ROOT/'reserve_quote_turnover.parquet'
    spec=dict(rank_hash=rank_hash,pairs=pairs,ignored_after_history=sorted(missing),quotes=digest(quote),
              protocol=digest(HERE/'reserve_protocol.json'),policy=digest(HERE/'LiquidityTurnoverRotationResearch.py'),
              replay=digest(HERE/'liquidity_replay.py'),native=digest(PARENT/'compare_whitelist.py'),
              underlying=digest(PARENT/'results'/'selection.json'))
    target=OUT/'cases'/f'{group}_{n}_persistent_liquidity.json'
    if target.is_file():
        old=read_json(target)
        if old['specification']!=spec or digest(ROOT/old['directory']/'trades.parquet')!=old['ledger_sha256']:
            raise ValueError('Liquidity case code, input or ledger drift')
        return
    opts=dict(turnover_quote_file=str(quote))
    if schedule is not None:opts.update(turnover_schedule=str(schedule),turnover_top_n=n)
    champion=read_json(PARENT/'results'/'selection.json')['selected']
    with auxiliary_benchmark(listed):
        folder=run_custom(listed,champion,'20231201-20261201',START,END,
                          strategy_name='LiquidityTurnoverRotationResearch',strategy_dir=HERE,data_dir=CANDLES.parent,
                          exchange_factory=exchange,extra_config=opts,output_dir=ROOT/'runs')
    trades=load_trades(folder)
    nav=pd.read_parquet(folder/'hourly_equity.parquet').equity
    for bps in (5,10):
        trades[f'stress{bps}']=trades.R-trades.notional_turnover*(bps/10000)/trades.risk_usdt
    if schedule is not None:
        ranks=pd.read_parquet(schedule)
        if any(not ranks.at[t.open_date.floor('D'),t.pair]<=n for t in trades.itertuples()):
            raise ValueError('Executed outside daily volume ranking')
    q=pd.read_parquet(quote)
    for t in trades.itertuples():
        day=t.open_date.floor('D')-pd.Timedelta(days=1)
        seven=q.loc[day-pd.Timedelta(days=7):day-pd.Timedelta(days=1),t.pair].dropna()
        if len(seven)!=7 or not 0<q.at[day,t.pair]<=3*seven.median():
            raise ValueError('A fill failed the independently reconstructed causal turnover test')
    def metrics(a,b):
        x=summarize(trades,nav,a,b)
        selected=trades[(trades.open_date>=a)&(trades.close_date<b)]
        x['outside_reference_trades']=int((~selected.pair.isin(REFERENCE)).sum())
        return x
    cuts=list(pd.date_range(START,END,freq='6MS'))
    save_json(target,dict(group=group,size=n,variant='persistent_liquidity',specification=spec,
                          directory=folder.relative_to(ROOT).as_posix(),ledger_sha256=digest(folder/'trades.parquet'),
                          full=metrics(START,END),test=metrics(CUT,END),volume=volume(trades,TurnoverMinutes()),
                          half_years=[metrics(a,b) for a,b in zip(cuts,cuts[1:])]))
    print('Verified eligible fills',group,n,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('group')
    p.add_argument('size',type=int,choices=SIZES)
    args=p.parse_args()
    main(args.group,args.size)
