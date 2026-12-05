"""Check sealed inputs, causal signals, target selection and the actual native stop of every evaluation entry."""
import sys

import numpy as np
import pandas as pd

from paths import ALL,CHOICE,HERE,HOLD,MARKETS,MODEL,RESULTS,STRATEGY,V1_STRATEGY,WINDOWS,WORK,digest,read_json,save_json,utc
from wallet import DATES,make_inputs,receipt
from verify import bars
from accounting import confirm_native_stop
sys.path.insert(0,str(STRATEGY.parent))
from WeaknessRetestShort import BTC,PAYOFF,candidates,decide,plan,read_plan


def audit():
    chosen=read_json(CHOICE)
    decision=read_json(RESULTS/'selection.json')
    training=read_json(RESULTS/'training.json')
    sealed=read_json(RESULTS/'validation_lock.json')
    pinned=dict(choice=CHOICE,selection=RESULTS/'selection.json',model=MODEL,v1_source=V1_STRATEGY,
                source=STRATEGY,wallet=HERE/'wallet.py',window_addendum=HERE/'evaluation_windows.json',
                external_manifest=RESULTS/'external'/'early_inputs.json',benchmark=RESULTS/'external'/'benchmark.json',
                membership=RESULTS/'external_members.json')
    if sealed['chosen']!=chosen or any(digest(path)!=sealed[key] for key,path in pinned.items()):
        raise ValueError('Validation lock or reserved asset list changed')
    if (digest(MODEL)!=training['model_sha256'] or digest(MODEL)!=decision['model_sha256']
        or digest(STRATEGY)!=decision['strategy_sha256'] or decision['chosen']!=chosen
        or digest(HERE/'wallet.py')!=decision['wallet_sha256'] or digest(HERE/'protocol.json')!=decision['protocol_sha256']
        or sealed['window_addendum']!=digest(HERE/'evaluation_windows.json') or sealed['selection']!=digest(RESULTS/'selection.json')):
        raise ValueError('The sealed source or model differs')
    model=read_json(MODEL)
    groups=read_json(RESULTS/'external_members.json')['baskets']
    if set(groups['outside_a'])&set(groups['outside_b']) or (set(groups['outside_a'])|set(groups['outside_b']))&set(ALL):
        raise ValueError('External pair contamination')
    evidence={}
    for stage,pools in [('main',('fixed30','daily30','fixed40','daily40','fixed50','daily50','fixed60','daily60')),
                        ('external',tuple(groups)),('forward',tuple(groups))]:
        start,end=map(utc,WINDOWS['forward'] if stage=='forward' else DATES[stage])
        sets=[make_inputs(stage if stage=='main' else 'external',p) for p in pools]
        data=sets[0][2]
        benchmarks=bars(data,BTC,start,end)
        markets=read_json(MARKETS if stage=='main' else HOLD/'markets.json')
        feature={}
        prefixes=0
        for pair in sorted(set().union(*(set(pairs) for pairs,_,_ in sets))):
            df=bars(data,pair,start,end)
            parts=candidates(df,benchmarks)
            picks=decide(parts[0],parts[1],chosen['scope'],chosen['profile'],model)
            for months in ((2,5) if stage=='forward' else (9,21)):
                cut=start+pd.DateOffset(months=months)
                frame=df.loc[df.date<cut]
                if len(frame)<721:
                    continue
                trunc=candidates(frame,benchmarks[benchmarks.date<cut])
                for full,part in zip(parts,trunc):
                    np.testing.assert_allclose(full.iloc[:len(frame)],part,rtol=1e-10,atol=1e-11,equal_nan=True)
                check=decide(trunc[0],trunc[1],chosen['scope'],chosen['profile'],model)
                pd.testing.assert_series_equal(picks.iloc[:len(frame)],check)
                prefixes+=1
            feature[pair]=pd.DataFrame(dict(exit_code=picks.to_numpy(),close=df.close.to_numpy(),atr=parts[2].to_numpy(),
                                            cap=parts[3].to_numpy()),index=pd.DatetimeIndex(df.date)+pd.Timedelta(hours=1))
        stats={}
        for pool,(pairs,rank,_) in zip(pools,sets):
            r=read_json(receipt(stage,pool,chosen['scope'],chosen['profile']))
            path=WORK/r['directory']/'trades.parquet'
            if digest(path)!=r['ledger_sha256']:
                raise ValueError('Changed ledger')
            cfg=read_json(path.parent/'config.json')
            if cfg['timerange']!=start.strftime('%Y%m%d')+'-'+end.strftime('%Y%m%d'):
                raise ValueError('Wrong account evaluation boundary')
            orders=pd.read_parquet(path).sort_values(['open_date','close_date'],kind='stable')
            ranks=pd.read_parquet(rank) if rank is not None else None
            risk_peak=0.
            wallet=3000.
            q=0
            for t in orders.itertuples():
                point=feature[t.pair].loc[t.open_date]
                base,exit_code=read_plan(t.enter_tag)
                distance,close,atr,cap=plan(base)
                if t.pair not in pairs or not t.is_short or point.exit_code!=exit_code:
                    raise ValueError('Future, invalid member or wrong exit code')
                if ranks is not None and not ranks.at[t.open_date.floor('D'),t.pair]<=int(pool[5:]):
                    raise ValueError('Unranked entry')
                q+=int(exit_code=='Q')
                np.testing.assert_allclose([close,atr,cap,distance],[point.close,point.atr,point.cap,np.clip(2.5*point.atr/point.close,.012,.06)],rtol=3e-7)
                price=next(o['safe_price'] for o in t.orders if o['ft_is_entry'])
                confirm_native_stop(t,price,distance,markets[t.pair]['precision']['price'])
                if (t.exit_reason=='time_exit' and t.close_date-t.open_date!=pd.Timedelta(hours=PAYOFF[exit_code][1])):
                    raise ValueError('Time exit outside the registered horizon')
                risk=t.amount*(t.stop_loss_abs-price+price*t.fee_open+t.stop_loss_abs*t.fee_close)
                if (risk>wallet*.015*(1+1e-6) or price*t.amount>min(wallet,cap)*(1+1e-6) or abs(price-close)>.5*atr+1e-9):
                    raise ValueError('Native gap, risk or capacity limit breached')
                risk_peak=max(risk_peak,100*risk/wallet)
                wallet+=t.profit_abs
            stats[pool]=dict(verified=len(orders),quick=q,wide=len(orders)-q,max_risk_pct=risk_peak)
        evidence[stage]=dict(prefix_tests=prefixes,pools=stats)
    save_json(RESULTS/'verification.json',evidence)
    print(evidence,flush=True)


if __name__=='__main__':
    audit()
