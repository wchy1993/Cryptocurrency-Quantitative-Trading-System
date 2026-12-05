"""Observe one pre-announced future hour on Binance public market data, without an account."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime,timezone
import threading,time

import numpy as np
import pandas as pd
import requests
from locations import *
from risk_wallet import FINAL,HALF
from union_wallet import POLICY
from entry_wallet import ENTRY_RULE
from QualityModelSlot import LiquidRejection
from H04ShortV2Portfolio import BenchmarkHistory
from h04_priority_four.legacy.QualityRotationPolicy import Parameters,policy
from h04_priority_four.legacy.QualityRotationRuntime import build_rotation_book

THREAD=threading.local()
BASE_URL='https://fapi.binance.com/fapi/v1'


def get(endpoint,params):
    if not hasattr(THREAD,'session'):THREAD.session=requests.Session()
    for i in range(3):
        result=THREAD.session.get(BASE_URL+'/'+endpoint,params=params,timeout=10)
        if result.status_code not in (429,418) or i==2:break
        time.sleep(max(1,min(int(result.headers.get('Retry-After',3)),10)))
    result.raise_for_status()
    return result.json()


def decode(rows):
    x=pd.DataFrame([r[:6] for r in rows],columns=['date','open','high','low','close','volume'])
    x['date']=pd.to_datetime(x.date,unit='ms',utc=True)
    return x.astype({k:float for k in ['open','high','low','close','volume']})


def observe(at):
    at=pd.Timestamp(at)
    if at.tzinfo is None or at!=at.floor('h'):raise ValueError('Use an exact UTC hour')
    target=int(at.timestamp()*1000)
    server=get('time',{})['serverTime']
    if target<=server or target-server>3_600_000:raise ValueError('Observe one future hour, within the next hour')
    pairs=list(REFERENCE)
    if len(pairs)!=50:raise ValueError('Expected the released fifty')
    root=CACHE/'public_forward'/at.strftime('%Y%m%dT%H%MZ')
    root.mkdir(parents=True,exist_ok=True)
    save_json(root/'intent.json',dict(decision=at.isoformat(),registered=datetime.now(timezone.utc).isoformat(),orders_sent=0))
    def seed(pair):
        sym=pair.split('/')[0]+'USDT'
        frame=decode(get('klines',dict(symbol=sym,interval='1h',endTime=target-3_600_001,limit=1000)))
        if (len(frame)<960 or frame.date.iloc[-1]!=at-pd.Timedelta(hours=2) or
                not frame.date.diff().dropna().eq(pd.Timedelta(hours=1)).all()):raise ValueError('Invalid warm history '+sym)
        return pair,frame
    with ThreadPoolExecutor(max_workers=6) as pool:frames=dict(pool.map(seed,pairs))
    while True:
        left=(target/1000-time.time())
        if left<=10:break
        time.sleep(min(20,left-5))
    lock=read_json(FINAL)
    if datetime.now(timezone.utc)>=at.to_pydatetime():raise ValueError('Policy freeze missed the observed boundary')
    sha=digest(FINAL)
    time.sleep(max(0,target/1000-time.time()+.3))
    closed_proof=get('time',{})['serverTime']
    if closed_proof<target:
        time.sleep((target-closed_proof)/1000+.1)
        closed_proof=get('time',{})['serverTime']
    if closed_proof<target:raise ValueError('Exchange has not closed the observation hour')
    def close(pair):
        sym=pair.split('/')[0]+'USDT'
        raw=get('klines',dict(symbol=sym,interval='1h',startTime=target-3600000,endTime=target-1,limit=1))
        if len(raw)!=1 or int(raw[0][6])!=target-1:raise ValueError('Incorrect Binance candle close time '+sym)
        recent=decode(raw)
        if len(recent)!=1 or recent.date.iloc[0]!=at-pd.Timedelta(hours=1):raise ValueError('Unconfirmed closed hour '+sym)
        return pair,pd.concat([frames[pair],recent],ignore_index=True),time.time()
    with ThreadPoolExecutor(max_workers=8) as pool:rows=list(pool.map(close,pairs))
    frames={p:f for p,f,when in rows}
    received=max(when for p,f,when in rows)
    params=Parameters(**read_json(SOURCE.parent/'h04_priority_four/legacy/quality_rotation_p2_extension25.json'))
    if lock['name'] not in (POLICY,HALF):params=replace(params,**read_json(ENTRY_RULE)['parameters'])
    sorted_pairs=sorted(pairs)
    book=build_rotation_book(frames,sorted_pairs)
    outputs=policy(book,params)
    rotation={p:float(outputs['score_short'][-1,j]) for j,p in enumerate(sorted_pairs)
              if at.hour%params.rebalance_hours==0 and outputs['entry_short'][-1,j]}
    model={}
    if not rotation and lock['name'] in (POLICY,HALF):
        scorer=LiquidRejection(dict(runmode='dry_run',fee=.0008))
        scorer.dp=BenchmarkHistory(frames['BTC/USDT:USDT'])
        for p in pairs:
            end=scorer.populate_indicators(frames[p].copy(),dict(pair=p)).iloc[-1]
            if end.short_offer:model[p]=end.entry_plan
    decided=time.time()
    quotes={}
    for p in set(rotation)|set(model):
        book=get('ticker/bookTicker',dict(symbol=p.split('/')[0]+'USDT'))
        quotes[p]={k:book.get(k) for k in ('bidPrice','bidQty','askPrice','askQty','time')}
    out=dict(intent=digest(root/'intent.json'),decision=at.isoformat(),candidate=lock['name'],final_sha256=sha,pairs=len(frames),
             exchange_server_ms_before_close_fetch=closed_proof,receive_seconds=received-target/1000,
             signals_ready_seconds=decided-target/1000,before_30s=decided-target/1000<=30,
             quality_offers=rotation,model_offers=model,public_quotes=quotes,orders_sent=0,observations=1,
             description='One preannounced future decision. Authenticated order, queueing and fills are outside this observation.')
    label=at.strftime('%Y%m%dT%H%MZ')
    target_file=RESULTS/'public_observations'/(label+'.json')
    if target_file.exists():
        raise ValueError('This hourly observation is already recorded')
    save_json(target_file,out)
    target_file.with_name(label+'_intent.json').write_bytes((root/'intent.json').read_bytes())
    if at==pd.Timestamp(read_json(HERE/'forward_plan.json')['start_utc']) and not (RESULTS/'public_forward.json').exists():
        save_json(RESULTS/'public_forward.json',out)
    print(out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('utc_hour')
    observe(p.parse_args().utc_hour)
