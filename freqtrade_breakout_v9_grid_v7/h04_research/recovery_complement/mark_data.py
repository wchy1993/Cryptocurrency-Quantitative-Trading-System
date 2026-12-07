"""Download public, checksum-verified 15-minute USD-M mark candles for the fixed fifty."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path
import threading
import time
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
STORE=PROJECT/'research/h04_deep'
WORK=STORE/'recovery_complement/mark15'
LOCAL=threading.local()
BASE='https://data.binance.vision/data/futures/um/monthly/markPriceKlines'


def fetch(key):
    symbol, month = key
    file=WORK/'archives'/symbol/f'{symbol}-15m-{month}.zip'
    proof=file.with_suffix('.zip.CHECKSUM')
    if file.exists() and proof.exists() and hashlib.sha256(file.read_bytes()).hexdigest()==proof.read_text().split()[0]:
        return key,proof.read_text().split()[0]
    url=f'{BASE}/{symbol}/15m/{file.name}'
    if not hasattr(LOCAL,'http'):LOCAL.http=requests.Session()
    for n in range(4):
        try:
            r=LOCAL.http.get(url,timeout=25)
            if r.status_code==404:return key,None
            r.raise_for_status()
            chk=LOCAL.http.get(url+'.CHECKSUM',timeout=25)
            chk.raise_for_status()
            sha=hashlib.sha256(r.content).hexdigest()
            if sha!=chk.content.split()[0].decode():raise ValueError('Public archive failed SHA-256 '+url)
            file.parent.mkdir(parents=True,exist_ok=True)
            part=file.with_suffix('.part')
            part.write_bytes(r.content);part.replace(file)
            proof.write_bytes(chk.content)
            return key,sha
        except (requests.RequestException,ValueError):
            if n==3:raise
            time.sleep(1+n)


def run():
    WORK.mkdir(parents=True,exist_ok=True)
    pairs=json.loads((PROJECT/'user_data/strategies/h04_priority_four/frozen_backtest_reference.json').read_bytes())['exchange']['pair_whitelist']
    keys=[]
    for p in pairs:
        stem=p.replace('/','_').replace(':','_')
        dates=pd.read_feather(STORE/'data/futures'/(stem+'-1h-futures.feather'), columns=['date']).date
        start=max(pd.Timestamp('2023-12-01',tz='UTC'), dates.min().normalize().replace(day=1))
        keys.extend((p.split('/')[0]+'USDT', q.strftime('%Y-%m')) for q in pd.date_range(start,'2026-11-01T00:00:00Z',freq='MS'))
    with ThreadPoolExecutor(max_workers=10) as pool: records=dict(pool.map(fetch,keys))
    missing=[f'{k[0]}/{k[1]}' for k,v in records.items() if v is None]
    matches=0; tested=0; total=0
    for p in pairs:
        stem=p.replace('/','_').replace(':','_');symbol=p.split('/')[0]+'USDT'
        rows=[]
        for sym,month in keys:
            if sym!=symbol or records[sym,month] is None:continue
            file=WORK/'archives'/sym/f'{sym}-15m-{month}.zip'
            with ZipFile(file) as z:
                with z.open(z.namelist()[0]) as stream:
                    values=pd.read_csv(stream,header=None,usecols=[0,4],dtype=str)
            stamps=pd.to_numeric(values[0],errors='coerce')
            good=stamps.notna()
            idx=pd.to_datetime(stamps[good].astype('int64'),unit='ms',utc=True)
            rows.append(pd.Series(values.loc[good,4].astype(float).to_numpy(),index=idx,name='mark'))
        if not rows:raise ValueError(f'No mark history for {p}')
        mark=pd.concat(rows).sort_index()
        if mark.index.has_duplicates or not np.isfinite(mark).all() or not mark.gt(0).all():raise ValueError(p)
        mark.rename_axis('date').to_frame().to_parquet(WORK/(stem+'.parquet'))
        hourly=pd.read_feather(STORE/'data/futures'/(stem+'-1h-mark.feather')).set_index('date').close
        last=mark[mark.index.minute==45].copy();last.index-=pd.Timedelta(minutes=45)
        common=last.index.intersection(hourly.index)
        matches+=int(np.isclose(last[common],hourly[common],rtol=1e-7,atol=1e-10).sum());tested+=len(common)
        total+=len(mark)
    result=dict(source=BASE,archives=sum(x is not None for x in records.values()),unavailable=missing,
                compared_hour_closes=tested,matching_hour_closes=matches,rows=total,
                archives_sha256={f'{k[0]}/{k[1]}':v for k,v in records.items() if v})
    (WORK/'manifest.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print({k:v for k,v in result.items() if k!='archives_sha256'},flush=True)


if __name__=='__main__':run()
