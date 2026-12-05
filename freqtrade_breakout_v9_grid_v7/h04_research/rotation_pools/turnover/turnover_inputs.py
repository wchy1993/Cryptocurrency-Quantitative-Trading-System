"""Local data and the captured 24-hour ticker for the released reserve and its ten documented extensions."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys

import requests

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
sys.path.insert(0,str(PARENT))
from inputs import ALL,BASE,DATA,END,REFERENCE,START,WORK,PoolMinutes,read_json,save_json
from prepare import digest

ROOT=WORK/'turnover'
CANDLES=DATA/'futures'
OUT=Path(os.environ.get('ROTATION_RESERVE_RESULTS', HERE/'results'))
SIZES=(30,40,50,60)
MARKETS=WORK/'markets.json'
TurnoverMinutes=PoolMinutes


def reserve_snapshot():
    ROOT.mkdir(parents=True,exist_ok=True)
    frozen=OUT/'reserve_snapshot.json'
    if frozen.is_file():
        result=read_json(frozen)
        rows=result['ranked_60']
        if (len(rows)!=len(ALL) or {r['pair'] for r in rows}!=set(ALL)
                or any(float(r['quote_usdt'])<=0 for r in rows)
                or rows!=sorted(rows,key=lambda r:(-r['quote_usdt'],r['pair']))):
            raise ValueError('Invalid saved reserve turnover snapshot')
        return result
    path=ROOT/'tickers.json'
    if not path.exists():
        response=requests.get('https://fapi.binance.com/fapi/v1/ticker/24hr',timeout=25)
        response.raise_for_status()
        save_json(path,dict(retrieved=datetime.now(timezone.utc).isoformat(),data=response.json()))
    data=read_json(path)
    tickers={x['symbol']:x for x in data['data']}
    markets=read_json(MARKETS)
    info=[]
    for p in ALL:
        tick=tickers[markets[p]['id']]
        info.append(dict(pair=p,quote_usdt=float(tick['quoteVolume']),open_ms=int(tick['openTime']),
                         close_ms=int(tick['closeTime'])))
    if min(x['quote_usdt'] for x in info)<=0 or len(set(p['pair'] for p in info))!=60:
        raise ValueError('Missing or nonpositive quote turnover for a reserve contract')
    rank=sorted(info,key=lambda row:(-row['quote_usdt'],row['pair']))
    result=dict(retrieved=data['retrieved'],source_sha256=digest(path),ranked_60=rank)
    save_json(frozen,result)
    return result


if __name__=='__main__':
    if not MARKETS.exists():
        from inputs import prepare_extra
        prepare_extra()
    reserve_snapshot()
