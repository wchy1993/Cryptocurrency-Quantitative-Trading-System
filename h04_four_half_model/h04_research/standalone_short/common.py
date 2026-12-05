"""Paths and shared backtest inputs for the independent short system."""
from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory

import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
POOL = HERE.parent / 'rotation_pools'
sys.path[:0] = [str(POOL / 'turnover'), str(POOL)]
from turnover_inputs import ALL, BASE, CANDLES, MARKETS, REFERENCE, ROOT as POOL_DATA, digest, read_json
from inputs import WORK as POOL_WORK, stem
from mapped_minutes import MappedMinutes

WORK = POOL_WORK.parent / 'standalone_short'
RESULTS = HERE / 'results'
EARLY = WORK / 'early'
STRATEGY = PROJECT / 'user_data' / 'strategies' / 'ConfirmedWeaknessShort.py'
PROTOCOL = read_json(HERE / 'protocol.json')


def save_json(path, value):
    # Preserve the byte hashes of the original Windows study on every platform.
    path.parent.mkdir(parents=True,exist_ok=True)
    body=json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    with TemporaryDirectory(dir=path.parent) as temp:
        pending=Path(temp)/path.name
        pending.write_text(body,encoding='utf-8',newline='\r\n')
        pending.replace(path)


def utc(date):
    return pd.Timestamp(date, tz='UTC')


def default_source():
    return PROJECT.parents[1] / 'Cryptocurrency-Quantitative-Trading-System' / PROJECT.name / 'user_data' / 'data' / 'binance' / 'futures'
