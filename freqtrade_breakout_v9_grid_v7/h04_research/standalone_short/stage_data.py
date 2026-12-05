"""Physically cut market and funding inputs at each development boundary."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from common import CANDLES, PROTOCOL, REFERENCE, WORK, save_json, stem, utc


def build():
    for title, dates in [('dev1',PROTOCOL['development_1']),('dev2',PROTOCOL['development_2']),
                         ('smoke',['2023-12-01','2024-01-01'])]:
        path=WORK/'windows'/title
        if (path/'complete.json').is_file():
            continue
        path.parent.mkdir(parents=True,exist_ok=True)
        lower,upper=map(utc,dates)
        with TemporaryDirectory(dir=path.parent) as temp:
            base=Path(temp)/'data'
            target=base/'futures'
            target.mkdir(parents=True)
            for pair in REFERENCE:
                for suffix in ('1h-futures','1h-mark','1h-funding_rate'):
                    name=stem(pair)+'-'+suffix+'.feather'
                    df=pd.read_feather(CANDLES/name)
                    df=df[df.date.between(lower-pd.Timedelta(days=60),upper,inclusive='left')]
                    if len(df):
                        df.reset_index(drop=True).to_feather(target/name)
            save_json(base/'complete.json',dict(start=str(lower),end_exclusive=str(upper)))
            base.rename(path)


if __name__=='__main__':
    build()
