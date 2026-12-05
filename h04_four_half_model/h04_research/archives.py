"""Read checksum-verified Binance USD-M monthly public data."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
from pathlib import Path
import threading
import time
import zipfile

import pandas as pd
import requests

BASE = "https://data.binance.vision/data/futures/um/monthly"
LOCAL = threading.local()
SUFFIXES = {"1m-futures":("klines","1m"), "15m-futures":("klines","15m"),
            "1h-futures":("klines","1h"), "1h-mark":("markPriceKlines","1h"),
            "1h-funding_rate":("fundingRate","")}
MONTHS = ("2026-09","2026-10","2026-11")


def archive_key(pair, suffix, month):
    symbol = pair.split("/")[0] + "USDT"
    folder, tf = SUFFIXES[suffix]
    if tf:
        return f"{folder}/{symbol}/{tf}/{symbol}-{tf}-{month}.zip"
    return f"fundingRate/{symbol}/{symbol}-fundingRate-{month}.zip"


def fetch(root, key):
    path = root / key
    checksum = path.with_suffix(".zip.CHECKSUM")
    if path.exists() and checksum.exists():
        words = checksum.read_bytes().split()
        if words and hashlib.sha256(path.read_bytes()).hexdigest().encode('ascii') == words[0]:
            return
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    url = f"{BASE}/{key}"
    for attempt in range(4):
        try:
            response = LOCAL.session.get(url, timeout=35)
            response.raise_for_status()
            expected = LOCAL.session.get(url + ".CHECKSUM", timeout=25)
            expected.raise_for_status()
            words = expected.content.split()
            if not words or hashlib.sha256(response.content).hexdigest().encode('ascii') != words[0]:
                raise ValueError(f"Public SHA256 mismatch for {key}")
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".part")
            temp.write_bytes(response.content)
            temp.replace(path)
            # The official filename following the ASCII hash can contain Unicode.
            checksum.write_bytes(expected.content)
            return
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


def download(root, pairs):
    keys = [archive_key(pair, suffix, month) for pair in pairs for suffix in SUFFIXES
            for month in (MONTHS[-1:] if suffix in {"15m-futures", "1h-futures"} else MONTHS)]
    with ThreadPoolExecutor(max_workers=10) as pool:
        for i, _ in enumerate(pool.map(partial(fetch, root), keys), 1):
            if i % 100 == 0 or i == len(keys):
                print(f"Verified public archives {i}/{len(keys)}", flush=True)


def read_period(root, pair, suffix):
    result = []
    for month in (MONTHS[-1:] if suffix in {"15m-futures", "1h-futures"} else MONTHS):
        path = root / archive_key(pair, suffix, month)
        with zipfile.ZipFile(path) as zf, zf.open(zf.namelist()[0]) as stream:
            if suffix == "1h-funding_rate":
                values = pd.read_csv(stream, usecols=["calc_time","last_funding_rate"])
                frame = pd.DataFrame({"date":pd.to_datetime(values.calc_time, unit="ms", utc=True).dt.floor("h"),
                                      "open":values.last_funding_rate})
                frame[["high", "low", "close", "volume"]] = 0.
            else:
                frame = pd.read_csv(stream, usecols=range(6))
                frame.columns = ["date", "open", "high", "low", "close", "volume"]
                frame["date"] = pd.to_datetime(frame.date, unit="ms", utc=True)
        result.append(frame)
    return pd.concat(result, ignore_index=True)


def append_checked(prefix, suffix, price_columns):
    joined = prefix.merge(suffix, on="date", how="inner", suffixes=("_local","_public"))
    import numpy as np
    for col in price_columns:
        if not np.allclose(joined[col+"_local"], joined[col+"_public"], rtol=1e-7, atol=1e-10):
            raise ValueError(f"Conflicting public history for {col} from {joined.date.min()}")
    return pd.concat([prefix, suffix.loc[suffix.date > prefix.date.iloc[-1]]], ignore_index=True)
