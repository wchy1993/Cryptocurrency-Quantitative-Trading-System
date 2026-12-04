"""Build the frozen 50-pair H04 feature book and local 1m replay inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STRATEGIES = ROOT / "user_data" / "strategies"
sys.path.insert(0, str(STRATEGIES))
from h04_priority_four.continuation.data import OHLCV, build_batch, filename
from archives import append_checked, download, read_period

PACKAGE = STRATEGIES / "h04_priority_four"
STORE = ROOT / "research" / "h04_deep"
START = pd.Timestamp("2023-10-03", tz="UTC")
END = pd.Timestamp("2026-12-01", tz="UTC")
VALID_FROM = pd.Timestamp("2025-07-01", tz="UTC")
TEST_FROM = pd.Timestamp("2026-01-01", tz="UTC")


def read_json(path):
    return json.loads(path.read_bytes())


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(source):
    seed = ROOT / "user_data" / "strategy_bootstrap" / "h04_priority_four_v1"
    hashes = read_json(seed / "bootstrap_manifest.json")
    pairs = read_json(ROOT / "config.gui.json")["exchange"]["pair_whitelist"]
    data = STORE / "data" / "futures"
    features = STORE / "features"
    data.mkdir(parents=True, exist_ok=True)
    features.mkdir(parents=True, exist_ok=True)
    hourly, quarters, audit = {}, {}, {}
    archives = STORE / "archives"
    download(archives, pairs)
    for pair in pairs:
        stats = {}
        for tf, frames in (("1h", hourly), ("15m", quarters)):
            name = filename(pair, tf)
            path = seed / "bootstrap" / name
            if digest(path) != hashes[name]:
                raise ValueError(f"Published candle hash differs: {name}")
            frame = pd.read_feather(path, columns=OHLCV)
            frame = append_checked(frame, read_period(archives, pair, tf+"-futures"), OHLCV[1:])
            frame = frame.loc[frame.date < END].reset_index(drop=True)
            frames[pair] = frame
            frame.to_feather(data / name)
            stats[tf] = [len(frame), str(frame.date.min()), str(frame.date.max())]
        stem = pair.replace("/", "_").replace(":", "_")
        for suffix in ("1m-futures", "1h-mark", "1h-funding_rate"):
            name = f"{stem}-{suffix}.feather"
            frame = pd.read_feather(source / name, columns=OHLCV)
            frame = frame.loc[frame.date.between(START, END, inclusive="left")].reset_index(drop=True)
            # The old cache may end mid-candle. Use only completed September overlap.
            prefix = frame.loc[frame.date < frame.date.iloc[-1]].copy()
            frame = append_checked(prefix, read_period(archives, pair, suffix),
                                   ["open"] if suffix == "1h-funding_rate" else OHLCV[1:5])
            if frame.empty or not frame.date.is_monotonic_increasing or frame.date.duplicated().any():
                raise ValueError(f"Empty, duplicate or unsorted data in {name}")
            if frame.date.iloc[-1] < END - pd.Timedelta(hours=12):
                raise ValueError(f"End coverage missing for {name}")
            if not np.isfinite(frame[OHLCV[1:]].to_numpy()).all():
                raise ValueError(f"Non-finite values in {name}")
            frame.to_feather(data / name)
            stats[suffix] = [len(frame), str(frame.date.iloc[0]), str(frame.date.iloc[-1]), digest(data / name)]
        audit[pair] = stats
    profile = read_json(PACKAGE / "continuation" / "profile.json")
    universe = read_json(PACKAGE / "continuation" / "universe.json")
    print(f"Computing frozen H04 features for {len(pairs)} pairs", flush=True)
    batches = build_batch(hourly, quarters, universe, profile, END)
    total = 0
    for pair, frame in batches.items():
        stem = pair.replace("/", "_").replace(":", "_")
        frame.attrs.clear()
        frame.to_feather(features / f"{stem}.feather")
        total += int((frame.family.isin([-2, -1, 1, 2]) & frame.age.ge(1440)
                      & frame.entry_stop_distance.gt(0) & np.isfinite(frame.entry_score)).sum())
    save_json(STORE / "inputs.json", dict(end=str(END), pairs=len(pairs), structural_candidates=total,
              config_sha256=digest(PACKAGE / "frozen_backtest_reference.json"), coverage=audit))
    print(f"{total} structural candidates before portfolio admission", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Existing Binance futures feather directory")
    prepare(parser.parse_args().source.resolve())
