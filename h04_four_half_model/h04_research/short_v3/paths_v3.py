"""Locations and sealed dependencies for V3."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path.insert(0,str(RESEARCH/'short_v2'))
from paths import BASE, CHOICE, EARLY, HOLD, MARKETS, MODEL, PRIOR, PROJECT, REFERENCE, STRATEGY, V1_STRATEGY, WORK, digest, read_json, save_json, stem, utc

CACHE = WORK.parent/'short_v3'
OUTPUT = HERE/'results'
PLAN = read_json(HERE/'protocol.json')
SOURCE = STRATEGY.with_name('RegimeShortV3.py')
WEIGHTS = STRATEGY.with_name('regime_short_v3.json')
sys.path.insert(0,str(STRATEGY.parent))
sys.path.append(str(PROJECT))


def check_v2():
    lock=read_json(RESEARCH/'short_v2/results/validation_lock.json')
    files={'model':MODEL,'choice':CHOICE,'v1_source':V1_STRATEGY,'source':STRATEGY}
    if any(digest(path)!=lock[name] for name,path in files.items()):
        raise ValueError('Frozen V2 dependency changed')
    return {k:lock[k] for k in files}
