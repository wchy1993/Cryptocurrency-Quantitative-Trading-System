"""Locations for the second independent short experiment."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
V1=HERE.parent/'standalone_short'
sys.path.insert(0,str(V1))
from common import ALL,BASE,CANDLES,EARLY,MARKETS,PROJECT,REFERENCE,STRATEGY as V1_STRATEGY,WORK as V1_WORK,default_source,digest,read_json,save_json,stem,utc
from inputs import PoolMinutes
from mapped_minutes import MappedMinutes

RESULTS=HERE/'results'
WORK=V1_WORK.parent/'short_v2'
HOLD=WORK/'external'
RULES=read_json(HERE/'protocol.json')
STRATEGY=PROJECT/'user_data'/'strategies'/'WeaknessRetestShort.py'
MODEL=STRATEGY.with_name('weakness_short_model.json')
CHOICE=STRATEGY.with_name('weakness_short_v2_rule.json')
PRIOR=V1_WORK/'prior_year'
