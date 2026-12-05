from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'short_v3'))
from paths_v3 import BASE, EARLY, HOLD, MARKETS, PRIOR, PROJECT, REFERENCE, RESEARCH, SOURCE, WORK, digest, read_json, save_json, stem, utc
from common import default_source

CACHE=WORK.parent/'short_v4'
FRESH=CACHE/'fresh'
RESULTS=HERE/'results'
PLAN=read_json(HERE/'plan.json')
