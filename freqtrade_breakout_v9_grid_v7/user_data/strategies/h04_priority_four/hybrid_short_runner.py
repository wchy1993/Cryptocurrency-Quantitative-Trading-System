"""Reuse frozen RY36 eligibility to cap original short runners after20h."""
import math
from .continuation.runner_policy import legacy_runner_eligible, short_runner_market_confirmed
FIELDS=['close','ema21','ema55','atr','roc4','roc8_runner','breadth','market_efficiency','btc_trend','slow_breadth']
def qualify(score,anchor,unit,fee,current,row):
    if row is None:return False,{}
    evidence={key:float(row[key]) for key in FIELDS}
    if not all(math.isfinite(v) for v in evidence.values()):
        return False,{key:value if math.isfinite(value) else None for key,value in evidence.items()}
    eligible=legacy_runner_eligible(score,-1,anchor,unit,fee,current,
        evidence['close'],evidence['ema21'],evidence['ema55'],evidence['atr'],evidence['roc4'],
        evidence['roc8_runner'],evidence['breadth'],evidence['market_efficiency'])
    eligible=eligible and short_runner_market_confirmed(evidence['btc_trend'],evidence['slow_breadth'])
    return bool(eligible),evidence
