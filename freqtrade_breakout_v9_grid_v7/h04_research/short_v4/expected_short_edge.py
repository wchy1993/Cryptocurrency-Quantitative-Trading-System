"""Causal closed-hour features and the frozen entry expectancy check."""
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
import pandas as pd

FEATURES=('model','log_turnover','atr_fraction','efficiency72','relative_day_atr','btc_week','relative_week')


def features(asset,benchmark):
    f=asset.set_index('date')
    c=f.close
    market=benchmark.drop_duplicates('date').set_index('date').close
    change=c.pct_change(fill_method=None)
    tr=pd.concat([f.high-f.low,(f.high-c.shift()).abs(),(f.low-c.shift()).abs()],axis=1).max(axis=1)
    atr=tr.ewm(alpha=1/14,min_periods=14,adjust=False).mean()
    unit=atr/c
    log=np.log(c)
    dollar=(c*f.volume).rolling(24,min_periods=24).sum().rolling(168,min_periods=168).median()
    btc_day=market.pct_change(24,fill_method=None).reindex(f.index)
    btc_week=market.pct_change(168,fill_method=None).reindex(f.index)
    out=pd.DataFrame(dict(log_turnover=np.log10(dollar.where(dollar>0)),atr_fraction=unit,
                          efficiency72=log.diff(72)/log.diff().abs().rolling(72).sum().replace(0,np.nan),
                          relative_day_atr=(c.pct_change(24,fill_method=None)-btc_day)/unit,
                          btc_week=btc_week,relative_week=c.pct_change(168,fill_method=None)-btc_week,
                          close=c,atr=atr))
    return out


def predict(row,model_branch,weights):
    x=np.array([float(model_branch),*(float(row[k]) for k in FEATURES[1:])])
    if not np.isfinite(x).all():return -np.inf
    x=(np.clip(x,weights['lower'],weights['upper'])-weights['center'])/weights['scale']
    return float(weights['intercept']+x@weights['coef'])


def needed(distance):
    return .001/(distance+.0013*(2+distance)) if distance>0 else np.inf


class EdgeGate:
    def bot_start(self,**kwargs):
        super().bot_start(**kwargs)
        self.edge=json.loads((Path(__file__).resolve().parent/'results/edge_weights.json').read_bytes())
        if tuple(self.edge['features'])!=FEATURES:raise ValueError('Incorrect frozen expectancy features')

    @lru_cache(maxsize=80)
    def _edge_inputs(self,pair):
        base=Path(self.config['datadir'])/'futures'
        asset=pd.read_feather(base/(pair.replace('/','_').replace(':','_')+'-1h-futures.feather'))
        btc=pd.read_feather(base/'BTC_USDT_USDT-1h-futures.feather',columns=['date','close'])
        return features(asset,btc)

    def custom_stake_amount(self,pair,current_time,current_rate,proposed_stake,min_stake,max_stake,leverage,entry_tag,side,**kwargs):
        model=isinstance(entry_tag,str) and entry_tag.startswith('cs1|')
        quality=isinstance(entry_tag,str) and entry_tag.startswith('quality_rotation')
        if model or quality:
            time=pd.Timestamp(current_time).floor('h')-pd.Timedelta(hours=1)
            frame=self._edge_inputs(pair)
            if time not in frame.index:return 0.
            row=frame.loc[time]
            distance=float(entry_tag.split('|')[1]) if model else (row['close']+4*row.atr)/current_rate-1
            if predict(row,model,self.edge)<needed(distance):return 0.
        return super().custom_stake_amount(pair,current_time,current_rate,proposed_stake,min_stake,max_stake,leverage,entry_tag,side,**kwargs)
