"""Predict the relative utility of simultaneous H04 structural continuations."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ('relative_strength','directional_efficiency','intrahour_path','close_location','momentum_atr',
            'four_hour_slope','stop_atr','log_volume_ratio','log_quote_volume','log_volatility','native_score')
HOUR = 3600


def feature_matrix(rows):
    side = np.sign(rows.family.to_numpy(float))
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.column_stack((side*(rows.strength_rank-.5), side*rows.eff12, side*rows.path_efficiency,
               side*(rows.close_position-.5), side*rows.roc24*rows.close/rows.atr, side*rows.slope4,
               rows.entry_stop_distance/rows.atr, np.log1p(rows.volume_ratio), np.log1p(rows.quote24/1e6),
               np.log(rows.atr/rows.close), rows.entry_score)).astype(np.float32)


def normalize(x, center, scale):
    return np.clip((x-center)/scale,-4.,4.).astype(np.float32)


def predict(x, arrays, name):
    x=normalize(x,arrays[name+'center'],arrays[name+'scale'])
    for layer in (0,2,4):
        x=x@arrays[f'{name}{layer}.weight'].T+arrays[f'{name}{layer}.bias']
        if layer!=4:
            x=np.tanh(x)
    return x.ravel()


def reorder(events, forecasts, max_gap, min_gain):
    """Swap existing score slots. Individual structural plans keep their native score."""
    updated = list(events)
    switches = []
    for side in ('long','short'):
        tag = 'bo_rebuild_continuation_'+side
        peers = sorted((i for i,e in enumerate(events) if e['tag']==tag),
                       key=lambda i:(-events[i]['score'],events[i]['pair']))
        if len(peers)<2:
            continue
        left,right = peers[:2]
        a,b=events[left],events[right]
        gap=a['score']-b['score']
        first,second=forecasts.get(a['pair'],np.nan),forecasts.get(b['pair'],np.nan)
        if not (0<gap<=max_gap and np.isfinite(first) and np.isfinite(second) and second-first>=min_gain):
            continue
        # Ties with a third candidate could also change its relative order.
        if sum(e['score'] in (a['score'],b['score']) for e in events)!=2:
            continue
        updated[left]=dict(a,score=b['score'])
        updated[right]=dict(b,score=a['score'])
        switches.append((a['pair'],b['pair'],gap,float(second-first)))
    return updated,switches


class CandidateRanking:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as archive:
            self.meta=json.loads(str(archive['metadata'].item()))
            self.weights={k:archive[k] for k in archive.files if k!='metadata'}
        if self.meta['features']!=list(FEATURES) or self.meta['schema']!='h04-peer-rank-v1':
            raise ValueError('Unexpected H04 ranking artifact')
        self.boundaries=np.array([int(pd.Timestamp(t,tz='UTC').timestamp()) for t in self.meta['boundaries']])
        self.forecasts={}
        self.switches={}
        self.last_hour=None
        self.last_source=None
        self.last_view=None

    def observe(self,pair,book):
        valid=book.family.abs().eq(2)&book.age.ge(1440)&book.entry_stop_distance.gt(0)&np.isfinite(book.entry_score)
        selected=book.loc[valid]
        if selected.empty:
            return
        times=pd.DatetimeIndex(selected.date).as_unit('s').asi8+HOUR
        x=feature_matrix(selected)
        stage=self.boundaries.searchsorted(times,side='right')-1
        for i in range(len(self.boundaries)):
            mask=(stage==i)&np.isfinite(x).all(axis=1)
            for stamp,score in zip(times[mask],predict(x[mask],self.weights,f'f{i}_')):
                self.forecasts.setdefault(int(stamp),{})[pair]=float(score)

    def bind(self,delegate):
        native=delegate.priority_target

        def ranked(now):
            stamp=int(now.timestamp())
            hour=stamp//HOUR*HOUR
            events=delegate._events.get(hour)
            if not events or len(events)<2 or not 0<=stamp-hour<=30 or hour not in self.forecasts:
                return native(now)
            if hour!=self.last_hour or events is not self.last_source:
                view,changes=reorder(events,self.forecasts[hour],self.meta['max_gap'],self.meta['min_gain'])
                self.last_hour,self.last_source=hour,events
                self.last_view=view if changes else None
                if changes:
                    self.switches[hour]=changes
            if self.last_view is None:
                return native(now)
            delegate._events[hour]=self.last_view
            try:
                target=native(now)
            finally:
                delegate._events[hour]=events
            # All downstream risk and trade-management fields are restored.
            if target is not None:
                return next(e for e in events if e['pair']==target['pair'] and e['tag']==target['tag'])
            return None
        delegate.priority_target=ranked

    def save_log(self,out):
        rows=[dict(available=pd.Timestamp(hour,unit='s',tz='UTC'),native_first=a,challenger=b,
                   native_gap=g,predicted_gain=v) for hour,changes in self.switches.items() for a,b,g,v in changes]
        pd.DataFrame(rows,columns=['available','native_first','challenger','native_gap','predicted_gain']).to_parquet(
            Path(out)/'priority_changes.parquet',index=False)
