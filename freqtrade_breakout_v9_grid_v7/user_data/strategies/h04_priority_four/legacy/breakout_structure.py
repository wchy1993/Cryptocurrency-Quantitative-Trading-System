"""Causal structural breakout hypotheses; isolated research only."""
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd


def validate(profile):
    allowed = {'mode', 'side', 'lookback', 'weak_only', 'efficiency_min',
               'health_hours', 'health_window', 'edge_escape'}
    if set(profile)-allowed:
        raise ValueError('Unknown structural parameter')
    if profile.get('mode', 'none') not in {'none', 'extreme', 'health_extreme', 'confirm', 'health_confirm', 'path30'}:
        raise ValueError('Unknown structural mode')
    if profile.get('side', 'both') not in {'long', 'short', 'both'}:
        raise ValueError('Unknown direction')
    if int(profile.get('lookback', 24)) not in {12, 24, 48, 72, 120}:
        raise ValueError('Undeclared structural horizon')
    if float(profile.get('efficiency_min', .25)) not in {.15, .20, .25, .30}:
        raise ValueError('Undeclared efficiency threshold')
    if int(profile.get('health_hours', 6)) not in {6,12} or int(profile.get('health_window', 12)) not in {12,18}:
        raise ValueError('Undeclared observation horizon')
    if profile.get('edge_escape') is not None and float(profile['edge_escape']) not in {.20,.25,.30}:
        raise ValueError('Undeclared close-location neighborhood')


def mature_observations(raw, signals, horizon, fee):
    """Return observations indexed at maturity, never at the original signal."""
    raw=raw.copy();raw['date']=pd.to_datetime(raw.date,utc=True)
    raw=raw.sort_values('date').drop_duplicates('date').reset_index(drop=True)
    close=raw.close.astype(float)
    tr=pd.concat([raw.high-raw.low,(raw.high-close.shift()).abs(),(raw.low-close.shift()).abs()],axis=1).max(axis=1)
    atr=tr.ewm(alpha=1/14,adjust=False).mean()
    signals=signals.copy();signals['date']=pd.to_datetime(signals.date,utc=True)
    sig=signals.set_index('date').reindex(pd.DatetimeIndex(raw.date))
    rows=[]
    for side in ['long','short']:
        direction=1 if side=='long' else -1
        for i in np.flatnonzero(sig['enter_'+side].fillna(0).to_numpy()==1):
            j=i+horizon
            if j>=len(raw) or not np.isfinite(atr.iloc[i]) or atr.iloc[i]<=0:
                continue
            # Missing candles cannot silently shorten/lengthen the observation.
            if raw.date.iloc[j]-raw.date.iloc[i]!=pd.Timedelta(hours=horizon):
                continue
            entry=float(raw.open.iloc[i+1]);exit_=float(close.iloc[j])
            result=(direction*(exit_-entry)-fee*(entry+exit_))/float(atr.iloc[i])
            rows.append(dict(available=raw.date.iloc[j]+pd.Timedelta(hours=1),
                             origin=raw.date.iloc[i]+pd.Timedelta(hours=1),side=side,
                             outcome=float(min(3.,result))))
    return rows


def health_at(observations, dates, window):
    """As-of history: equal timestamp maturities become available as one batch."""
    observations=sorted(observations,key=lambda r:(r['available'],r['side'],r['origin']))
    out=pd.DataFrame({'available':pd.to_datetime(dates,utc=True)}).sort_values('available')
    for side in ['long','short']:
        obs=[r for r in observations if r['side']==side];cursor=0;history=[];counts=[];means=[];latest=[]
        for now in out.available:
            while cursor<len(obs) and obs[cursor]['available']<=now:
                history.append(obs[cursor]);cursor+=1
            history=[r for r in history[-window:] if r['available']>=now-pd.Timedelta(days=90)]
            counts.append(len(history));means.append(float(np.mean([r['outcome'] for r in history])) if history else 0.)
            latest.append(max((r['available'].value for r in history),default=0))
        out['health_'+side+'_count']=counts;out['health_'+side+'_mean']=means;out['health_'+side+'_latest_ns']=latest
    return out.set_index('available')


def features(raw):
    f = raw.copy()
    close = f['close'].astype(float)
    for n in [12, 24, 48, 72, 120]:
        f[f'struct_high_{n}'] = f['high'].shift(1).rolling(n, min_periods=n).max()
        f[f'struct_low_{n}'] = f['low'].shift(1).rolling(n, min_periods=n).min()
    path = close.diff().abs().rolling(24, min_periods=24).sum()
    f['struct_efficiency_24'] = (close-close.shift(24))/path.replace(0., np.nan)
    return f


def allowed(frame, profile, side):
    validate(profile)
    result = pd.Series(True, index=frame.index)
    if profile.get('mode', 'none') == 'none' or profile.get('side', 'both') not in {side, 'both'}:
        return result
    if profile['mode']=='path30':
        # Already completed quarters of the signal hour only. A flat/reversing
        # second half does not establish continued directional participation.
        continued=frame['v16_'+side+'_last30_return'].gt(0.)
        if profile.get('edge_escape') is not None:
            continued |= frame['v16_'+side+'_close_from_extreme'].le(float(profile['edge_escape']))
        return (frame['v16_mtf_ready'].eq(1)&continued).fillna(False)
    n = int(profile.get('lookback', 24))
    extreme = (frame.close > frame[f'struct_high_{n}']) if side == 'long' else (frame.close < frame[f'struct_low_{n}'])
    if profile.get('weak_only', False):
        directional = (1 if side == 'long' else -1)*frame.struct_efficiency_24
        extreme |= directional >= float(profile.get('efficiency_min', .25))
    if profile.get('mode') in {'health_extreme','health_confirm'}:
        adverse=(frame['health_'+side+'_count']>=6)&(frame['health_'+side+'_mean']<0.)
        extreme |= ~adverse
    # Unknown history cannot establish structural acceptance.
    return extreme.fillna(False).astype(bool)


def apply_structure(frame, profile):
    """Filter before shared ranking; delayed entries carry the original signal plan."""
    frame=frame.copy()
    if profile.get('mode','none')=='none':return frame
    original={side:frame['bo_entry_'+side].fillna(0).astype(bool).to_numpy() for side in ['long','short']}
    occupied=original['long']|original['short']
    frame['structure_delay']=np.int8(0)
    frame['structure_origin_ns']=np.int64(0)
    carry=[c for c in frame.columns if c.startswith('bo_') and c not in {'bo_entry','bo_entry_long','bo_entry_short'}]
    original_plans=frame[carry].copy()
    dates=pd.to_datetime(frame.date,utc=True)
    for side in ['long','short']:
        eligible=allowed(frame,profile,side).to_numpy()
        before=original[side]
        frame['structure_original_'+side]=before.astype(np.int8)
        frame['structure_allowed_'+side]=eligible.astype(np.int8)
        selected=before&eligible
        if profile.get('mode') in {'confirm','health_confirm'}:
            direction=1 if side=='long' else -1
            for i in np.flatnonzero(before & ~eligible):
                j=i+1
                if j>=len(frame) or occupied[j] or dates.iloc[j]-dates.iloc[i]!=pd.Timedelta(hours=1):continue
                level=float(frame['upper_band' if side=='long' else 'lower_band'].iloc[i])
                # Both tests use the completed confirmation candle; no fill at its old close.
                accepted=direction*(float(frame.close.iloc[j])-float(frame.close.iloc[i]))>0 and direction*(float(frame.close.iloc[j])-level)>0
                if not accepted:continue
                selected[j]=True
                frame.loc[frame.index[j],carry]=original_plans.iloc[i].to_numpy()
                frame.loc[frame.index[j],'structure_delay']=1
                frame.loc[frame.index[j],'structure_origin_ns']=(dates.iloc[i]+pd.Timedelta(hours=1)).value
        frame['bo_entry_'+side]=selected.astype(np.int8)
    frame['bo_entry']=(frame.bo_entry_long|frame.bo_entry_short).astype(np.int8)
    return frame


class StructuralBreakoutMixin:
    def bot_start(self, **kwargs):
        mode = str(getattr(self.config.get('runmode'), 'value', self.config.get('runmode')))
        if mode != 'backtest':
            raise RuntimeError('Structural experiments are offline backtesting only')
        self.structure_profile = dict(self.config.get('research_breakout_structure', {'mode':'none'}))
        self._structure_health=None
        validate(self.structure_profile)
        result = super().bot_start(**kwargs)
        (self.study_output/'structure_signals').mkdir(exist_ok=True)
        return result

    def populate_indicators(self, dataframe, metadata):
        frame = super().populate_indicators(dataframe, metadata)
        if self.structure_profile.get('mode', 'none') == 'none':
            return frame
        frame = features(frame)
        if self.structure_profile.get('mode') in {'health_extreme','health_confirm'}:
            if self._structure_health is None:
                package=Path(__file__).resolve().parent/'observer_signals'
                manifest=json.loads((package/'manifest.json').read_text());obs=[];dates=set()
                for pair in self.config['exchange']['pair_whitelist']:
                    stem=pair.replace('/','_').replace(':','_');signal_path=package/(stem+'.feather')
                    if hashlib.sha256(signal_path.read_bytes()).hexdigest()!=manifest[signal_path.name]:
                        raise ValueError('Frozen observer signals changed')
                    raw=pd.read_feather(Path(self.config['datadir'])/'futures'/(stem+'-1h-futures.feather'))
                    obs.extend(mature_observations(raw,pd.read_feather(signal_path),int(self.structure_profile['health_hours']),float(self.config['fee'])))
                    dates.update(pd.to_datetime(raw.date,utc=True)+pd.Timedelta(hours=1))
                self._structure_health=health_at(obs,sorted(dates),int(self.structure_profile['health_window']))
                audit=[{**r,'available':r['available'].isoformat(),'origin':r['origin'].isoformat()} for r in obs]
                (self.study_output/'observer_maturities.json').write_text(json.dumps(audit,indent=2)+'\n')
            lookup=self._structure_health.reindex(pd.DatetimeIndex(pd.to_datetime(frame.date,utc=True)+pd.Timedelta(hours=1)))
            for col in lookup.columns:frame[col]=lookup[col].to_numpy()
        frame=apply_structure(frame,self.structure_profile)
        columns = ['date','close','bo_entry_long','bo_entry_short','structure_original_long',
                   'structure_original_short','structure_allowed_long','structure_allowed_short',
                   'struct_efficiency_24','struct_high_'+str(self.structure_profile['lookback']),
                   'struct_low_'+str(self.structure_profile['lookback'])]
        columns += ['structure_delay','structure_origin_ns']+[c for c in frame.columns if c.startswith('health_')]
        if self.structure_profile['mode']=='path30':
            columns += ['v16_mtf_ready','v16_long_last30_return','v16_short_last30_return',
                        'v16_long_close_from_extreme','v16_short_close_from_extreme']
        name = metadata['pair'].replace('/', '_').replace(':', '_')+'.feather'
        frame[columns].reset_index(drop=True).to_feather(self.study_output/'structure_signals'/name)
        return frame
