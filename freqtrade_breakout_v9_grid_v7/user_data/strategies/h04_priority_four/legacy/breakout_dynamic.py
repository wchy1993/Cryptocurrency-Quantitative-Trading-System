"""Causal market-context risk overlay; never uses dates, coin names or future trades."""
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd


def market_context(frames, span=480):
    """Fraction of the declared universe above a 20-day hourly EMA.

    Index T describes the completed hour [T,T+1h). A value is eligible only at
    T+1h. Full-file loading is permitted, but all transforms are causal.
    Missing listings are excluded; require at least half the declared universe.
    """
    series = []
    for pair, frame in sorted(frames.items()):
        f=frame[['date','close']].copy()
        f['date']=pd.to_datetime(f.date, utc=True)
        f=f.drop_duplicates('date').sort_values('date').set_index('date')
        close=pd.to_numeric(f.close, errors='coerce')
        mean=close.ewm(span=span, adjust=False, min_periods=span).mean()
        valid=close.notna() & mean.notna() & (close>0)
        series.append((close>mean).astype(float).where(valid).rename(pair))
    wide=pd.concat(series,axis=1,sort=True).sort_index()
    return pd.DataFrame({'dynamic_market_breadth':wide.mean(axis=1).where(wide.count(axis=1)>=max(5,len(frames)//2))})


def validate_profile(profile):
    allowed={'name','weak_market_long_scale','strong_market_short_scale','long_min_score','breadth_threshold','ema_hours',
             'recovery_evidence','evidence_days','evidence_min_trades','evidence_positive_cap_r'}
    if set(profile)-allowed:
        raise ValueError('Unknown dynamic profile fields')
    for key in ['weak_market_long_scale','strong_market_short_scale']:
        value=float(profile.get(key,1.))
        if not math.isfinite(value) or not 0<value<=1:
            raise ValueError('Overlay may only reduce positive risk')
    if int(profile.get('long_min_score',4)) not in {0,3,4}:
        raise ValueError('Unknown long allocation hypothesis')
    if not 0<float(profile.get('breadth_threshold',.5))<1:
        raise ValueError('Invalid breadth threshold')
    if int(profile.get('ema_hours',480)) not in {360,480,600}:
        raise ValueError('EMA hypotheses limited to 15,20,25 days')
    if int(profile.get('evidence_days',90)) not in {60,90,120} or int(profile.get('evidence_min_trades',3)) not in {3,4,5}:
        raise ValueError('Evidence hypotheses outside declared neighborhood')
    if float(profile.get('evidence_positive_cap_r',3.)) not in {3.,6.,10.,20.}:
        raise ValueError('Unknown positive-R cap hypothesis')


def risk_scale(profile, side, score, breadth):
    if not math.isfinite(float(breadth)):
        return 1.
    threshold=float(profile.get('breadth_threshold',.5))
    if side=='long' and score>=int(profile.get('long_min_score',4)) and breadth<threshold:
        return float(profile.get('weak_market_long_scale',1.))
    if side=='short' and score<=2 and breadth>=threshold:
        return float(profile.get('strong_market_short_scale',1.))
    return 1.


def evidence_allows(records, now, profile):
    """At most twelve already-closed comparable trades; cap positive R per profile.

    One historical windfall cannot by itself maintain full allocation indefinitely.
    All losses retain their full magnitude; no future closes enter the calculation.
    """
    seconds=pd.Timestamp(now).timestamp()
    lower=seconds-int(profile.get('evidence_days',90))*86400
    eligible=sorted([r for r in records if lower<=r['closed_at']<=seconds and math.isfinite(r['r'])],
                    key=lambda r:(r['closed_at'],r['trade_id']))[-12:]
    score=sum(min(float(profile.get('evidence_positive_cap_r',3.)),r['r']) for r in eligible)
    return dict(allow=len(eligible)>=int(profile.get('evidence_min_trades',3)) and score>=2.,
                count=len(eligible),capped_r=score,trade_ids=[r['trade_id'] for r in eligible])


class DynamicBreakoutMixin:
    def bot_start(self, **kwargs):
        self.dynamic_profile=dict(self.config.get('research_breakout_profile',{}))
        validate_profile(self.dynamic_profile)
        self.dynamic_context=None
        self.dynamic_output=Path(self.config['research_output'])
        super().bot_start(**kwargs)

    def populate_indicators(self, dataframe, metadata):
        frame=super().populate_indicators(dataframe,metadata)
        if not self.dynamic_profile:
            return frame
        if self.dynamic_context is None:
            root=Path(self.config['datadir'])/'futures'
            frames={}
            for pair in self.config['exchange']['pair_whitelist']:
                stem=pair.replace('/','_').replace(':','_')
                frames[pair]=pd.read_feather(root/f'{stem}-1h-futures.feather', columns=['date','close'])
            self.dynamic_context=market_context(frames, int(self.dynamic_profile.get('ema_hours',480)))
        context=self.dynamic_context.reindex(pd.DatetimeIndex(pd.to_datetime(frame.date,utc=True)))
        frame['dynamic_market_breadth']=context.dynamic_market_breadth.to_numpy()
        return frame

    def _dynamic_evidence(self,current_time,side,score):
        from freqtrade.strategy import Trade
        import re
        records=[]
        for trade in Trade.get_trades_proxy(is_open=False):
            tag=str(trade.enter_tag or '')
            match=re.match(r'^bo_v9_s(\d+)_',tag)
            if match is None or bool(trade.is_short)!=(side=='short'):
                continue
            old_score=int(match.group(1))
            if (side=='long' and old_score<4) or (side=='short' and old_score>2):
                continue
            closed=self._trade_close_time(trade)
            if closed is None or closed>current_time:
                continue
            unit=float(trade.get_custom_data('initial_unit_risk',0.) or 0.)
            entries=trade.select_filled_orders(trade.entry_side)
            profit=getattr(trade,'close_profit_abs',None)
            if not entries or profit is None or unit<=0:
                continue
            risk=float(entries[0].safe_amount)*unit
            if risk>0:
                records.append(dict(trade_id=trade.id,closed_at=closed.timestamp(),r=float(profit)/risk))
        return evidence_allows(records,current_time,self.dynamic_profile)

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake,
                            min_stake, max_stake, leverage, entry_tag, side, **kwargs):
        inherited=super().custom_stake_amount(pair,current_time,current_rate,proposed_stake,
                    min_stake,max_stake,leverage,entry_tag,side,**kwargs)
        if not self.dynamic_profile or self._component(entry_tag)!='breakout' or not inherited:
            return inherited
        row=self._latest_row(pair,current_time)
        if row is None:
            return inherited
        available=pd.Timestamp(row['date'])+pd.Timedelta(hours=1)
        if available>pd.Timestamp(current_time):
            raise RuntimeError('Uncompleted market context')
        breadth=float(row.get('dynamic_market_breadth',float('nan')))
        score=int(row.get('bo_score',0))
        scale=risk_scale(self.dynamic_profile,side,score,breadth)
        if scale==1:
            return inherited
        evidence=None
        if self.dynamic_profile.get('recovery_evidence'):
            evidence=self._dynamic_evidence(current_time,side,score)
            if evidence['allow']:
                scale=1.
        stake=min(float(max_stake), float(inherited)*scale)
        if stake<float(min_stake or 0.):
            stake=0.
        event=dict(time=current_time.isoformat(), pair=pair, direction=side, tag=entry_tag,
                   context_available=available.isoformat(), market_breadth=breadth,score=score,
                   scale=scale,inherited_stake=float(inherited),returned_stake=stake,evidence=evidence)
        with (self.dynamic_output/'dynamic_risk_events.jsonl').open('a') as output:
            output.write(json.dumps(event,allow_nan=False)+'\n')
        return stake
