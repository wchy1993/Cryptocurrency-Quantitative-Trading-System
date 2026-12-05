"""Closed-candle realtime inputs for the frozen four-sleeve formulas."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import logging
import os
import time
import numpy as np
import pandas as pd
from . import long_signal_math, recovery_math
from .breakout_dynamic import market_context

OHLCV=['date','open','high','low','close','volume']


def normalized(raw, asof):
    out=raw[OHLCV].copy()
    out['date']=pd.to_datetime(out.date,utc=True).dt.as_unit('ns')
    out=out.loc[out.date+pd.Timedelta(hours=1)<=pd.Timestamp(asof)]
    out=out.drop_duplicates('date',keep='last').sort_values('date').reset_index(drop=True)
    values=out[['open','high','low','close','volume']].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values[:,:4]<=0).any() or (values[:,4]<0).any():
        raise ValueError('Invalid live OHLCV')
    if ((out.high<out[['open','close','low']].max(axis=1)) |
            (out.low>out[['open','close','high']].min(axis=1))).any():
        raise ValueError('Inconsistent live OHLCV bounds')
    return out


def stem(pair):return pair.replace('/','_').replace(':','_')+'-1h-futures.feather'


class ClosedHistory:
    def __init__(self, pairs, bootstrap, manifest, cache, now):
        self.frames={};self.cache=Path(cache);self.cache.mkdir(parents=True,exist_ok=True)
        digests=json.loads(Path(manifest).read_text())
        for pair in pairs:
            name=stem(pair);source=Path(bootstrap)/name
            with source.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
            if actual!=digests[name]:raise ValueError('Bootstrap history checksum mismatch: '+pair)
            frame=pd.read_feather(source,columns=OHLCV)
            saved=self.cache/name
            if saved.exists():frame=pd.concat([frame,pd.read_feather(saved,columns=OHLCV)],ignore_index=True)
            self.frames[pair]=normalized(frame,now)

    def merge(self,pair,raw,now):
        fresh=normalized(raw,now)
        if fresh.empty:raise ValueError('No completed live hour: '+pair)
        old=self.frames[pair]
        cut=old.date.searchsorted(fresh.date.iloc[0],side='left')
        tail=normalized(pd.concat([old.iloc[cut:],fresh],ignore_index=True),now)
        merged=pd.concat([old.iloc[:cut],tail],ignore_index=True)
        self.frames[pair]=merged
        if old.empty or fresh.date.iloc[-1]>old.date.iloc[-1]:
            target=self.cache/stem(pair);temp=target.with_suffix('.tmp.feather')
            merged.to_feather(temp);os.replace(temp,target)
        return merged


def empty_features():
    return pd.DataFrame(columns=['date','fb_long','fb_short','fb_score_long','fb_score_short','fb_valid','fb_box_id'],
                        index=pd.DatetimeIndex([],tz='UTC',name='date'))


class RealtimeDataMixin:
    def _four_defer_missing_exit(self, pair, trade, current_time, component):
        """A delayed hourly batch is not evidence that an open setup failed.

        Call only after price stops, targets, missing-state checks and maximum
        holding time have been evaluated. Never substitute a stale row or
        relax a known invalid row. Backtest missing-data behavior is unchanged.
        """
        if not self._live_context_mode():
            return False
        hour = int(current_time.timestamp()) // 3600 * 3600
        if getattr(self, '_four_exit_wait_hour', None) != hour:
            self._four_exit_wait_hour = hour
            self._four_exit_wait_keys = set()
        key = (component, pair, trade.id)
        if key not in self._four_exit_wait_keys:
            self._four_exit_wait_keys.add(key)
            frame = getattr(self, '_four_frames', {}).get(pair)
            latest = (str(frame.date.iloc[-1]) if isinstance(frame, pd.DataFrame)
                      and not frame.empty else None)
            self._four_log('hourly_exit_waiting_for_data', pair=pair, trade_id=trade.id,
                           component=component, required_hour=hour-3600,
                           latest_hour=latest, price_and_time_protection_active=True)
            logging.getLogger(__name__).warning(
                '%s %s: completed hourly data pending; retain position and existing '
                'stop/target/time protection until the new row is available', component, pair)
        return True

    def analyze(self, pairs):
        if not self._live_context_mode():
            return super().analyze(pairs)
        from freqtrade.strategy import IStrategy
        began=time.monotonic()
        now=datetime.now(timezone.utc)
        raw={p:self.dp.ohlcv(p,self.timeframe) for p in pairs}
        if any(f is None or f.empty for f in raw.values()):
            return
        latest={p:pd.Timestamp(f.date.iloc[-1]) for p,f in raw.items()}
        if len(set(latest.values()))!=1:
            return  # Entry gate remains on the last fully synchronized batch.
        target=next(iter(latest.values()))
        if target+pd.Timedelta(hours=1)>pd.Timestamp(now):
            return
        if target==self._live_context_applied_at:
            return
        # Capture inexpensive closed OHLCV first. The original two-pass adapter
        # needed the first indicator pass solely to capture these snapshots.
        # All context formulas now finish before the one full indicator pass.
        if getattr(self,'_h04_auxiliary_prepared_at',None)!=target:
            for pair,frame in raw.items():
                full=self.closed_history.merge(pair,frame,now)
                self._capture_live_snapshot(full,{'pair':pair})
            if self._prepare_live_context()!=target:
                return
        self.process_only_new_candles=False
        try:
            IStrategy.analyze(self,pairs)
        finally:
            self.process_only_new_candles=True
        failures=list(self._latest_live_context_failures(tuple(pairs),target))
        for pair in pairs:
            frame,_=self.dp.get_analyzed_dataframe(pair,self.timeframe)
            if (frame.empty or pd.Timestamp(frame.date.iloc[-1])!=target
                    or not np.isfinite(float(frame.iloc[-1].get('dynamic_market_breadth',float('nan'))))):
                failures.append(pair)
        if failures:
            self._four_log('batch_rejected',target=target,failures=sorted(set(failures)))
            return
        self._live_context_applied_at=target
        self._four_log('batch_applied',target=target,pairs=len(pairs),elapsed_seconds=time.monotonic()-began,
                       available=(target+pd.Timedelta(hours=1)).isoformat())

    def populate_indicators(self,dataframe,metadata):
        if not self._live_context_mode():return super().populate_indicators(dataframe,metadata)
        cached=getattr(self,'_h04_primary_cache',{}).get(metadata['pair'])
        if cached is not None:
            dates=pd.DatetimeIndex(pd.to_datetime(dataframe.date,utc=True))
            if not pd.DatetimeIndex(cached.date).equals(dates):
                raise ValueError('Parallel primary batch is misaligned')
            result=cached.copy();result.index=dataframe.index
            return result
        pair=metadata['pair'];dates=pd.DatetimeIndex(pd.to_datetime(dataframe.date,utc=True))
        full=self.closed_history.merge(pair,dataframe,datetime.now(timezone.utc))
        full=full.loc[full.date<=dates.max()].reset_index(drop=True)
        result=super().populate_indicators(full,metadata)
        result=result.set_index('date').reindex(dates).reset_index().rename(columns={'index':'date'})
        result.index=dataframe.index
        assert len(result)==len(dataframe)
        return result

    def _prepare_live_context(self):
        target=super()._prepare_live_context()
        if target is None or getattr(self,'four_ready_at',None)==int(target.timestamp())+3600:return target
        frames={p:self._rotation_frames[p].loc[self._rotation_frames[p].date<=target].copy()
                for p in self.rotation.pairs}
        if any(f.empty or pd.Timestamp(f.date.iloc[-1])!=target for f in frames.values()):return None
        self.math_context=long_signal_math.build_context(frames,self.box_p)
        self.recovery_context=recovery_math.build_context(frames,self.recovery_p)
        self.dynamic_context=market_context(frames,int(self.dynamic_profile['ema_hours']))
        if target not in self.dynamic_context.index or not np.isfinite(self.dynamic_context.loc[target,'dynamic_market_breadth']):
            return None
        self._four_frames=frames
        self.box_frames={};self.recovery_frames={}
        self.box_candidates={};self.recovery_candidates={};self.priority_signals={}
        self.box_choices={};self.recovery_choices={};self._ru_consensus=None
        self._portfolio_hour_read_cache={}
        self.four_ready_at=int(target.timestamp())+3600
        self._four_log('market_batch_ready',available=self.four_ready_at,pairs=len(frames),
                       breadth=float(self.dynamic_context.loc[target,'dynamic_market_breadth']),
                       newest_hour=target.isoformat(),oldest_hour=min(f.date.iloc[0].isoformat() for f in frames.values()))
        return target

    def _box_features(self,pair):
        if not self._live_context_mode():return super()._box_features(pair)
        if pair not in getattr(self,'_four_frames',{}):return empty_features()
        if pair not in self.box_frames:
            frames=self._four_frames
            f=self.math_core.features(frames[pair],frames['BTC/USDT:USDT'],self.box_p,
                                      context=self.math_context,pair=pair)
            self.box_frames[pair]=f.set_index('date',drop=False)
        return self.box_frames[pair]

    def _recovery_features(self,pair):
        if not self._live_context_mode():return super()._recovery_features(pair)
        if pair not in getattr(self,'_four_frames',{}):return empty_features()
        if pair not in self.recovery_frames:
            frames=self._four_frames
            f=self.recovery_math.features(frames[pair],frames['BTC/USDT:USDT'],self.recovery_p,
                                          context=self.recovery_context,pair=pair)
            self.recovery_frames[pair]=f.set_index('date',drop=False)
        return self.recovery_frames[pair]

    def _entry_signal_clock(self,current_time):
        if not self._live_context_mode():return super()._entry_signal_clock(current_time)
        now=int(current_time.timestamp())//3600*3600
        if self.four_ready_at!=now or not self._live_entry_batch_gate(current_time)[0]:return None
        return now

    def _entry_reference_ready(self,frame,current):
        return True if self._live_context_mode() else super()._entry_reference_ready(frame,current)

    def _candidate_reference_rate(self,pair,current_time,requested_pair,current_rate,frame,current):
        if not self._live_context_mode():
            return super()._candidate_reference_rate(pair,current_time,requested_pair,current_rate,frame,current)
        return self._rotation_rate(pair,current_time,requested_pair,current_rate)

    def informative_pairs(self):
        from freqtrade.strategy import Trade
        pairs=list(super().informative_pairs())
        if self._live_context_mode():pairs.extend((t.pair,'1m') for t in Trade.get_trades_proxy(is_open=True))
        return list(dict.fromkeys(pairs))
