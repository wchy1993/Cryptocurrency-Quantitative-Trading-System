"""The published H04 long order/risk router, with a dedicated native hourly data feed."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import logging
import os

import pandas as pd
from filelock import FileLock
from freqtrade.enums import CandleType
from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy

from h04_priority_four.legacy import long_signal_math
from h04_priority_four.legacy_runtime import AdaptivePriorityFourLiveFreqtrade
from RegimeShortV3 import volume_budget


def write_state(path, value):
    temp=path.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8') as stream:
        json.dump(value,stream,allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    if os.name=='nt':
        import ctypes
        from ctypes import wintypes
        move=ctypes.WinDLL('kernel32',use_last_error=True).MoveFileExW
        move.argtypes=(wintypes.LPCWSTR,wintypes.LPCWSTR,wintypes.DWORD)
        move.restype=wintypes.BOOL
        if not move(str(temp),str(path),0x1|0x8):
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        os.replace(temp,path)
        fd=os.open(path.parent,os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def prepared_features(frames, parameters, core):
    # All recursive indicators see the retained prefix. Only point-in-time
    # cross-sectional ranks and the short finite retest window use the tail.
    prepared={pair:long_signal_math.indicators(raw).tail(256).reset_index(drop=True)
              for pair,raw in frames.items()}
    context=long_signal_math.build_context(frames,parameters,prepared=prepared)
    result={}
    for pair, raw in frames.items():
        observed=raw.loc[raw.date>=context[pair].date.iloc[0]]
        features=core.features(observed,frames['BTC/USDT:USDT'],parameters,context=context,pair=pair)
        result[pair]=features.set_index('date',drop=False)
    return result


class PullbackSoloRuntime(AdaptivePriorityFourLiveFreqtrade):
    startup_candle_count=96

    def __init__(self, config):
        package=Path(__file__).resolve().parent/'h04_priority_four'
        manifest=(package/'MANIFEST.json').read_bytes()
        if hashlib.sha256(manifest).hexdigest()!=config.get('structural_release_sha256'):
            raise ValueError('Unexpected H04 release')
        for name,checksum in json.loads(manifest)['files'].items():
            if hashlib.sha256((package/name).read_bytes()).hexdigest()!=checksum:
                raise ValueError('Changed H04 dependency: '+name)
        super().__init__(config)
        self.startup_candle_count=96

    def bot_start(self, **kwargs):
        folder=Path(self.config['priority_four_state_dir'])
        folder.mkdir(parents=True,exist_ok=True)
        self._pullback_lock=FileLock(str(folder/'pullback.lock'))
        self._pullback_lock.acquire(timeout=0)
        try:
            opened=Trade.get_trades_proxy(is_open=True)
            identity={'rule':self.PULLBACK_RULE,'database':hashlib.sha256(self.config['db_url'].encode()).hexdigest(),
                      'release':self.config['structural_release_sha256']}
            marker=folder/'pullback_identity.json'
            if marker.is_file():
                if json.loads(marker.read_text(encoding='utf-8'))!=identity:
                    raise ValueError('The saved account belongs to another pullback rule or database')
            elif opened:
                raise ValueError('Existing open positions have no saved pullback account identity')
            else:
                write_state(marker,identity)
            if any(t.enter_tag!='grid_box_long' or t.is_short for t in opened):
                raise ValueError('The standalone long account contains a different open strategy')
            super().bot_start(**kwargs)
        except BaseException:
            self._pullback_lock.release()
            raise

    def ft_bot_cleanup(self):
        try:
            super().ft_bot_cleanup()
        finally:
            if hasattr(self,'_pullback_lock'):
                self._pullback_lock.release()

    def _save_probe_admissions(self):
        if os.name!='nt':
            return super()._save_probe_admissions()
        # The frozen parent's other (disabled) entry route initializes its journal
        # at startup. Windows requires a write-through rename instead of fsync(dir).
        write_state(self.four_state_dir/'probe_admissions_r2.json',self._probe_durable)

    def informative_pairs(self):
        return [(p,'1m') for p in self.config['exchange']['pair_whitelist']]

    def populate_indicators(self, dataframe, metadata):
        return dataframe

    def _closed_frames(self,pairs,target,now):
        frames={}
        for pair in pairs:
            fresh=self.dp.ohlcv(pair,self.timeframe)
            if fresh is None or fresh.empty or pd.Timestamp(fresh.date.iloc[-1])!=target:
                return None
            history=self.closed_history.frames[pair]
            if history.empty:
                # A genuinely new listing starts its own indicator warm-up.
                frames[pair]=self.closed_history.merge(pair,fresh,now)
                continue
            previous=history.date.iloc[-1]
            first=fresh.date.iloc[0]
            if first>previous+pd.Timedelta(hours=1):
                # The exchange drops its last potentially incomplete bar. Include
                # one overlapping native bar and verify EVERY missing hour.
                extra=self.dp._exchange.get_historic_ohlcv(pair,'1h',int(previous.timestamp()*1000),
                          CandleType.FUTURES,until_ms=int((first+pd.Timedelta(hours=1)).timestamp()*1000))
                needed=pd.date_range(previous+pd.Timedelta(hours=1),first,freq='h',inclusive='left')
                if not needed.isin(pd.DatetimeIndex(extra.date)).all():
                    raise ValueError('Incomplete public hourly history for '+pair)
                fresh=pd.concat([extra.loc[extra.date<first],fresh],ignore_index=True)
            retained=self.closed_history.merge(pair,fresh,now)
            frames[pair]=retained.loc[retained.date<=target]
        return frames

    def analyze(self, pairs):
        now=datetime.now(timezone.utc)
        target=pd.Timestamp(now).floor('h')-pd.Timedelta(hours=1)
        if target==getattr(self,'_live_context_applied_at',None):
            return
        self.four_ready_at=None
        if set(pairs)!=set(self.config['exchange']['pair_whitelist']):
            return
        try:
            frames=self._closed_frames(pairs,target,now)
            if frames is None:
                return
            self._four_frames=frames
            self.box_frames=prepared_features(frames,self.box_p,self.math_core)
            self.box_candidates={}; self.box_choices={}; self._portfolio_hour_read_cache={}
            self.process_only_new_candles=False
            IStrategy.analyze(self,pairs)
            for pair in pairs:
                frame,_=self.dp.get_analyzed_dataframe(pair,'1h')
                if frame.empty or frame.date.iloc[-1]!=target:
                    return
                if bool(frame.enter_long.iloc[-1])!=bool(self._box_features(pair).at[target,'fb_long']):
                    return
            self._live_context_applied_at=target
            self.four_ready_at=int(target.timestamp())+3600
        except Exception:
            logging.getLogger(__name__).exception('Long batch incomplete; new entries blocked')
        finally:
            self.process_only_new_candles=True

    def _available_units(self,pair,now):
        frame=self.dp.get_pair_dataframe(pair=pair,timeframe='1m')
        if frame is None or frame.empty:
            return 0.
        dates=pd.DatetimeIndex(frame.date).as_unit('s').asi8
        return volume_budget(dates,frame.volume.to_numpy(dtype=float),now.timestamp())

    def custom_stake_amount(self,pair,current_time,current_rate,proposed_stake,min_stake,
                            max_stake,leverage,entry_tag,side,**kwargs):
        if entry_tag!='grid_box_long' or side!='long':
            return 0.
        try:
            max_stake=min(max_stake,self._available_units(pair,current_time)*current_rate/leverage)
            return super().custom_stake_amount(pair,current_time,current_rate,proposed_stake,
                                               min_stake,max_stake,leverage,entry_tag,side,**kwargs)
        except Exception:
            logging.getLogger(__name__).exception('Long sizing unavailable')
            return 0.

    def populate_entry_trend(self, dataframe, metadata):
        pair = metadata['pair']
        dates = pd.DatetimeIndex(dataframe.date)
        features = self._box_features(pair).reindex(dates)
        decisions = features.loc[features.fb_long.eq(True), 'fb_score_long']
        frame = dataframe.copy()
        frame['enter_long'] = dates.isin(decisions.index).astype(int)
        frame['enter_short'] = 0
        frame['enter_tag'] = None
        frame.loc[frame.enter_long.eq(1), 'enter_tag'] = 'grid_box_long'
        for when, score in decisions.items():
            available = int(when.timestamp()) + 3600
            self.box_candidates.setdefault(available, {})[pair] = (float(score), 1)
        return frame

    def populate_exit_trend(self, dataframe, metadata):
        dataframe['exit_long'] = 0
        dataframe['exit_short'] = 0
        return dataframe

    def priority_target(self, current_time):
        return None

    def _rotation_watch(self, pair, current_time):
        return False

    def confirm_trade_entry(self, pair, order_type, amount, rate, time_in_force,
                            current_time, entry_tag, side, **kwargs):
        if side != 'long' or entry_tag != 'grid_box_long':
            return False
        try:
            if amount>self._available_units(pair,current_time)*(1+1e-10):
                return False
            return super().confirm_trade_entry(pair, order_type, amount, rate, time_in_force,
                                               current_time, entry_tag, side, **kwargs)
        except Exception:
            logging.getLogger(__name__).exception('Long entry validation unavailable')
            return False
