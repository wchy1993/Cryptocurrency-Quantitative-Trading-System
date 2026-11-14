"""Native live adapter for the frozen H04 four-component portfolio.

Two signal calculators, one native portfolio/order owner. No runmode spoofing,
synthetic positions, strategy switching on an open trade, or GUI accounting fork.
"""
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import logging
import math
import time

import pandas as pd
from freqtrade.persistence import Trade
from .composition import H04PortfolioMixin, is_cs08
from .legacy_runtime import AdaptivePriorityFourLiveFreqtrade
from .legacy.live_execution import INTENT_KEY, victim_order
from .continuation.runtime import StructuralRuntime
from .legacy.BreakoutV16GridV15QualityPfCombinedLiveParityFreqtrade import BreakoutV16GridV15QualityPfCombinedLiveParityFreqtrade
from .calculation import contexts, pair_features, long_indicators, synchronized_context
from .legacy import long_signal_math


class H04LiveAdapter(H04PortfolioMixin, AdaptivePriorityFourLiveFreqtrade):
    STRATEGY_VERSION = 'h04_priority_four_v1_20261114'
    MAX_OPEN_TRADES = 4
    max_open_trades = 4
    # Full retained history is loaded from the hash-checked bootstrap. Only the
    # current overlap is downloaded by native Freqtrade on subsequent iterations.
    startup_candle_count = 96

    def __init__(self, config):
        package = Path(__file__).resolve().parent
        manifest = (package / 'MANIFEST.json').read_bytes()
        if config.get('structural_release_sha256') != hashlib.sha256(manifest).hexdigest():
            raise ValueError('H04 release checksum mismatch')
        for name, digest in json.loads(manifest)['files'].items():
            if hashlib.sha256((package / name).read_bytes()).hexdigest() != digest:
                raise ValueError('H04 dependency changed: ' + name)
        if int(config.get('max_open_trades', 0)) != 4:
            raise ValueError('H04 requires four shared portfolio slots')
        profile = json.loads((package / 'continuation/profile.json').read_text())
        if 'rebuild_profile' in config and config['rebuild_profile'] != profile:
            raise ValueError('Frozen H04 economic profile changed')
        config['rebuild_profile'] = profile
        self.comparison_mode = 'cs08_four'
        self.original_impulse_core = True
        self.original_impulse_scope = 'both'
        self._legacy_callback = False
        self._sizing_routes = {}
        self._cs08 = None
        self._cs08_inputs = {}
        super().__init__(config)
        # A legacy parent sets this instance field to 1440 during __init__.
        # Full history is already persisted; native only needs the overlap.
        self.startup_candle_count = 96
        self._cs08 = StructuralRuntime(dict(config))

    # The native order adapter uses the portfolio's identity and callbacks;
    # only its durable C admission journal belongs to the delegate.
    @property
    def journal(self):
        return self._cs08.journal

    @property
    def _entry_transport(self):
        return self._cs08._entry_transport

    @_entry_transport.setter
    def _entry_transport(self, value):
        self._cs08._entry_transport = value

    def _save_journal(self):
        return self._cs08._save_journal()

    def unresolved(self):
        return self._cs08.unresolved()

    def log(self, event, **values):
        return self._cs08.log(event, **values)

    def bot_start(self, **kwargs):
        super().bot_start(**kwargs)
        self._cs08.dp = self.dp
        self._cs08.wallets = self.wallets
        self._cs08.bot_start(**kwargs)
        exchange=self.dp._exchange
        if self.config.get('h04_closed_candle_stream') and hasattr(exchange,'_api_async'):
            from .closed_stream import ClosedCandleStream
            if getattr(exchange,'id',None)!='binance':raise ValueError('H04 public stream requires Binance')
            exchange._h04_closed_stream=ClosedCandleStream(self.config['exchange']['pair_whitelist'],self.log)
            exchange._h04_closed_stream.start()
        from .history_startup import bridge_public_gaps
        bridge_public_gaps(self._cs08.history, self.config['exchange']['pair_whitelist'], self.log)
        # Fill the auxiliary loader's missing suffix from the same closed data,
        # retaining its original historical seed and risk-state format.
        for pair in self.config['exchange']['pair_whitelist']:
            full=self._cs08.history.get(pair,'1h')
            latest=self.closed_history.frames[pair].date.iloc[-1]
            suffix=full.loc[full.date>latest]
            if not suffix.empty:
                self.closed_history.merge(pair,suffix,datetime.now(timezone.utc))
        from .continuation.execution import install
        install(self)
        for trade in Trade.get_trades_proxy(is_open=True):
            if self._component(trade.enter_tag) not in {'breakout', 'grid', 'rotation', 'recovery'}:
                raise ValueError('Unsupported existing trade; explicit reconciliation required')
            if is_cs08(trade.enter_tag) and not trade.get_custom_data('rebuild_plan', None):
                raise ValueError('Existing H04 C trade is missing its durable plan')
        self._four_log('h04_started', version=self.STRATEGY_VERSION,
                       components=['H04', 'original_V2', 'short_rotation', 'Recovery'],
                       max_positions=4, breakout_slots=1, quantity_headroom=.9)

    def informative_pairs(self):
        pairs = list(super().informative_pairs())
        pairs.extend((p, '15m') for p in self.config['exchange']['pair_whitelist'])
        return list(dict.fromkeys(pairs))

    def _prepare_live_context(self):
        began=time.monotonic()
        context,target,missing=synchronized_context(self._live_pair_snapshots,self.dp.current_whitelist())
        if missing or target is None or context.empty:return None
        self._market_context_cache=context
        self._market_context_end=target
        self._live_context_pending_at=target
        self._live_context_wait_signature=None
        if target is None or getattr(self,'four_ready_at',None)==int(target.timestamp())+3600:
            return target
        frames={p:self._rotation_frames[p].loc[self._rotation_frames[p].date<=target].copy()
                for p in self.rotation.pairs}
        if any(f.empty or pd.Timestamp(f.date.iloc[-1])!=target for f in frames.values()):
            return None
        pool=self._cs08._calculator_pool
        jobs={kind:pool.submit(contexts,(kind,frames,param,self.rotation.pairs,target))
              for kind,param in [('recovery',self.recovery_p),
                                 ('dynamic',self.dynamic_profile['ema_hours']),('rotation',self.rotation.p)]}
        prepared=dict(pool.map(long_indicators,((pair,raw,256) for pair,raw in frames.items())))
        self.math_context=long_signal_math.build_context(frames,self.box_p,prepared=prepared)
        self.recovery_context=jobs['recovery'].result()
        self.dynamic_context=jobs['dynamic'].result()
        self.rotation.book,self.rotation.signals=jobs['rotation'].result()
        context_seconds=time.monotonic()-began
        self.rotation.candidates={}
        self.rotation.ready_at=int(self.rotation.book['times'][-1])+3600
        self._rotation_choices={}
        if target not in self.dynamic_context.index or not math.isfinite(float(self.dynamic_context.loc[target,'dynamic_market_breadth'])):
            return None
        self._four_frames=frames
        self.box_frames={};self.recovery_frames={}
        self.box_candidates={};self.recovery_candidates={};self.priority_signals={}
        self.box_choices={};self.recovery_choices={};self._ru_consensus=None
        self._portfolio_hour_read_cache={}
        self._h04_primary_cache={}
        # Workers receive no credentials, native exchange, wallet, or database.
        safe_config=json.loads((Path(__file__).parent/'legacy/frozen_parameters.json').read_text())
        pairs=safe_config.pop('pairs')
        safe_config.update(exchange={'pair_whitelist':pairs},runmode=self.config['runmode'])
        tasks=[]
        for pair,raw in frames.items():
            dates=self.dp.ohlcv(pair,self.timeframe).date
            quarters=self.dp.get_pair_dataframe(pair=pair,timeframe='15m')
            tasks.append((pair,raw,quarters,frames['BTC/USDT:USDT'],safe_config,
                self._market_context_cache,self.dynamic_context,{pair:self.math_context[pair]},
                {pair:self.recovery_context[pair]},
                self.box_p,self.recovery_p,dates))
        # Two pairs share the immutable benchmark/context in one IPC message.
        # Pickle memoization avoids sending those same full prefixes twice.
        for pair,primary,box,recovery in pool.map(pair_features,tasks,chunksize=2):
            self._h04_primary_cache[pair]=primary
            self.box_frames[pair]=box
            self.recovery_frames[pair]=recovery
        self.four_ready_at=int(target.timestamp())+3600
        self._four_log('market_batch_ready',available=self.four_ready_at,pairs=len(frames),
                       breadth=float(self.dynamic_context.loc[target,'dynamic_market_breadth']),
                       newest_hour=target.isoformat(),calculation='parallel_frozen_formulas',
                       context_seconds=context_seconds,total_seconds=time.monotonic()-began)
        return target

    def analyze(self, pairs):
        try:
            return self._profiled_analyze(pairs)
        except Exception as error:
            # Failed input/calculation must not terminate management of open
            # positions or permit entries using a partially updated portfolio.
            self._cs08._ready_hour=None
            self._live_context_applied_at=None
            signature=(int(datetime.now(timezone.utc).timestamp())//3600,repr(error))
            if getattr(self,'_h04_batch_error',None)!=signature:
                logging.getLogger(__name__).exception('H04 batch rejected; native exits remain active')
                self._four_log('h04_batch_rejected',entries_blocked=True,error=repr(error))
                self._h04_batch_error=signature

    def _profiled_analyze(self, pairs):
        if self.config.get('h04_profile_analysis', False):
            import cProfile
            before=self._cs08._ready_hour
            profile=cProfile.Profile()
            try:
                return profile.runcall(self._analyze_closed_market,pairs)
            finally:
                if self._cs08._ready_hour!=before:
                    profile.dump_stats(str(self.study_output/'analysis_profile.pstats'))
        return self._analyze_closed_market(pairs)

    def _analyze_closed_market(self, pairs):
        stream=getattr(getattr(getattr(self,'dp',None),'_exchange',None),'_h04_closed_stream',None)
        if stream is not None and stream.fault:
            raise ValueError(stream.fault)
        now=datetime.now(timezone.utc)
        if self._cs08._ready_hour==int(now.timestamp())//3600*3600:
            return
        # Only pure candle calculators overlap. All Trade, wallet, candidate
        # publication and order callbacks remain on the native owner thread.
        with ThreadPoolExecutor(max_workers=1) as coordinator:
            future=coordinator.submit(self._cs08.prepare_batch,pairs)
            target=self._prime_auxiliary_context(pairs,now)
            if not future.result() or target is None:
                return
        # Native analysis may retry after one pair failed. Re-publication must
        # rebuild C's queues rather than append duplicate candidates.
        self._cs08._events.clear()
        self._cs08._hour_rows.clear()
        super().analyze(pairs)
        c = self._cs08
        target = pd.Timestamp(c._pending_hour - 3600, unit='s', tz='UTC')
        if getattr(self, '_live_context_applied_at', None) != target:
            return
        for pair in pairs:
            frame, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            if frame.empty or frame.date.iloc[-1] != target:
                return
        c._ready_hour = c._pending_hour
        self._h04_batch_error=None
        c._spacing = {p: f.attrs['spacing_state'] for p, f in c._batch.items()}
        c.log('batch_ready', hour=c._ready_hour, pairs=len(pairs),
              total_seconds=time.monotonic()-c._pending_began,
              input_ready_at=c._pending_input,
              within_entry_window=datetime.now(timezone.utc).timestamp()-c._ready_hour <= 30)

    def _prime_auxiliary_context(self,pairs,now):
        raw={p:self.dp.ohlcv(p,self.timeframe) for p in pairs}
        if any(f is None or f.empty for f in raw.values()):return None
        latest={pd.Timestamp(f.date.iloc[-1]) for f in raw.values()}
        if len(latest)!=1:return None
        target=next(iter(latest))
        if target+pd.Timedelta(hours=1)>pd.Timestamp(now):return None
        if getattr(self,'_h04_auxiliary_prepared_at',None)==target:return target
        for pair,frame in raw.items():
            full=self.closed_history.merge(pair,frame,now)
            self._capture_live_snapshot(full,{'pair':pair})
        if self._prepare_live_context()!=target:return None
        self._h04_auxiliary_prepared_at=target
        return target

    def priority_target(self, current_time):
        stream=getattr(getattr(getattr(self,'dp',None),'_exchange',None),'_h04_closed_stream',None)
        if stream is not None and stream.fault:return None
        hour = int(current_time.timestamp())//3600*3600
        if (self._cs08 is None or self._cs08._ready_hour != hour
                or not 0 <= current_time.timestamp()-hour <= 30 or self.unresolved()):
            return None
        return super().priority_target(current_time)

    def confirm_trade_entry(self, pair, order_type, amount, rate, time_in_force,
                            current_time, entry_tag, side, **kwargs):
        # Original impulses otherwise inherit the auxiliary90s live gate via
        # their legacy callback route. Both H04 families share the frozen30s
        # admission window; native additions do not use this initial-entry hook.
        if str(entry_tag or '').startswith('bo_') and not 0<=current_time.timestamp()%3600<=30:
            return False
        stream=getattr(getattr(getattr(self,'dp',None),'_exchange',None),'_h04_closed_stream',None)
        if stream is not None and stream.fault:return False
        # An unknown C submission could already have consumed wallet/slot/pair.
        # It blocks every new entry while all exit handling continues normally.
        if self.unresolved() or self._cs08._ready_hour!=int(current_time.timestamp())//3600*3600:
            return False
        return super().confirm_trade_entry(pair, order_type, amount, rate,
            time_in_force, current_time, entry_tag, side, **kwargs)

    def _priority_victims(self, current_time):
        target = self.priority_target(current_time)
        if target is None:
            return None, []
        opened = list(Trade.get_trades_proxy(is_open=True))
        victims = [t for t in opened if t.pair == target['pair']
                   and self.rebuild_can_yield(t, target, current_time)]
        # H04's own one-position ceiling applies even with free global slots.
        for held in opened:
            if (self._component(held.enter_tag) == 'breakout'
                    and self.rebuild_can_yield(held, target, current_time) and held not in victims):
                victims.append(held)
        remaining = [t for t in opened if t not in victims]
        while len(remaining) >= self.MAX_OPEN_TRADES:
            candidates = sorted([t for t in remaining if self.rebuild_can_yield(t, target, current_time)],
                                key=victim_order)
            if not candidates:
                break
            victims.append(candidates[0])
            remaining.remove(candidates[0])
        return target, victims

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        if is_cs08(trade.enter_tag):
            # Fault/stop protection has precedence over discretionary handoff.
            if trade.get_custom_data('structural_execution_fault', None):
                return 'structural_execution_guard'
            plan = trade.get_custom_data('rebuild_plan', None)
            if not plan:
                return 'structural_missing_plan'
            direction = -1 if trade.is_short else 1
            if direction*(current_rate-plan['stop']) <= 0:
                return 'structural_stop_crossed'
            target, victims = self._priority_victims(current_time)
            if any(t.id == trade.id for t in victims) and not trade.has_open_orders:
                intent = dict(target=target, signal_hour=int(current_time.timestamp())//3600*3600,
                              old_trade_id=trade.id, old_tag=trade.enter_tag,
                              old_side=trade.trade_direction, requested_at=current_time.isoformat())
                trade.set_custom_data(INTENT_KEY, intent)
                Trade.commit()
                self._four_log('handoff_requested', **intent)
                return 'yield_to_breakout'
        return super().custom_exit(pair, trade, current_time, current_rate, current_profit, **kwargs)

    def confirm_trade_exit(self, pair, trade, order_type, amount, rate, time_in_force,
                           exit_reason, current_time, **kwargs):
        if exit_reason == 'yield_to_breakout':
            target, victims = self._priority_victims(current_time)
            return bool(target and any(t.id == trade.id for t in victims)
                        and not trade.has_open_orders and order_type == 'market'
                        and 0 < amount <= trade.amount*(1+1e-10))
        return super().confirm_trade_exit(pair, trade, order_type, amount, rate,
                                         time_in_force, exit_reason, current_time, **kwargs)

    def _probe_evidence_risk(self, trade, entries):
        if not is_cs08(trade.enter_tag):
            return super()._probe_evidence_risk(trade, entries)
        plan = trade.get_custom_data('rebuild_plan', None)
        if not plan or plan['unit'] <= 0:
            raise ValueError('C evidence is missing original unit risk')
        # Native partially-filled/cancelled orders retain the requested amount.
        # Recovery evidence must count actual entry fills, including additions.
        risk = math.fsum(float(o.safe_filled) for o in entries)*float(plan['unit'])
        if not math.isclose(risk, float(trade.get_custom_data('rebuild_filled_risk')), rel_tol=1e-10):
            raise ValueError('C filled risk evidence mismatch')
        return risk

    def ft_bot_cleanup(self):
        c = getattr(self, '_cs08', None)
        if c is not None:
            from .continuation.public_feed import restore
            if getattr(c, 'dp', None) is not None:
                stream=getattr(c.dp._exchange,'_h04_closed_stream',None)
                if stream is not None:
                    stream.stop()
                    del c.dp._exchange._h04_closed_stream
                restore(c.dp._exchange)
            pool = getattr(c, '_calculator_pool', None)
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
            if getattr(c, '_lock', None) is not None:
                c._lock.close()
        return super().ft_bot_cleanup()
