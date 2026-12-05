"""C risk/exit core with closed live inputs and durable native order admission."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import copy
import fcntl
import hashlib
import json
import logging
import math
import multiprocessing
import sys
import time
import uuid
import numpy as np
import pandas as pd
from freqtrade.persistence import Trade,PairLocks
from freqtrade.strategy import IStrategy,stoploss_from_absolute
from .core import StructuralBreakoutCore
from .actual_order_sizing import ActualOrderSizingMixin,install as install_sizing
from .data import ClosedHistory,ProviderMinutes,atomic_json,build_batch,build_incremental,normalize,warm_calculator
from .native_capacity import limits

LOGGER=logging.getLogger(__name__)
FAULT='structural_execution_fault'

class StructuralRuntime(ActualOrderSizingMixin,StructuralBreakoutCore):
    # Native downloads only the live overlap. Indicators and the 1440-hour
    # eligibility check use the verified complete persisted history below.
    startup_candle_count=96
    order_types=dict(entry='market',exit='market',stoploss='market',stoploss_on_exchange=True,
                     stoploss_on_exchange_interval=30,stoploss_price_type='last')
    PACKAGE=Path(__file__).resolve().parent

    def __init__(self,config):
        self.live_mode=str(getattr(config.get('runmode'),'value',config.get('runmode'))) in {'live','dry_run'}
        if not self.live_mode:raise ValueError('Use the frozen research runner for vectorized backtests; replay uses these runtime callbacks directly.')
        manifest_path=self.PACKAGE.parent/'MANIFEST.json'
        manifest_bytes=manifest_path.read_bytes()
        if config.get('structural_release_sha256')!=hashlib.sha256(manifest_bytes).hexdigest():
            raise ValueError('Release digest mismatch')
        for name,digest in json.loads(manifest_bytes)['files'].items():
            if hashlib.sha256((self.PACKAGE.parent/name).read_bytes()).hexdigest()!=digest:
                raise ValueError('Release source changed: '+name)
        profile_bytes=(self.PACKAGE/'profile.json').read_bytes()
        profile=json.loads(profile_bytes)
        contract=hashlib.sha256(profile_bytes).hexdigest()
        if config.get('structural_profile_sha256')!=contract:raise ValueError('Profile digest mismatch')
        if int(config.get('max_open_trades',0))!=4 or config.get('trading_mode')!='futures' or config.get('margin_mode')!='isolated':
            raise ValueError('H04 requires four shared isolated futures slots')
        if float(config.get('fee',0))!=.0008:raise ValueError('Risk planning retains C side-cost 0.0008')
        self.universe=json.loads((self.PACKAGE/'universe.json').read_text())
        latest=json.loads((self.PACKAGE/'fixed_pairs.json').read_text())
        if set(latest)!=set(self.universe['weeks'][sorted(self.universe['weeks'])[-1]]['members']):raise ValueError('Pool membership/order contract mismatch')
        if config['exchange']['pair_whitelist']!=latest:raise ValueError('Fixed 50-pair universe/order changed')
        config=dict(config,rebuild_profile=profile,research_output=config['structural_output'])
        super().__init__(config)
        self.contract=contract;self.study_output.mkdir(parents=True,exist_ok=True)
        self.state_dir=Path(config['structural_state_dir']);self.state_dir.mkdir(parents=True,exist_ok=True)
        self._lock=(self.state_dir/'runtime.lock').open('a')
        fcntl.flock(self._lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.journal_path=self.state_dir/'admissions.json'
        identity=dict(profile_sha256=contract,db_url=config['db_url'])
        self.journal=json.loads(self.journal_path.read_text()) if self.journal_path.exists() else dict(identity=identity,orders=[])
        if self.journal['identity']!=identity:raise ValueError('State belongs to another profile/database')
        self._save_journal();self._entry_transport=None;self._ready_hour=None;self._batch={};self._batch_attempt=None
        self._minutes=ProviderMinutes(self);self._spacing=None

    def version(self):return 'h04_continuation_adapter_v1_20261114'

    def log(self,event,**values):
        with (self.study_output/'runtime_events.jsonl').open('a') as f:
            f.write(json.dumps(dict(event=event,at=datetime.now(timezone.utc).isoformat(),**values),default=str,allow_nan=False)+'\n')

    def _save_journal(self):atomic_json(self.journal_path,self.journal)

    def bot_start(self,**kwargs):
        import freqtrade
        if freqtrade.__version__!='2026.6':raise ValueError('Native adapter audited for Freqtrade 2026.6')
        if not self.order_types.get('stoploss_on_exchange') or self.order_types['entry']!='market' or self.order_types['exit']!='market':
            raise ValueError('Market execution and exchange stops are required')
        self.history=ClosedHistory(self.config['structural_bootstrap'],self.config['structural_history_manifest'],
            self.state_dir/'history',datetime.now(timezone.utc))
        from .public_feed import install as install_public_feed
        install_public_feed(self.dp._exchange,self.startup_candle_count)
        # Freqtrade removes its temporary strategy-path import context after
        # resolving the class. Spawned calculation workers need the pinned
        # package directory explicitly; they receive no exchange object.
        package_root=str(self.PACKAGE.parents[1])
        if package_root not in sys.path:sys.path.insert(0,package_root)
        workers=int(self.config.get('structural_calculation_workers',3))
        if not 1<=workers<=8:raise ValueError('Calculation workers must be between1and8')
        self._calculator_pool=ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'))
        list(self._calculator_pool.map(warm_calculator,range(workers)))
        self.log('started',version=self.version(),dry_run=self.config['dry_run'],profile_sha256=self.contract)

    def ft_bot_cleanup(self):
        from .public_feed import restore as restore_public_feed
        if self.dp is not None:restore_public_feed(self.dp._exchange)
        pool=getattr(self,'_calculator_pool',None)
        if pool is not None:pool.shutdown(wait=True,cancel_futures=True)
        try:return super().ft_bot_cleanup()
        finally:self._lock.close()

    def informative_pairs(self):
        pairs=[(p,'15m') for p in self.config['exchange']['pair_whitelist']]
        pairs.extend((t.pair,'1m') for t in Trade.get_trades_proxy(is_open=True))
        return list(dict.fromkeys(pairs))

    def bot_loop_start(self,current_time,**kwargs):self._minutes.asof=current_time

    def prepare_batch(self,pairs):
        now=datetime.now(timezone.utc);hour=int(now.timestamp())//3600*3600
        self._minutes.asof=now
        if self._ready_hour==hour:return False
        if getattr(self,'_pending_hour',None)==hour:return True
        try:
            total_began=time.monotonic()
            target=pd.Timestamp(hour-3600,unit='s',tz='UTC')
            for pair in self.config['exchange']['pair_whitelist']:
                h=self.dp.get_pair_dataframe(pair=pair,timeframe='1h')
                q=self.dp.get_pair_dataframe(pair=pair,timeframe='15m')
                if h is None or q is None or h.empty or q.empty:return
                h=self.history.merge(pair,'1h',h,now);q=self.history.merge(pair,'15m',q,now)
                if h.empty or q.empty or h.date.iloc[-1]!=target or q.date.iloc[-1]<target+pd.Timedelta(minutes=45):return
            began=time.monotonic()
            hourly={p:self.history.get(p,'1h') for p in self.universe['union_pairs']}
            quarters={p:self.history.get(p,'15m') for p in self.universe['union_pairs']}
            self._batch=(build_batch(hourly,quarters,self.universe,self.profile,now) if self._spacing is None else
                         build_incremental(hourly,quarters,self.universe,self.profile,now,self._spacing,self._calculator_pool,output_rows=128))
            self._events=defaultdict(list);self._hour_rows.clear()
            self._pending_hour=hour
            self._pending_began=total_began
            self._pending_input=now.isoformat()
            return True
        except Exception as e:
            if self._batch_attempt!=hour:
                self.log('batch_rejected',hour=hour,error=repr(e));LOGGER.exception('Closed batch unavailable')
                self._batch_attempt=hour

    def populate_indicators(self,dataframe,metadata):
        full=self._batch[metadata['pair']].set_index('date')
        out=full.reindex(pd.DatetimeIndex(pd.to_datetime(dataframe.date,utc=True))).reset_index()
        out.index=dataframe.index
        return out

    def populate_entry_trend(self,dataframe,metadata):
        f=dataframe.copy();pair=metadata['pair']
        valid=f.family.isin([1,-1,2,-2]) & np.isfinite(f.entry_score)
        valid &= np.isfinite(f.entry_stop_distance) & f.entry_stop_distance.gt(0) & f.age.ge(1440)
        f.loc[~valid,'family']=0
        f['enter_long']=(f.family>0).astype(int);f['enter_short']=(f.family<0).astype(int)
        tags={1:'bo_rebuild_impulse_long',-1:'bo_rebuild_impulse_short',2:'bo_rebuild_continuation_long',-2:'bo_rebuild_continuation_short'}
        f['enter_tag']=f.family.map(tags)
        available=pd.DatetimeIndex(f.date).as_unit('s').asi8+3600
        self._frames[pair]=(available,f)
        row=f.iloc[-1]
        if row.family:
            stamp=int(pd.Timestamp(row.date).timestamp())+3600
            self._events[stamp].append(dict(pair=pair,tag=row.enter_tag,side='short' if row.family<0 else 'long',
                score=float(row.entry_score),available=stamp))
        return f

    def unresolved(self):
        return [r for r in self.journal['orders'] if r['phase'] in {'submitting','uncertain','acknowledged'}]

    def priority_target(self,current_time):
        stamp=current_time.timestamp();hour=int(stamp)//3600*3600
        if self._ready_hour!=hour or stamp-hour>30 or self.unresolved():return None
        consumed={(r['pair'],r['plan']['source_available']) for r in self.journal['orders'] if r['kind']=='initial' and r['phase']!='approved'}
        self._used_signals.update(consumed)
        choices=[e for e in self._events.get(hour,[]) if (e['pair'],hour) not in self._used_signals
                 and (e['pair'],hour) not in self._denied_candidates
                 and not PairLocks.is_pair_locked(e['pair'],current_time,e['side'])]
        return min(choices,key=lambda e:(-e['score'],e['pair'])) if choices else None

    def custom_stake_amount(self,pair,current_time,current_rate,proposed_stake,min_stake,max_stake,leverage,entry_tag,side,**kwargs):
        try:
            result=super().custom_stake_amount(pair,current_time,current_rate,proposed_stake,min_stake,max_stake,leverage,entry_tag,side,**kwargs)
            if result:self._entry_plans[(pair,side=='short')].update(leverage=float(leverage),admitted_quantity=float(result)*leverage/current_rate)
            return result
        except Exception:
            LOGGER.exception('Stake calculation denied');return 0.

    def confirm_trade_entry(self,pair,order_type,amount,rate,time_in_force,current_time,entry_tag,side,**kwargs):
        try:
            opened=Trade.get_trades_proxy(is_open=True)
            if order_type!='market' or len(opened)>=4 or any(
                    t.pair==pair or str(t.enter_tag or '').startswith('bo_') for t in opened):return False
            if not self.config.get('dry_run') and any(float(p.get('contracts') or 0)>0 for p in self.dp._exchange.fetch_positions(pair)):
                return False
            if not super().confirm_trade_entry(pair,order_type,amount,rate,time_in_force,current_time,entry_tag,side,**kwargs):return False
            plan=copy.deepcopy(self._entry_plans[(pair,side=='short')])
            direction=-1 if side=='short' else 1
            risk=amount*(direction*(rate-plan['stop'])+self.config['fee']*(rate+plan['stop']))
            if (not 0<risk<=plan['budget']+1e-8 or amount>self._headroom_remaining(pair)+1e-10
                or amount>plan['admitted_quantity']*(1+1e-10)):return False
            leverage=self._entry_leverages.get((pair,int(current_time.timestamp())),None)
            # Native resolver stores the precise selected leverage on the plan.
            leverage=plan.get('leverage',leverage)
            if leverage is None:return False
            record=dict(id=uuid.uuid4().hex,client_id='sc'+uuid.uuid4().hex[:28],kind='initial',phase='approved',
                pair=pair,side=side,tag=entry_tag,quantity=float(amount),rate=float(rate),leverage=float(leverage),
                approved_at=current_time.timestamp(),plan=plan,trade_id=None)
            self.journal['orders'].append(record);self._save_journal();self._entry_transport=record['id']
            return True
        except Exception:
            LOGGER.exception('Entry denied before submission');return False

    def leverage(self,*args,**kwargs):
        result=super().leverage(*args,**kwargs)
        return result

    def _admission(self,trade,order):
        rows=[r for r in self.journal['orders'] if str(r.get('exchange_order_id',''))==str(order.order_id)
              and r['pair']==trade.pair and r['side']==('short' if trade.is_short else 'long')]
        if len(rows)!=1:raise ValueError('Fill lacks unique durable admission')
        return rows[0]

    @staticmethod
    def _filled_average(trade):
        entries=trade.select_filled_orders(trade.entry_side)
        amount=math.fsum(float(o.safe_filled) for o in entries)
        if amount<=0:raise ValueError('Position has no actual entry fills')
        return math.fsum(float(o.safe_filled)*float(o.safe_price) for o in entries)/amount

    def order_filled(self,pair,trade,order,current_time,**kwargs):
        if order.ft_order_side!=trade.entry_side or float(order.safe_filled)<=0:return
        record=None
        try:
            record=self._admission(trade,order)
            signature=[str(order.order_id),float(order.safe_filled),float(order.safe_price)]
            done=trade.get_custom_data('structural_processed_fills',[]) or []
            if signature in done:return
            plan=trade.get_custom_data('rebuild_plan',None)
            side=-1 if trade.is_short else 1
            if not plan:
                plan=copy.deepcopy(record['plan'])
                actual=float(order.safe_price)
                plan.update(anchor=actual,peak=side*actual,opened=trade.open_date_utc.timestamp())
                plan['unit']=side*(actual-plan['stop'])+self.config['fee']*(actual+plan['stop'])
                if plan['unit']<=0:raise ValueError('Fill crossed structural stop')
                plan['target']=min(plan['target'],plan['budget']/plan['unit'])
            if record['kind']=='addition':plan['added']=True
            trade.set_custom_data('rebuild_plan',plan)
            ratio=stoploss_from_absolute(plan['stop'],current_rate=trade.open_rate,is_short=trade.is_short,leverage=trade.leverage)
            trade.adjust_stop_loss(trade.open_rate,-abs(ratio),allow_refresh=True)
            average=self._filled_average(trade)
            risk=trade.amount*(side*(average-plan['stop'])+self.config['fee']*(average+plan['stop']))
            maximum=limits(self.dp.market(pair))[1]*.9
            # Preserve actual filled risk for the closed-evidence recovery
            # ledger even when slippage forces this position to exit.
            trade.set_custom_data('initial_atr',plan['atr']);trade.set_custom_data('initial_unit_risk',plan['unit'])
            qty=sum(float(o.safe_filled) for o in trade.select_filled_orders(trade.entry_side))
            trade.set_custom_data('rebuild_filled_risk',qty*plan['unit'])
            if risk>plan['budget']+trade.amount*self.dp.market(pair)['precision']['price']+1e-8 or trade.amount>maximum+1e-10:
                raise ValueError('Actual filled position exceeds frozen budget/cap')
            trade.set_custom_data('rebuild_plan',plan)
            trade.set_custom_data('structural_processed_fills',[*done,signature])
            record.update(phase='filled',trade_id=trade.id);self._save_journal();Trade.commit()
            self.log('fill_validated',trade_id=trade.id,order_id=order.order_id,risk=risk,budget=plan['budget'],
                     average=average,quantity=trade.amount,stop=plan['stop'])
        except Exception as e:
            trade.set_custom_data(FAULT,dict(reason=repr(e),at=current_time.isoformat()));Trade.commit()
            if record is not None:
                # This is a known executed fill, not an uncertain submission.
                # The persisted fault still requires exit, but a closed unsafe
                # trade must not permanently block every later admission.
                record.update(phase='filled_guarded',trade_id=trade.id);self._save_journal()
            LOGGER.exception('Actual fill requires protective exit')

    def _protection(self,pair,trade,now):
        self._minutes.asof=now
        return super()._protection(pair,trade,now)

    def adjust_trade_position(self,trade,current_time,current_rate,current_profit,min_stake,max_stake,
                              current_entry_rate,current_exit_rate,current_entry_profit,current_exit_profit,**kwargs):
        try:
            if trade.get_custom_data(FAULT,None) or any(r.get('trade_id')==trade.id and r['phase'] in {'submitting','uncertain','acknowledged','filled'} and r['kind']=='addition' for r in self.journal['orders']):return None
            self._minutes.asof=current_time
            minute=current_time.replace(second=0,microsecond=0)
            return super().adjust_trade_position(trade,minute,current_rate,current_profit,min_stake,max_stake,
                current_entry_rate,current_exit_rate,current_entry_profit,current_exit_profit,**kwargs)
        except Exception:
            LOGGER.exception('Addition denied');return None

    def custom_exit(self,pair,trade,current_time,current_rate,current_profit,**kwargs):
        if trade.get_custom_data(FAULT,None):return 'structural_execution_guard'
        plan=trade.get_custom_data('rebuild_plan',None)
        if not plan:return 'structural_missing_plan'
        side=-1 if trade.is_short else 1
        if side*(current_rate-plan['stop'])<=0:return 'structural_stop_crossed'
        # Shared H04 owner handles native priority handoff.
        return super().custom_exit(pair,trade,current_time,current_rate,current_profit,**kwargs)

    def lock_pair(self,pair,until,reason=None,side='*'):
        if reason=='Auto lock' and not Trade.get_trades_proxy(pair=pair,is_open=True):
            closed=sorted(Trade.get_trades_proxy(pair=pair,is_open=False),key=lambda t:(t.close_date_utc,t.id))
            t=closed[-1] if closed else None;intent=t.get_custom_data('structural_handoff',None) if t else None
            if t and t.exit_reason=='yield_to_breakout' and intent and 0<=until.timestamp()-intent['hour']<=30:return
        return super().lock_pair(pair,until,reason=reason,side=side)
