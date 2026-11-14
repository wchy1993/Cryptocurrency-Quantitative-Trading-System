"""Independent structural Breakout research strategy. Deliberately BACKTEST ONLY.

No old strategy-risk inheritance. Reuses only audited exchange-size execution
helpers; signals, stop management, account risk and recovery are implemented here.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import json
from regime_policy import regime_decision, merge_budget
from hybrid_management import confirmed_floor
from runner_policy import lab_runner_applies, legacy_runner_eligible, short_runner_market_confirmed
import math

import numpy as np
import pandas as pd
from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy, stoploss_from_absolute
from ccxt import ROUND_DOWN, ROUND_UP
from freqtrade.exchange.exchange_utils import price_to_precision

from priority_four_v2.actual_order_sizing import ActualOrderSizingMixin, install as install_actual_sizing
from priority_four_v2.native_capacity import limits
from priority_four_v2.quantity_precision import representable_stake
from lazy_minutes import MinuteStore
from rebuild_features import signals
from management_policy import structural_failure, runner_applies, runner_still_valid, entry_risk_scale, entry_rearmed, confirmation_advances, slow_management, preserve_tail, short_reversal, failed_short_level, short_budget_recovery, short_protection_crossed
from rebuild_risk import risk_state, added_quantity, signal_cohort, cohort_confirmation, fragile_path,continuation_share,family_risk
from management_policy import long_protection_crossed


class StructuralBreakoutCore(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = '1h'
    startup_candle_count = 1440
    can_short = True
    process_only_new_candles = True
    ignore_buying_expired_candle_after = 30
    minimal_roi = {'0': 1000.}
    stoploss = -.99
    use_custom_stoploss = True
    trailing_stop = False
    use_exit_signal = True
    exit_profit_only = False
    position_adjustment_enable = True
    max_entry_position_adjustment = 1
    max_open_trades = 1
    order_types = {'entry': 'market', 'exit': 'market', 'stoploss': 'market', 'stoploss_on_exchange': False}
    order_time_in_force = {'entry': 'GTC', 'exit': 'GTC'}

    def __init__(self, config):
        assert str(getattr(config.get('runmode'), 'value', config.get('runmode'))) == 'backtest'
        assert config.get('dry_run') and not config.get('api_server', {}).get('enabled')
        super().__init__(config)
        self.profile = dict(config['rebuild_profile'])
        assert self.profile.get('lab_management') in (None, 'long_floor', 'short_floor'), 'Only independently adapted management mechanisms may run natively.'
        self.study_output = Path(config['research_output'])
        self.execution_sizing_policy = dict(mode='hard_headroom', soft_start=.5, soft_ceiling=.9)
        self._ru_unsafe_entries = set()
        self._entry_leverages = {}
        self._frames = {}
        self._hour_rows = {}
        self._events = defaultdict(list)
        self._entry_plans = {}
        self._used_signals = set()
        self._denied_candidates = set()
        self._risk_cache = None
        self._minutes = MinuteStore(config['weekly_minute_store'])

    def version(self):
        return 'c_short_quality_r1_20261112'

    def bot_start(self, **kwargs):
        install_actual_sizing(self)
        (self.study_output / 'REBUILD_PROFILE.json').write_text(json.dumps(self.profile, indent=2) + '\n')
        (self.study_output/'REBUILD_IDENTITY.json').write_text(json.dumps(dict(strategy=type(self).__name__,
            version=self.version(),independent_signal_and_risk=True,execution_helpers='frozen actual_order_sizing'),indent=2)+'\n')

    @staticmethod
    def _component(tag):
        return 'breakout'

    @staticmethod
    def is_box(tag):
        return False

    @staticmethod
    def is_recovery(tag):
        return False

    def populate_indicators(self, dataframe, metadata):
        pair = metadata['pair']
        stem = pair.replace('/', '_').replace(':', '_')
        cached = pd.read_feather(Path(self.config['rebuild_features']) / f'{stem}.feather')
        if self.profile.get('legacy_signals', False):
            legacy = pd.read_feather(Path(self.config['rebuild_legacy_signals']) / f'{stem}.feather')
            cached = cached.merge(legacy, on='date', how='left', validate='one_to_one')
        f = dataframe[['date', 'open', 'high', 'low', 'close', 'volume']].copy()
        f['date'] = pd.to_datetime(f.date, utc=True).dt.as_unit('ns')
        extra = [c for c in cached if c not in f or c == 'date']
        f = f.merge(cached[extra], on='date', how='left', validate='one_to_one')
        # Build event spacing from the full cached history, so startup slicing
        # cannot manufacture a new first signal or reset a cooldown.
        chosen = signals(cached, self.profile).set_index('date')
        for c in ['family', 'entry_score', 'entry_stop_distance', 'management_failed_long', 'management_failed_short', 'management_short_trend_broken','short_turnup','short_structural_stop','roc8_runner']:
            f[c] = chosen[c].reindex(f.date).to_numpy()
        return f

    def populate_entry_trend(self, dataframe, metadata):
        f = dataframe.copy()
        pair = metadata['pair']
        # Missing feature-cache rows can appear after historical OHLCV gap
        # filling. NaN != 0 is True: never enqueue those rows as candidates.
        valid = f.family.isin([1, -1, 2, -2]) & np.isfinite(f.entry_score)
        valid &= np.isfinite(f.entry_stop_distance) & f.entry_stop_distance.gt(0) & f.age.ge(1440)
        invalid = f.family.ne(0) & ~valid
        if invalid.any():
            with (self.study_output / 'invalid_priority_rows.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(pair=pair, rows=int(invalid.sum()),
                    first=str(f.loc[invalid, 'date'].min()), last=str(f.loc[invalid, 'date'].max()))) + '\n')
        f.loc[~valid, 'family'] = 0
        f['enter_long'] = (f.family > 0).astype(int)
        f['enter_short'] = (f.family < 0).astype(int)
        f['enter_tag'] = None
        tags = {1: 'bo_rebuild_impulse_long', -1: 'bo_rebuild_impulse_short', 2: 'bo_rebuild_continuation_long', -2: 'bo_rebuild_continuation_short'}
        for family, tag in tags.items():
            f.loc[f.family.eq(family), 'enter_tag'] = tag
        available = pd.DatetimeIndex(f.date).as_unit('s').asi8 + 3600
        self._frames[pair] = (available, f)
        for row in f.loc[f.family.ne(0)].itertuples():
            stamp = int(pd.Timestamp(row.date).timestamp()) + 3600
            self._events[stamp].append(dict(pair=pair, tag=row.enter_tag, side='short' if row.family < 0 else 'long',
                                            score=float(row.entry_score), available=stamp))
        folder = self.study_output / 'rebuild_signals'
        folder.mkdir(exist_ok=True)
        f.to_feather(folder / (pair.replace('/', '_').replace(':', '_') + '.feather'))
        return f

    def populate_exit_trend(self, dataframe, metadata):
        dataframe['exit_long'] = 0
        dataframe['exit_short'] = 0
        return dataframe

    def _row(self, pair, now):
        times, frame = self._frames[pair]
        stamp = now.timestamp()
        i = int(np.searchsorted(times, math.floor(stamp), side='right')) - 1
        if i < 0 or stamp - times[i] >= 3600:
            return None
        if self.profile.get('cache_strategy_state',False):
            cached=self._hour_rows.get(pair)
            if cached is None or cached[0]!=i:
                cached=self._hour_rows[pair]=(i,frame.iloc[i])
            row=cached[1]
        else:
            row = frame.iloc[i]
        assert times[i]<=stamp
        return row

    def _latest_signal_row(self, pair, component, now):
        return self._row(pair, now)

    def priority_target(self, current_time):
        stamp = int(current_time.timestamp())
        if stamp % 3600 > 30:
            return None
        hour = stamp // 3600 * 3600
        choices = [e for e in self._events.get(hour, []) if (e['pair'], hour) not in self._used_signals
                   and (e['pair'], hour) not in self._denied_candidates]
        if self.profile.get('management_reclaim_rearm'):
            records=self._records(current_time)
            choices=[e for e in choices if entry_rearmed(self.profile,e['pair'],self._row(e['pair'],current_time),records,stamp)]
        return min(choices, key=lambda e: (-e['score'], e['pair'])) if choices else None

    def rebuild_can_yield(self, trade, target, now):
        if self.profile.get('runner_yield_impulse') and 'impulse' in str(target['tag']):
            plan=trade.get_custom_data('rebuild_plan',{})
            if plan and lab_runner_applies(self.profile,plan['family']) and now.timestamp()-plan['opened']>=72000:
                return True
        if (self.profile.get('management_short_retest') or self.profile.get('management_short_rejection') or self.profile.get('short_v2_original_priority')) and trade.enter_tag=='bo_rebuild_continuation_short':
            return target['tag']!='bo_rebuild_continuation_short'
        if self.profile.get('management_runner_yield'):
            plan=trade.get_custom_data('rebuild_plan',{})
            if plan and runner_applies(self.profile,plan['family']) and now.timestamp()-plan['opened']>=72000:
                return True
        return bool(self.profile.get('preempt_continuation',False)
            and 'continuation' in str(trade.enter_tag) and 'impulse' in str(target['tag']))

    def leverage(self, pair, current_time, current_rate, proposed_leverage, max_leverage, entry_tag, side, **kwargs):
        return max(1., min(10., float(max_leverage)))

    def _records(self, current_time):
        records = []
        for t in Trade.get_trades_proxy(is_open=False):
            closed = t.close_date_utc
            if closed is None or closed > current_time:
                continue
            plan = t.get_custom_data('rebuild_plan', None)
            if not plan:
                continue
            initial = float(t.get_custom_data('rebuild_filled_risk', 0.))
            if initial > 0:
                records.append(dict(id=t.id, closed=closed.timestamp(), side=-1 if t.is_short else 1,
                                    profit=float(t.close_profit_abs), r=float(t.close_profit_abs) / initial,
                                    cohort=plan.get('cohort'),family=plan['family'],pair=t.pair,level=plan['level']))
        return records

    def _risk(self, now):
        # At initial entry there is no other position: settled capital is the
        # risk reference. Unrealized positive peaks cannot permanently throttle it.
        cash = float(self.wallets.get_total_stake_amount()) / float(self.config.get('tradable_balance_ratio', 1.))
        count = len(Trade.get_trades_proxy(is_open=False))
        key = (int(now.timestamp()), cash, count)
        if self._risk_cache is None or self._risk_cache[0] != key:
            value = risk_state(self._records(now), now.timestamp(), cash,
                enabled=bool(self.profile.get('governor', False)), probe=bool(self.profile.get('probe', False)))
            self._risk_cache = key, (cash, value)
        return self._risk_cache[1]

    def _round_stop(self, pair, price, short):
        market = self.dp.market(pair)
        return float(price_to_precision(price, market['precision']['price'], self.dp._exchange.precisionMode,
                                        rounding_mode=ROUND_UP if short else ROUND_DOWN))

    def _market_stop_plan(self, pair, rate, atr_value, is_short):
        plan = self._entry_plans.get((pair, is_short))
        return SimpleNamespace(hard_stop=plan['stop']) if plan else None

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, min_stake, max_stake,
                            leverage, entry_tag, side, **kwargs):
        row = self._row(pair, current_time)
        if row is None or not row.family:
            return 0.
        direction = -1 if side == 'short' else 1
        if (int(row.family) < 0) != (direction < 0):
            return 0.
        distance = float(row.entry_stop_distance)
        if abs(row.family) == 2:
            distance += direction*(current_rate - float(row.close))
        elif (getattr(row,'short_structural_stop',False)==True) or (self.profile.get('management_short_structure') and row.family==-1) or self.profile.get('initial_stop_model')=='structure' or (self.profile.get('structural_stop_cohort') and
            (row.family==1 and row.body_atr>=2.8 or self.profile.get('structural_stop_cohort')=='fragile' and row.family==-1 and row.volume_ratio<2.)):
            distance+=direction*(current_rate-float(row.close))
        if distance <= 0 or not math.isfinite(distance):
            return 0.
        stop = self._round_stop(pair, current_rate - direction * distance, direction < 0)
        fee = float(self.config['fee'])
        unit = direction * (current_rate - stop) + fee * (current_rate + stop)
        if unit <= 0:
            return 0.
        cash, state = self._risk(current_time)
        local = state['sides'][direction]
        family_scale=float(self.profile.get('continuation_risk_scale',1.)) if abs(row.family)==2 else 1.
        allocation=None
        if self.profile.get('adaptive_continuation_risk') and row.family==2:
            allocation=continuation_share(self._records(current_time),current_time.timestamp())
            family_scale*=allocation['fraction']
        context_scale=entry_risk_scale(self.profile,row)
        family_scale*=context_scale
        target_risk=float(self.profile.get('risk_fraction',.015))
        market_prior=None
        if self.profile.get('market_risk_prior') and abs(row.family)!=2:
            market_prior=float(row.bo_risk_pct)
            assert math.isfinite(market_prior) and market_prior>0
            target_risk=min(target_risk,market_prior)
        budget = cash * target_risk * local['scale'] * family_scale
        budget_recovery=None
        if self.profile.get('family_budget_recovery') and (abs(row.family)!=2 or self.profile['family_budget_recovery']=='all'):
            budget_recovery=family_risk(self._records(current_time),current_time.timestamp(),int(row.family))
            if row.family==-1 and self.profile.get('management_short_cohort_budget'):
                cohort_name=signal_cohort(direction,float(row.body_atr),float(row.volume_ratio),abs(int(row.family)))
                local_evidence=cohort_confirmation(self._records(current_time),current_time.timestamp(),direction,cohort_name)
                budget_recovery=short_budget_recovery(self.profile,int(row.family),budget_recovery,local_evidence)
            budget *= budget_recovery['fraction']
        regime = None
        if self.profile.get('regime_soft_mode'):
            regime = regime_decision(self.profile, row)
            budget = merge_budget(budget, budget_recovery['fraction'] if budget_recovery else 1., regime)
        if self.profile.get('diagnostic_fixed_budget') is not None:
            assert self.profile.get('diagnostic_side') in {'long','short'}
            budget = float(self.profile['diagnostic_fixed_budget'])
            assert math.isfinite(budget) and budget > 0
        target = min(budget / unit, cash * float(self.profile.get('gross_limit',3.)) / current_rate)
        cohort=signal_cohort(direction,float(row.body_atr),float(row.volume_ratio),abs(int(row.family)))
        fraction=local['probe_fraction']
        evidence=None
        if self.profile.get('probe_always',False) and abs(row.family)!=2:fraction=.25
        if self.profile.get('probe_model')=='cohort' and abs(row.family)!=2:
            evidence=cohort_confirmation(self._records(current_time),current_time.timestamp(),direction,cohort)
            fraction=evidence['fraction']
        if self.profile.get('probe_model')=='structural' and cohort in {'impulse_expanded','breakdown_thin'}:fraction=.25
        if self.profile.get('probe_model')=='path_quality' and abs(row.family)!=2 and fragile_path(row):fraction=.25
        quantity = target * fraction
        quantity = min(quantity, self._headroom_remaining(pair))
        floor = lambda q: self.dp._exchange.amount_to_contract_precision(pair, q)
        stake, quantity = representable_stake(quantity, current_rate, leverage, float(min_stake or 0.),
            min(float(max_stake), float(self.wallets.get_available_stake_amount())), floor)
        min_q, _, min_cost, _ = limits(self.dp.market(pair))
        if not stake or quantity < min_q or quantity * current_rate < min_cost:
            self._denied_candidates.add((pair, int(current_time.timestamp()) // 3600 * 3600))
            return 0.
        self._entry_plans[(pair, direction < 0)] = dict(anchor=float(current_rate), stop=stop, initial_stop=stop,
            unit=unit, target=target, budget=budget, fraction=fraction, family=int(row.family),
            score=float(row.entry_score), atr=float(row.atr), opened=current_time.timestamp(),
            level=float(row.close if abs(row.family) == 2 else row.upper_band if direction > 0 else row.lower_band),
            peak=direction * current_rate, added=False, risk_state=state,
            context_scale=context_scale,cash_at_entry=cash,risk_scale=local['scale'],family_scale=family_scale,budget_recovery=budget_recovery,regime_decision=regime,
            cohort=cohort,evidence=evidence,allocation=allocation,market_prior=market_prior,target_risk=target_risk,original_score=int(row.get('bo_score',0)),
            capture=bool(row.get('bo_capture',False)),long_floor=bool(row.get('bo_long_floor',False)),
            source_available=int(pd.Timestamp(row.date).timestamp()) + 3600)
        return stake

    def confirm_trade_entry(self, pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side, **kwargs):
        chosen = self.priority_target(current_time)
        return bool(chosen and chosen['pair'] == pair and chosen['tag'] == entry_tag and
                    (pair, side == 'short') in self._entry_plans)

    def order_filled(self, pair, trade, order, current_time, **kwargs):
        if order.ft_order_side != trade.entry_side:
            return
        if trade.nr_of_successful_entries == 1:
            plan = dict(self._entry_plans[(pair, trade.is_short)])
            # Freqtrade rounds its aggregate open_rate to today's tick, even
            # when a historical native order has a finer actual fill price.
            # The frozen entry anchor and budget follow the real fill ledger.
            assert math.isclose(float(order.safe_price),plan['anchor'],rel_tol=1e-10), (order.safe_price,plan['anchor'])
            trade.set_custom_data('rebuild_plan', plan)
            trade.set_custom_data('initial_atr', plan['atr'])
            trade.set_custom_data('initial_unit_risk', plan['unit'])
            self._used_signals.add((pair, int(trade.open_date_utc.timestamp()) // 3600 * 3600))
            stop_ratio = stoploss_from_absolute(plan['stop'], current_rate=trade.open_rate,
                                               is_short=trade.is_short, leverage=trade.leverage)
            trade.adjust_stop_loss(trade.open_rate, -abs(stop_ratio), allow_refresh=True)
        else:
            plan = dict(trade.get_custom_data('rebuild_plan'))
            plan['added'] = True
            trade.set_custom_data('rebuild_plan', plan)
        qty = sum(float(o.safe_amount) for o in trade.select_filled_orders(trade.entry_side))
        trade.set_custom_data('rebuild_filled_risk', qty * plan['unit'])
        side=-1 if trade.is_short else 1
        fee=float(self.config['fee'])
        average=self._filled_average(trade)
        actual_risk=float(trade.amount)*max(0.,side*(average-plan['stop'])+fee*(average+plan['stop']))
        tick=float(self.dp.market(pair)['precision']['price'])
        assert actual_risk<=plan['budget']+float(trade.amount)*tick+1e-6
        with (self.study_output/'rebuild_execution.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(time=current_time.isoformat(),trade_id=trade.id,pair=pair,
                entries=trade.nr_of_successful_entries,filled_risk=actual_risk,budget=plan['budget'],
                tick_tolerance=float(trade.amount)*tick,source_available=plan['source_available'],
                stop=plan['stop'],anchor=plan['anchor'],quantity=float(trade.amount),
                actual_entry_average=average,engine_entry_average=float(trade.open_rate),
                cohort=plan['cohort'],fraction=plan['fraction'],evidence=plan['evidence'],allocation=plan.get('allocation'),market_prior=plan.get('market_prior'),target_risk=plan.get('target_risk'),
                context_scale=plan.get('context_scale',1.),family=plan['family'],cash_at_entry=plan['cash_at_entry'],risk_scale=plan['risk_scale'],family_scale=plan['family_scale'],budget_recovery=plan['budget_recovery'],regime_decision=plan.get('regime_decision')))+'\n')

    @staticmethod
    def _filled_average(trade):
        entries=trade.select_filled_orders(trade.entry_side)
        amount=math.fsum(float(o.safe_amount) for o in entries)
        assert amount>0
        return math.fsum(float(o.safe_amount)*float(o.safe_price) for o in entries)/amount

    def _protection(self, pair, trade, now):
        plan = dict(trade.get_custom_data('rebuild_plan', {}))
        if not plan:
            return None
        stamp = int(now.timestamp())
        if plan.get('updated') == stamp:
            return plan
        side = -1 if trade.is_short else 1
        if self.profile.get('cache_strategy_state',False):
            times,values=self._minutes.arrays(pair)
            pos=int(np.searchsorted(times,math.floor(now.timestamp()-60),side='right'))-1
            valid=pos>=0 and 0<=now.timestamp()-(int(times[pos])+60)<=75.
            minute=SimpleNamespace(stamp=int(times[pos]),close=float(values[pos,3])) if valid else None
        else:
            minute = self._minutes.completed(pair, now, 75.)
        row = self._row(pair, now)
        minute_stamp=(minute.stamp if self.profile.get('cache_strategy_state',False) else pd.Timestamp(minute.date).timestamp()) if minute is not None else None
        if minute is not None and row is not None and minute_stamp >= plan['opened']:
            hourly=self.profile.get('hourly_structure_hold',False) and slow_management(self.profile,plan['family'])
            if not hourly or pd.Timestamp(row.date).timestamp()>=plan['opened']:
                plan['peak'] = max(plan['peak'], side * float(row.close if hourly else minute.close))
            gain = plan['peak'] - side * plan['anchor']
            weak = side * (float(row.close) - float(row.ema21)) < 0
            candidate = side * plan['initial_stop']
            activation = 2.
            trail = (2. if weak else 3.5) * float(row.atr)
            if preserve_tail(self.profile,plan['family'],weak):
                activation = 6.
                trail = max(5.5*float(row.atr),8*plan['unit'])
            if self.profile.get('continuation_model') == 'reclaim4h' and slow_management(self.profile,plan['family']):
                trail = (2. if weak else 3.)*float(row.atr4)
            if self.profile.get('slow_hold',False) and slow_management(self.profile,plan['family']):
                weak=float(row.close)<float(row.ema4_20)
                trail=(2.5 if weak else 4.)*float(row.atr4)
            if gain >= activation * plan['unit']:
                candidate = max(candidate, plan['peak'] - trail)
            if weak and gain >= 3 * plan['unit'] and not hourly:
                candidate = max(candidate, side * plan['anchor'] + .5 * gain)
            if self.profile.get('retained_tail',False) and abs(plan['family'])!=2:
                cost=2*float(self.config['fee'])*plan['anchor']
                net=gain-cost;floor=side*plan['initial_stop']-side*plan['anchor']
                if plan['capture'] and net>=3*plan['unit']:floor=max(floor,.25*plan['unit']+cost)
                if plan['capture'] and net>=4*plan['unit']:floor=max(floor,plan['unit']+cost)
                if plan['long_floor'] and net>=5*plan['unit']:floor=max(floor,.5*plan['unit']+cost)
                if plan['long_floor'] and net>=6.5*plan['unit']:floor=max(floor,plan['unit']+cost)
                if net>=15*plan['unit']:floor=max(floor,gain-12*plan['unit'])
                candidate=side*plan['anchor']+floor
            if hourly:
                candidate=side*plan['initial_stop']
                if gain>=2*plan['unit']:candidate=max(candidate,plan['peak']-3*float(row.atr4))
            if self.profile.get('lab_management'):
                available=int(pd.Timestamp(row.date).timestamp())+3600
                floor=float(confirmed_floor(self.profile['lab_management'],plan['family'],plan['capture'],plan['long_floor'],
                    plan['anchor'],plan['unit'],float(self.config['fee']),np.array([float(row.close)]),np.array([available]),plan['opened'])[0])
                if floor>max(candidate,side*plan['stop']):
                    with (self.study_output/'hybrid_protection.jsonl').open('a') as stream:
                        stream.write(json.dumps(dict(time=now.isoformat(),trade_id=trade.id,pair=pair,
                            source_available=available,opened=plan['opened'],source_close=float(row.close),
                            side=side,old_stop=plan['stop'],signed_floor=floor,anchor=plan['anchor'],unit=plan['unit'],
                            family=plan['family'],capture=plan['capture'],long_floor=plan['long_floor']))+'\n')
                candidate=max(candidate,floor)
            rounded=plan['stop'] if self.profile.get('cache_strategy_state',False) and candidate<=side*plan['stop'] else self._round_stop(pair,side*candidate,trade.is_short)
            plan['stop'] = side * max(side * plan['stop'], side*rounded)
        plan['updated'] = stamp
        trade.set_custom_data('rebuild_plan', plan)
        return plan

    def custom_stoploss(self, pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs):
        plan = self._protection(pair, trade, current_time)
        if not plan:
            return None
        return abs(stoploss_from_absolute(plan['stop'], current_rate=current_rate,
                                          is_short=trade.is_short, leverage=trade.leverage))

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        plan = self._protection(pair, trade, current_time)
        if not plan:
            return None
        if long_protection_crossed(self.profile,plan['family'],current_rate,plan['stop']):
            source_row = self._row(pair,current_time)
            with (self.study_output/'long_protection_sync.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(time=current_time.isoformat(),trade_id=trade.id,pair=pair,
                    current_price=current_rate,planned_stop=plan['stop'],engine_stop=trade.stop_loss,
                    source_hour=str(source_row.date) if source_row is not None else None,peak=plan['peak']))+'\n')
            return 'rebuild_long_protection_crossed'
        age = (current_time.timestamp() - plan['opened']) / 60.
        # A newly computed protection may already be below the available
        # short exit price. stoploss_from_absolute returns zero in that case;
        # the engine ignores zero instead of installing the tighter stop.
        # Explicitly exit at the currently available price, never at a past
        # stop or a future candle extreme. Keep the exchange stop otherwise.
        if short_protection_crossed(self.profile,plan['family'],current_rate,plan['stop']):
            with (self.study_output/'short_protection_sync.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(time=current_time.isoformat(),trade_id=trade.id,pair=pair,
                    current_price=current_rate,planned_stop=plan['stop'],engine_stop=trade.stop_loss,
                    source_hour=str(self._row(pair,current_time).date),peak=plan['peak']))+'\n')
            return 'rebuild_short_protection_crossed'
        if plan['family']==-1 and self.profile.get('management_short_failed_level') and 15<=age<=120:
            times,values=self._minutes.arrays(pair)
            i=int(np.searchsorted(times,int(current_time.timestamp())))
            if i>=3 and np.array_equal(times[i-3:i],np.arange(int(current_time.timestamp())-180,int(current_time.timestamp()),60)):
                closes=values[i-3:i,3]
                if failed_short_level(self.profile,-1,plan['cohort'],closes[-1],closes[-2],closes[-3],current_rate,plan['level'],age):
                    return 'rebuild_short_level_failed'
        maximum=int(self.profile.get('continuation_hours',168))*60 if slow_management(self.profile,plan['family']) else 1200
        if abs(plan['family'])!=2 and self.profile.get('retained_tail',False) and age>=1200:
            if 'runner' not in plan:
                row=self._row(pair,current_time);side=-1 if trade.is_short else 1
                profit=side*(current_rate-plan['anchor'])-float(self.config['fee'])*(current_rate+plan['anchor'])
                plan['runner']=bool(row is not None and plan['original_score']>=4 and profit>=2*plan['unit']
                    and side*(float(row.close)-float(row.ema55))>1.5*float(row.atr))
                trade.set_custom_data('rebuild_plan',plan)
            if plan['runner']:maximum=2880
        row=self._row(pair,current_time)
        if lab_runner_applies(self.profile,plan['family']) and age>=1200:
            if 'extended_runner' not in plan:
                eligible=False
                if row is not None:
                    eligible=legacy_runner_eligible(plan['original_score'],-1,plan['anchor'],plan['unit'],
                        float(self.config['fee']),current_rate,float(row.close),float(row.ema21),float(row.ema55),
                        float(row.atr),float(row.roc4),float(row.roc8_runner),float(row.breadth),float(row.market_efficiency))
                    if self.profile.get('lab_runner_market_confirm'):
                        eligible=eligible and short_runner_market_confirmed(float(row.btc_trend),float(row.slow_breadth))
                plan['extended_runner']=bool(eligible)
                trade.set_custom_data('rebuild_plan',plan)
                with (self.study_output/'runner_decisions.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(time=current_time.isoformat(),trade_id=trade.id,pair=pair,
                        eligible=bool(eligible),source_available=int(pd.Timestamp(row.date).timestamp())+3600 if row is not None else None,
                        opened=plan['opened'],anchor=plan['anchor'],unit=plan['unit'],current=current_rate,
                        original_score=plan['original_score'],evidence={k:float(row[k]) for k in ['close','ema21','ema55','atr','roc4','roc8_runner','breadth','market_efficiency','btc_trend','slow_breadth']} if row is not None else None))+'\n')
            if plan['extended_runner']:maximum=int(self.profile.get('runner_max_hours',36))*60
        if row is not None and short_reversal(self.profile,plan['family'],row.short_turnup,row.close,current_rate,plan['anchor'],float(self.config['fee']),age):
            return 'rebuild_short_reversal'
        reason=structural_failure(self.profile,plan['family'],row,plan,age)
        if reason:return reason
        if runner_applies(self.profile,plan['family']) and age>=1200:
            if age>=4320:return 'rebuild_runner_time'
            if not runner_still_valid(row,plan,-1 if trade.is_short else 1,float(self.config['fee']),bool(self.profile.get('management_runner_fast_exit')),bool(self.profile.get('management_runner_market'))):
                return 'rebuild_runner_structure'
            maximum=4320
        if age >= maximum:
            return 'rebuild_time'
        if slow_management(self.profile,plan['family']) and age >= 240:
            row = self._row(pair, current_time)
            broken=(bool(row.management_short_trend_broken if trade.is_short else row.trend_broken4) if self.profile.get('hourly_structure_hold',False) else
                float(row.close)<float(row.ema4_50 if self.profile.get('slow_hold',False) else row.ema55)) if row is not None else False
            if broken:
                return 'rebuild_trend_failure'
        return None

    def adjust_trade_position(self, trade, current_time, current_rate, current_profit, min_stake, max_stake,
                              current_entry_rate, current_exit_rate, current_entry_profit, current_exit_profit, **kwargs):
        plan = self._protection(trade.pair, trade, current_time)
        if not plan or plan['fraction'] == 1 or plan['added'] or trade.has_open_orders:
            return None
        age = (current_time.timestamp() - plan['opened']) / 60
        if not 3 <= age <= 240:
            return None
        side = -1 if trade.is_short else 1
        row = self._row(trade.pair, current_time)
        if row is None or (side > 0 and float(row.btc_roc4) > .02):
            return None
        times, values = self._minutes.arrays(trade.pair)
        i = int(np.searchsorted(times, math.floor(current_time.timestamp() - 60), side='right'))
        if i < 3 or not np.array_equal(times[i-3:i], np.arange(int(current_time.timestamp()) - 180, int(current_time.timestamp()), 60)):
            return None
        completed = values[i-3:i, 3]
        confirm_scope=self.profile.get('management_add_confirmation')
        if confirm_scope and (confirm_scope=='all' or side<0):
            if not confirmation_advances(completed[-1],completed[-2],completed[-3],values[i-1,0],side):return None
        fee = float(self.config['fee'])
        progress = (side * (completed[-1] - plan['anchor']) - fee * (completed[-1] + plan['anchor'])) / plan['unit']
        current_progress=(side*(current_entry_rate-plan['anchor'])-fee*(current_entry_rate+plan['anchor']))/plan['unit']
        if progress < 1. or current_progress<1. or not np.all(side * (completed - plan['level']) > 0):
            return None
        if current_progress>3.:
            return None
        stop=plan['stop']
        if self.profile.get('confirmation_floor',False):
            candidate=plan['anchor']+side*(2*fee*plan['anchor']+.05*plan['unit'])
            stop=side*max(side*stop,side*self._round_stop(trade.pair,candidate,trade.is_short))
        room = self._headroom_remaining(trade.pair, trade)
        remaining_margin = min(max_stake, self.wallets.get_available_stake_amount(),
            max(0., self.dp._exchange.get_max_pair_stake_amount(trade.pair, current_entry_rate, trade.leverage) - trade.stake_amount))
        room = min(room, remaining_margin * trade.leverage / current_entry_rate)
        quantity = added_quantity(target=plan['target'], held=float(trade.amount), anchor=self._filled_average(trade),
            rate=current_entry_rate, stop=stop, side=side, fee=fee, budget=plan['budget'], room=room)
        stake, quantity = representable_stake(quantity, current_entry_rate, trade.leverage, float(min_stake or 0.),
            remaining_margin, lambda q: self.dp._exchange.amount_to_contract_precision(trade.pair, q))
        if stake <= 0:
            return None
        whole_margin = (float(trade.amount) + quantity) * current_entry_rate / trade.leverage
        if self.dp._exchange.get_max_leverage(trade.pair, whole_margin) < trade.leverage:
            return None
        plan['stop']=stop
        trade.set_custom_data('rebuild_plan',plan)
        return stake, 'rebuild_confirmed'


class BreakoutRebuildResearchFreqtrade(ActualOrderSizingMixin, StructuralBreakoutCore):
    pass
