"""Research-only fourth component. Existing three are delegated unchanged."""
from dataclasses import asdict,replace
import hashlib,json,logging,math
from pathlib import Path
import numpy as np
import pandas as pd
from freqtrade.strategy import Trade,stoploss_from_absolute
from .LongComplementResearchFreqtrade import LongComplementResearchFreqtrade,bounded_amount
from . import recovery_math
from .quantity_precision import fit_choice, confirmation_choice
from .pre_entry_liquidation import pre_entry_liquidation_price
logger=logging.getLogger(__name__)

class FourthRecoveryResearchFreqtrade(LongComplementResearchFreqtrade):
    RECOVERY_STATE_KEY='fourth_recovery_v1'

    @staticmethod
    def is_recovery(tag):
        return str(tag or '').startswith('recovery_')

    @staticmethod
    def _component(tag):
        return 'recovery' if FourthRecoveryResearchFreqtrade.is_recovery(tag) else LongComplementResearchFreqtrade._component(tag)

    def bot_start(self,**kwargs):
        self.MAX_OPEN_TRADES=int(self.config['research_effective_slots'])
        super().bot_start(**kwargs)
        self.profile={**self.profile,'margin_caps':{**self.profile['margin_caps'],'recovery':1/3}}
        self.recovery_math=recovery_math
        self.recovery_p=replace(recovery_math.Parameters(),fee_per_side=float(self.config['fee']),**self.config['recovery_parameters'])
        self.RECOVERY_RISK_FRACTION=float(self.config.get('recovery_risk',.005))
        self.RECOVERY_GROSS_CAP=float(self.config.get('recovery_gross',1.))
        self.RECOVERY_POSITION_GROSS_CAP=self.RECOVERY_GROSS_CAP
        self.RECOVERY_LEVERAGE=5.
        self.recovery_frames={};self.recovery_candidates={};self.recovery_choices={};self.recovery_plans={}
        self.recovery_benchmark=None
        self.recovery_context=(recovery_math.prepare_context(Path(self.config['datadir'])/'futures',self.config['exchange']['pair_whitelist'],self.recovery_p) if self.config.get('recovery_enabled',True) else None)
        self.recovery_primary_signatures={}
        (self.study_output/'recovery_signals').mkdir(exist_ok=True)
        (self.study_output/'recovery_parameters.json').write_text(json.dumps(asdict(self.recovery_p),indent=2)+'\n')

    def populate_entry_trend(self,dataframe,metadata):
        frame=super().populate_entry_trend(dataframe,metadata)
        primary=frame[['date','enter_long','enter_short','enter_tag']].copy()
        pair=metadata['pair']
        self.recovery_primary_signatures[pair]=hashlib.sha256(pd.util.hash_pandas_object(primary,index=False).values.tobytes()).hexdigest()
        (self.study_output/'retained_three_signal_signatures.json').write_text(json.dumps(self.recovery_primary_signatures,indent=2))
        if not self.config.get('recovery_enabled',True):return frame
        occupied=frame.enter_long.fillna(0).astype(bool)|frame.enter_short.fillna(0).astype(bool)
        local=self._recovery_features(pair).reindex(pd.DatetimeIndex(frame.date))
        for side,label in [(1,'long'),(-1,'short')]:
            eligible=local['fb_'+label].fillna(False).to_numpy(dtype=bool)&~occupied.to_numpy()
            for i in np.flatnonzero(eligible):
                stamp=int(pd.Timestamp(frame.date.iloc[i]).timestamp())+3600
                self.recovery_candidates.setdefault(stamp,{})[pair]=(float(local['fb_score_'+label].iloc[i]),side)
                frame.loc[frame.index[i],'enter_'+label]=1
                frame.loc[frame.index[i],'enter_tag']='recovery_'+label
        pd.testing.assert_frame_equal(frame.loc[occupied,primary.columns],primary.loc[occupied])
        stem=pair.replace('/','_').replace(':','_')
        frame[['date','enter_long','enter_short','enter_tag']].reset_index(drop=True).to_feather(self.study_output/'recovery_signals'/f'{stem}.feather')
        return frame


    def _recovery_features(self, pair):
        if pair not in self.recovery_frames:
            root = Path(self.config['datadir'])/'futures'
            if self.recovery_benchmark is None:
                self.recovery_benchmark = pd.read_feather(root/'BTC_USDT_USDT-1h-futures.feather')
            stem = pair.replace('/', '_').replace(':', '_')
            core = getattr(self, 'recovery_math', recovery_math)
            raw = pd.read_feather(root/f'{stem}-1h-futures.feather')
            if callable(getattr(core, 'prepare_context', None)):
                frame = core.features(raw, self.recovery_benchmark, self.recovery_p,
                                      context=self.recovery_context, pair=pair)
            else:
                frame = core.features(raw, self.recovery_benchmark, self.recovery_p)
            frame['date'] = pd.to_datetime(frame.date, utc=True).dt.as_unit('ns')
            self.recovery_frames[pair] = frame.set_index('date', drop=False)
        return self.recovery_frames[pair]

    def _recovery_row(self, pair, current_time):
        stamp = pd.Timestamp(current_time).floor('h')-pd.Timedelta(hours=1)
        frame = self._recovery_features(pair)
        return frame.loc[stamp] if stamp in frame.index else None

    def _recovery_ready(self, pair, current_time):
        return all(not self.is_recovery(t.enter_tag) or t.close_date_utc is None
                   or (current_time-t.close_date_utc).total_seconds() >= self.recovery_p.cooldown_hours*3600
                   for t in Trade.get_trades_proxy(pair=pair, is_open=False))

    def _recovery_choice(self, current_time, requested_pair, current_rate):
        now = self._entry_signal_clock(current_time)
        if now is None:
            return None
        opened = Trade.get_trades_proxy(is_open=True)
        slots=int(1)
        long_open=[t for t in opened if self.is_recovery(t.enter_tag)]
        if (len(opened) >= (slots if self.study_mode == 'long' else self.MAX_OPEN_TRADES)
                or len(long_open)>=slots):
            return None
        occupied = {t.pair for t in opened}
        key = (now, tuple(sorted(occupied)))
        if key in self.recovery_choices and not self._live_context_mode():
            return self.recovery_choices[key]
        chosen = None
        current = pd.Timestamp(now, unit='s', tz='UTC')
        for pair, (score, side) in sorted(self.recovery_candidates.get(now, {}).items(), key=lambda item:(-item[1][0], item[0])):
            if pair in occupied or not self._recovery_ready(pair, current_time):
                continue
            frame = self._recovery_features(pair)
            row = self._recovery_row(pair, current_time)
            if row is None or not self._entry_reference_ready(frame, current):
                continue
            signal_tier=str(row.get('fb_tier','standard'))
            if self.recovery_p.family=='tiered_retest':
                held_tiers=[(t.get_custom_data(self.RECOVERY_STATE_KEY,None) or {}).get('signal_tier','unknown') for t in long_open]
                if signal_tier in held_tiers or 'unknown' in held_tiers:
                    continue
            rate = self._candidate_reference_rate(pair, current_time, requested_pair, current_rate, frame, current)
            core=getattr(self,'recovery_math',recovery_math)
            exit_parameters=core.parameters_for_tier(self.recovery_p,signal_tier)
            plan = core.entry_plan(row, rate, side, exit_parameters)
            if plan is None:
                continue
            market = self.dp.market(pair)
            if not market or not market.get('active', True):
                continue
            equity, _, _, _ = self._account(current_time, pair, rate)
            self._peak_equity = max(self._peak_equity, equity)
            scale = self._portfolio_risk_scale(equity, current_time)
            scale *= float(self.config.get('recovery_scale',1.))
            if scale <= 0:
                continue
            signal_risk_scale=float(row.get('fb_risk_scale',1.))
            risk = equity*.99*self.RECOVERY_RISK_FRACTION*scale*signal_risk_scale
            shared_risk_limit=None;reserved_risk=0.
            if self.recovery_p.shared_risk_fraction is not None:
                shared_risk_limit=equity*.99*self.recovery_p.shared_risk_fraction*scale
                for held in long_open:
                    held_state=held.get_custom_data(self.RECOVERY_STATE_KEY,None) or {}
                    if held_state.get('actual_initial_stop_risk') is None:
                        reserved_risk=math.inf;break
                    reserved_risk+=float(held_state['actual_initial_stop_risk'])
                risk=min(risk,max(0.,shared_risk_limit-reserved_risk))
                if risk<=0:continue
            leverage = self._entry_leverages.get((pair, now)) if pair == requested_pair else None
            if leverage is None:
                reference = self.wallets.get_trade_stake_amount(pair, 3, update=False)
                leverage = min(self.RECOVERY_LEVERAGE, self.dp._exchange.get_max_leverage(pair, reference))
            capacity = self._capacity('recovery', current_time, leverage, pair, rate, initial=False)
            liquidity, available, error = self.long_capacity.at(pair, current_time)
            if error:
                continue
            sleeve_gross=0.
            for held in long_open:
                candle=self._latest_completed_precision_candle(held.pair,current_time)
                if candle is None:
                    sleeve_gross=math.inf;break
                sleeve_gross+=held.amount*float(candle['close'])
            sleeve_capacity=max(0.,equity*.99*self.RECOVERY_GROSS_CAP-sleeve_gross)
            position_limit=equity*.99*float(getattr(self,'RECOVERY_POSITION_GROSS_CAP',self.RECOVERY_GROSS_CAP))
            position_limit=min(position_limit,equity*.99*float(row.get('fb_position_gross_cap',self.RECOVERY_GROSS_CAP)))
            cap = min(sleeve_capacity, position_limit, capacity*leverage, liquidity)
            unit_risk = abs(rate-plan['stop'])+self.recovery_p.fee_per_side*(rate+plan['stop'])
            quantity = bounded_amount(risk/unit_risk, rate, market, cap,
                                      lambda q:self.dp._exchange.amount_to_contract_precision(pair, q))
            floor = self.dp._exchange.get_min_pair_stake_amount(pair, rate, 0., leverage) or 0.
            if quantity <= 0 or quantity*rate/leverage < floor:
                continue
            liquidation = pre_entry_liquidation_price(self.dp._exchange, pair=pair, open_rate=rate, is_short=side==-1,
                amount=quantity, stake_amount=quantity*rate/leverage, leverage=leverage,
                wallet_balance=quantity*rate/leverage, open_trades=[])
            if liquidation is None or side*(plan['stop']-liquidation) <= max(.05*plan['atr'],rate*1e-5):
                continue
            chosen = {'pair':pair, 'side':side, 'amount':quantity, 'rate':rate, 'plan':plan,
                      'risk_budget':risk, 'actual_stop_risk':quantity*unit_risk, 'leverage':leverage,
                      'governor_scale':scale, 'score':score, 'equity':equity,
                      'long_slots_limit':slots,'long_positions_before':len(long_open),'sleeve_gross_before':sleeve_gross,
                      'sleeve_gross_limit':equity*.99*self.RECOVERY_GROSS_CAP,
                      'position_gross_limit':position_limit,
                      'signal_tier':signal_tier,'signal_risk_scale':signal_risk_scale,
                      'shared_risk_limit':shared_risk_limit,'shared_risk_reserved_before':reserved_risk,
                      'liquidity_cap':liquidity if math.isfinite(liquidity) else None, 'latest_hour_available':available, 'liquidation_boundary':liquidation}
            break
        self.recovery_choices = {key:chosen}
        if chosen:
            with (self.study_output/'recovery_decisions.jsonl').open('a') as output:
                output.write(json.dumps({'timestamp':now, **chosen}, default=str)+'\n')
        return chosen

    def leverage(self, pair, current_time, current_rate, proposed_leverage, max_leverage, entry_tag, side, **kwargs):
        if not self.is_recovery(entry_tag):
            return super().leverage(pair, current_time, current_rate, proposed_leverage, max_leverage, entry_tag, side, **kwargs)
        value = min(self.RECOVERY_LEVERAGE, max_leverage)
        self._entry_leverages[(pair, int(current_time.timestamp()))] = value
        return value

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, min_stake, max_stake, leverage, entry_tag, side, **kwargs):
        if not self.is_recovery(entry_tag):
            return super().custom_stake_amount(pair, current_time, current_rate, proposed_stake,
                                               min_stake, max_stake, leverage, entry_tag, side, **kwargs)
        try:
            chosen = self._recovery_choice(current_time, pair, current_rate)
            if not chosen or chosen['pair'] != pair:
                return 0.
            before=chosen['amount']
            stake=fit_choice(chosen,current_time,current_rate,leverage,min_stake,max_stake,
                lambda quantity:self.dp._exchange.amount_to_contract_precision(pair,quantity))
            if stake<=0:return 0.
            if chosen['amount']!=before and hasattr(self,'_sizing_log'):
                self._sizing_log('quantity_boundary_adjustment',pair=pair,time=current_time.isoformat(),
                    original_quantity=before,quantity=chosen['amount'],component='recovery')
            self.recovery_plans[pair] = chosen
            return stake
        except Exception:
            logger.exception('Frozen-box stake calculation failed; entry denied for %s', pair)
            return 0.

    def _confirm_entry_checked(self, pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side, **kwargs):
        if not self.is_recovery(entry_tag):
            return super()._confirm_entry_checked(pair, order_type, amount, rate, time_in_force,
                                                   current_time, entry_tag, side, **kwargs)
        chosen = self._recovery_choice(current_time, pair, rate)
        chosen=confirmation_choice(chosen,self.recovery_plans.get(pair),current_time,rate)
        if not chosen or chosen['pair'] != pair or chosen['side'] != (-1 if side == 'short' else 1):
            return False
        leverage = self._entry_leverages.get((pair, int(current_time.timestamp())), self.RECOVERY_LEVERAGE)
        if chosen['leverage'] != leverage or amount*rate/leverage > self._capacity('recovery', current_time, leverage, pair, rate, initial=False)*(1+1e-8):
            return False
        allowed=math.isclose(amount, chosen['amount'], rel_tol=1e-10, abs_tol=1e-9)
        if allowed:self.recovery_plans[pair]=chosen
        return allowed

    def order_filled(self, pair, trade, order, current_time, **kwargs):
        if not self.is_recovery(trade.enter_tag):
            return super().order_filled(pair, trade, order, current_time, **kwargs)
        if (order.ft_order_side != trade.entry_side or order.ft_is_open or not order.filled
                or trade.get_custom_data(self.RECOVERY_STATE_KEY, None) is not None):
            return
        chosen = self.recovery_plans.get(pair)
        row = self._recovery_row(pair, trade.open_date_utc)
        tier=chosen.get('signal_tier','standard') if chosen else 'unknown'
        core=getattr(self,'recovery_math',recovery_math)
        exit_parameters=core.parameters_for_tier(self.recovery_p,tier)
        plan = core.entry_plan(row, trade.open_rate, -1 if trade.is_short else 1, exit_parameters) if row is not None else None
        if plan is None:
            return  # Missing state closes on the next callback.
        state = {**plan, 'entry_time':trade.open_date_utc.isoformat(),
                 'risk_budget':chosen['risk_budget'] if chosen else None,
                 'actual_initial_stop_risk':chosen['actual_stop_risk'] if chosen else None,
                 'signal_tier':chosen.get('signal_tier','standard') if chosen else 'unknown',
                 'signal_risk_scale':chosen.get('signal_risk_scale',1.) if chosen else None}
        state.update(entry_rate=float(trade.open_rate),
                     initial_distance=abs(float(trade.open_rate)-float(state['stop'])),
                     peak_signed=(-1 if trade.is_short else 1)*float(trade.open_rate),
                     last_managed_bar=None)
        trade.set_custom_data(self.RECOVERY_STATE_KEY, state)
        self._arm_absolute_stop_on_filled_trade(trade, state['stop'])

    def _managed_recovery_state(self, pair, trade, current_time):
        """Advance a trailing module once per completed, entirely post-entry hour."""
        state = trade.get_custom_data(self.RECOVERY_STATE_KEY, None)
        core=getattr(self,'recovery_math',recovery_math)
        exit_parameters=core.parameters_for_tier(self.recovery_p,(state or {}).get('signal_tier','unknown'))
        if not state or exit_parameters.exit_style not in {'trail','hybrid'}:
            return state
        if not {'entry_rate', 'initial_distance', 'peak_signed', 'last_managed_bar'} <= state.keys():
            return None  # A malformed trailing state must close, never reset its initial risk.
        row = self._recovery_row(pair, current_time)
        if (row is None or not bool(row['fb_valid'])
                or int(row['fb_box_id']) != int(state['box_id'])):
            return state
        bar = pd.Timestamp(row['date'])
        if (bar < pd.Timestamp(trade.open_date_utc)
                or bar+pd.Timedelta(hours=1) > pd.Timestamp(current_time)):
            return state
        stamp = int(bar.timestamp())
        if state['last_managed_bar'] is not None and stamp <= state['last_managed_bar']:
            return state
        close = float(row['close'])
        if not math.isfinite(close) or close <= 0:
            return state  # custom_exit still applies the feature's invalidation.
        direction = -1 if trade.is_short else 1
        stop, peak = self.recovery_math.advance_stop(
            state['stop'], state['peak_signed'], state['entry_rate'], state['initial_distance'],
            state['atr'], close, direction, exit_parameters)
        assert math.isfinite(stop) and stop > 0 and math.isfinite(peak)
        assert direction*(stop-state['stop']) >= -max(1., abs(state['stop']))*1e-12
        assert peak >= state['peak_signed']-max(1., abs(state['peak_signed']))*1e-12
        state = {**state, 'stop':float(stop), 'peak_signed':float(peak), 'last_managed_bar':stamp}
        trade.set_custom_data(self.RECOVERY_STATE_KEY, state)
        return state

    def custom_stoploss(self, pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs):
        if not self.is_recovery(trade.enter_tag):
            return super().custom_stoploss(pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs)
        state = self._managed_recovery_state(pair, trade, current_time)
        return None if not state else stoploss_from_absolute(state['stop'], current_rate=current_rate,
                                                             is_short=trade.is_short, leverage=trade.leverage)

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        self._long_observe_equity(current_time)
        if not self.is_recovery(trade.enter_tag):
            return super().custom_exit(pair, trade, current_time, current_rate, current_profit, **kwargs)
        state = self._managed_recovery_state(pair, trade, current_time)
        if not state:
            return 'recovery_missing_state'
        direction = -1 if trade.is_short else 1
        exit_parameters=getattr(self,'recovery_math',recovery_math).parameters_for_tier(self.recovery_p,state.get('signal_tier','unknown'))
        if direction*(current_rate-state['stop']) <= 0:
            return 'recovery_gap_stop'
        if (exit_parameters.exit_style != 'trail'
                and direction*(current_rate-state['target']) >= 0):
            return 'recovery_midpoint'
        if (current_time-trade.open_date_utc).total_seconds() >= exit_parameters.hold_hours*3600:
            return 'recovery_time'
        row = self._recovery_row(pair, current_time)
        defer = getattr(self, '_four_defer_missing_exit', None)
        if row is None and callable(defer) and defer(pair, trade, current_time, 'recovery'):
            return None
        if row is None or not bool(row['fb_valid']) or int(row['fb_box_id']) != int(state['box_id']):
            return 'recovery_invalidated'
        if ((pd.Timestamp(row['date'])+pd.Timedelta(hours=1)-pd.Timestamp(trade.open_date_utc)).total_seconds()
                >=exit_parameters.failure_hours*3600
                and direction*(float(row['close'])-state['entry_rate'])<=exit_parameters.failure_max_r*state['initial_distance']):
            return 'recovery_failed_followthrough'
        return None

    def adjust_trade_position(self, trade, *args, **kwargs):
        return None if self.is_recovery(trade.enter_tag) else super().adjust_trade_position(trade, *args, **kwargs)

    def confirm_trade_exit(self, pair, trade, order_type, amount, rate, time_in_force, exit_reason, current_time, **kwargs):
        if self.is_recovery(trade.enter_tag):
            return True
        return super().confirm_trade_exit(pair, trade, order_type, amount, rate, time_in_force, exit_reason, current_time, **kwargs)
