"""Research-only independent long slot, selected short rotation and unchanged Breakout."""
from dataclasses import asdict, replace
import hashlib
import importlib
import json
import logging
import math
from pathlib import Path
import sys

import numpy as np
from .quantity_precision import fit_choice, confirmation_choice
from .pre_entry_liquidation import pre_entry_liquidation_price
import pandas as pd
from freqtrade.strategy import Trade, stoploss_from_absolute

from .ShortRotationResearchFreqtrade import ShortRotationResearchFreqtrade
from .native_capacity import HistoricalCapacity
from .lc_portfolio_risk import LongPortfolioRiskMixin
from .long_signal_math import Parameters, features, entry_plan
from . import long_signal_math

logger = logging.getLogger(__name__)


def bounded_amount(requested, rate, market, notional_cap, round_down):
    limits = market.get('limits', {})
    caps = [float(requested), max(0., float(notional_cap))/rate]
    maximum = limits.get('amount', {}).get('max')
    if maximum is not None:
        caps.append(float(maximum))
    maximum = limits.get('market', {}).get('max')
    if maximum is not None:
        caps.append(float(maximum))
    maximum_cost = limits.get('cost', {}).get('max')
    if maximum_cost is not None:
        caps.append(float(maximum_cost)/rate)
    for rule in market.get('info', {}).get('filters', []):
        if rule.get('filterType') in {'LOT_SIZE', 'MARKET_LOT_SIZE'}:
            value = float(rule.get('maxQty') or 0.)
            if value > 0:
                caps.append(value)
    limit = max(0., min(caps))
    amount = float(round_down(limit))
    if not math.isfinite(amount) or amount > limit*(1+1e-9)+1e-10:
        return 0.
    minimum = max(float(limits.get(k, {}).get('min') or 0.) for k in ['amount', 'market'])
    if (amount < minimum
            or amount*rate < float(limits.get('cost', {}).get('min') or 0.)):
        return 0.
    return amount


class LongComplementResearchFreqtrade(LongPortfolioRiskMixin, ShortRotationResearchFreqtrade):
    BOX_STATE_KEY = 'frozen_box_trade_v1'
    BOX_RISK_FRACTION = .01
    BOX_GROSS_CAP = 1.5
    BOX_LEVERAGE = 5.

    @staticmethod
    def is_box(tag):
        return str(tag or '').startswith('grid_box_')

    @staticmethod
    def _component(tag):
        # The frozen parent recognizes only its production grid_v7 prefix.
        # Research trades must occupy the same accounting sleeve explicitly.
        if LongComplementResearchFreqtrade.is_box(tag):
            return 'grid'
        return ShortRotationResearchFreqtrade._component(tag)

    def bot_start(self, **kwargs):
        mode = str(getattr(self.config.get('runmode'), 'value', self.config.get('runmode', '')))
        if mode != 'backtest':
            raise RuntimeError('Complementary strategy research is backtest-only')
        self.study_mode = self.config['study_mode']
        assert self.study_mode in {'two', 'long', 'three'}
        self.study_output = Path(self.config['research_output'])
        self.BOX_RISK_FRACTION = float(self.config.get('long_risk_fraction', .01))
        self.BOX_GROSS_CAP = float(self.config.get('long_gross_cap', 1.5))
        self.BOX_POSITION_GROSS_CAP=float(self.config.get('long_position_gross_cap',self.BOX_GROSS_CAP))
        self.BOX_LEVERAGE = float(self.config.get('long_leverage', 5.))
        self.long_max_positions=int(self.config.get('long_max_positions',1))
        assert self.long_max_positions in {1,2}
        self.long_capacity = HistoricalCapacity.from_directory(Path(self.config['datadir'])/'futures', self.config['exchange']['pair_whitelist'], float(self.config.get('research_capacity_participation',.05)))
        (self.study_output/'signals').mkdir(exist_ok=True)
        parameters = dict(self.config.get('box_parameters', {}))
        assert 'fee_per_side' not in parameters, 'Execution fee controls cost filters'
        name = self.config.get('box_math_module', 'long_signal_math')
        assert name.isidentifier() and name.endswith('_math')
        # Freqtrade's discovery path is temporary. The selected module and its
        # frozen siblings must remain importable when bot_start runs later.
        source_root = str(Path(__file__).resolve().parent)
        if source_root not in sys.path:
            sys.path.insert(0, source_root)
        self.math_core = importlib.import_module("." + name, __package__)
        self.box_p = replace(self.math_core.Parameters(), fee_per_side=float(self.config.get('fee', .0008)), **parameters)
        if getattr(self.box_p, 'exit_style', None) == 'trail':
            assert callable(getattr(self.math_core, 'advance_stop', None)), 'Trailing module requires advance_stop'
        prepare_context = getattr(self.math_core, 'prepare_context', None)
        self.math_context = (prepare_context(Path(self.config['datadir'])/'futures',
                                             self.config['exchange']['pair_whitelist'], self.box_p)
                             if callable(prepare_context) else None)
        if self.math_context:
            audit=next(iter(self.math_context.values())).attrs.get('adaptive_audit')
            if audit is not None:
                (self.study_output/'adaptive_model_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
        self.box_frames = {}
        self.box_candidates = {}
        self.box_choices = {}
        self.box_plans = {}
        self.box_benchmark = None
        self.primary_signatures = {}
        super().bot_start(**kwargs)
        (self.study_output/'box_parameters.json').write_text(json.dumps(asdict(self.box_p), indent=2)+'\n')

    def _box_features(self, pair):
        if pair not in self.box_frames:
            root = Path(self.config['datadir'])/'futures'
            if self.box_benchmark is None:
                self.box_benchmark = pd.read_feather(root/'BTC_USDT_USDT-1h-futures.feather')
            stem = pair.replace('/', '_').replace(':', '_')
            core = getattr(self, 'math_core', long_signal_math)
            raw = pd.read_feather(root/f'{stem}-1h-futures.feather')
            if callable(getattr(core, 'prepare_context', None)):
                frame = core.features(raw, self.box_benchmark, self.box_p,
                                      context=self.math_context, pair=pair)
            else:
                frame = core.features(raw, self.box_benchmark, self.box_p)
            frame['date'] = pd.to_datetime(frame.date, utc=True).dt.as_unit('ns')
            self.box_frames[pair] = frame.set_index('date', drop=False)
        return self.box_frames[pair]

    def populate_entry_trend(self, dataframe, metadata):
        frame = dataframe.copy()
        # Remove Grid before the parent resolves same-coin signal priority so
        # that quality rotation can use opportunities previously hidden by Grid.
        if True:
            frame[['grid_entry', 'grid_entry_long', 'grid_entry_short']] = 0
        frame = super().populate_entry_trend(frame, metadata)
        pair = metadata['pair']
        primary = frame[['date', 'enter_long', 'enter_short', 'enter_tag']].copy()
        self.primary_signatures[pair] = hashlib.sha256(
            pd.util.hash_pandas_object(primary, index=False).values.tobytes()).hexdigest()
        (self.study_output/'primary_signal_signatures.json').write_text(json.dumps(self.primary_signatures, indent=2))
        if self.study_mode == 'two':
            return frame
        if self.study_mode == 'long':
            frame[['enter_long', 'enter_short']] = 0
            frame['enter_tag'] = None
            self._candidate_ranks[pair] = {}
        occupied_signal = frame.enter_long.fillna(0).astype(bool) | frame.enter_short.fillna(0).astype(bool)
        local = self._box_features(pair).reindex(pd.DatetimeIndex(frame.date))
        for side, label in [(1, 'long'), (-1, 'short')]:
            eligible = local['fb_'+label].fillna(False).to_numpy(dtype=bool) & ~occupied_signal.to_numpy()
            for i in np.flatnonzero(eligible):
                stamp = int(pd.Timestamp(frame.date.iloc[i]).timestamp())+3600
                score = float(local['fb_score_'+label].iloc[i])
                self.box_candidates.setdefault(stamp, {})[pair] = (score, side)
                frame.loc[frame.index[i], 'enter_'+label] = 1
                frame.loc[frame.index[i], 'enter_tag'] = 'grid_box_'+label
        if self.study_mode == 'three':
            # Existing primary entries, direction and tags must survive exactly.
            mask = primary.enter_long.astype(bool) | primary.enter_short.astype(bool)
            pd.testing.assert_frame_equal(frame.loc[mask, primary.columns], primary.loc[mask])
        stem = pair.replace('/', '_').replace(':', '_')
        frame[['date', 'enter_long', 'enter_short', 'enter_tag']].reset_index(drop=True).to_feather(
            self.study_output/'signals'/f'{stem}.feather')
        return frame

    def _box_row(self, pair, current_time):
        stamp = pd.Timestamp(current_time).floor('h')-pd.Timedelta(hours=1)
        frame = self._box_features(pair)
        return frame.loc[stamp] if stamp in frame.index else None

    def _box_ready(self, pair, current_time):
        return all(not self.is_box(t.enter_tag) or t.close_date_utc is None
                   or (current_time-t.close_date_utc).total_seconds() >= self.box_p.cooldown_hours*3600
                   for t in Trade.get_trades_proxy(pair=pair, is_open=False))

    def _entry_signal_clock(self, current_time):
        now = int(current_time.timestamp())
        return now if now % 3600 == 0 else None

    def _entry_reference_ready(self, frame, current):
        return current in frame.index

    def _candidate_reference_rate(self, pair, current_time, requested_pair, current_rate, frame, current):
        return float(current_rate if pair == requested_pair else frame.loc[current, 'open'])

    def _box_choice(self, current_time, requested_pair, current_rate):
        now = self._entry_signal_clock(current_time)
        if now is None:
            return None
        opened = Trade.get_trades_proxy(is_open=True)
        slots=int(getattr(self,'long_max_positions',1))
        long_open=[t for t in opened if self.is_box(t.enter_tag)]
        if (len(opened) >= (slots if self.study_mode == 'long' else self.MAX_OPEN_TRADES)
                or len(long_open)>=slots):
            return None
        occupied = {t.pair for t in opened}
        key = (now, tuple(sorted(occupied)))
        if key in self.box_choices and not self._live_context_mode():
            return self.box_choices[key]
        chosen = None
        current = pd.Timestamp(now, unit='s', tz='UTC')
        for pair, (score, side) in sorted(self.box_candidates.get(now, {}).items(), key=lambda item:(-item[1][0], item[0])):
            if pair in occupied or not self._box_ready(pair, current_time):
                continue
            frame = self._box_features(pair)
            row = self._box_row(pair, current_time)
            if row is None or not self._entry_reference_ready(frame, current):
                continue
            signal_tier=str(row.get('fb_tier','standard'))
            if self.box_p.family=='tiered_retest':
                held_tiers=[(t.get_custom_data(self.BOX_STATE_KEY,None) or {}).get('signal_tier','unknown') for t in long_open]
                if signal_tier in held_tiers or 'unknown' in held_tiers:
                    continue
            rate = self._candidate_reference_rate(pair, current_time, requested_pair, current_rate, frame, current)
            math_core=getattr(self,'math_core',long_signal_math)
            exit_parameters=math_core.parameters_for_tier(self.box_p,signal_tier)
            plan = math_core.entry_plan(row, rate, side, exit_parameters)
            if plan is None:
                continue
            market = self.dp.market(pair)
            if not market or not market.get('active', True):
                continue
            equity, _, _, _ = self._account(current_time, pair, rate)
            self._peak_equity = max(self._peak_equity, equity)
            scale = self._portfolio_risk_scale(equity, current_time)
            scale *= self._long_entry_risk_scale(current_time)
            if scale <= 0:
                continue
            signal_risk_scale=float(row.get('fb_risk_scale',1.))
            risk = equity*.99*self.BOX_RISK_FRACTION*scale*signal_risk_scale
            shared_risk_limit=None;reserved_risk=0.
            if self.box_p.shared_risk_fraction is not None:
                shared_risk_limit=equity*.99*self.box_p.shared_risk_fraction*scale
                for held in long_open:
                    held_state=held.get_custom_data(self.BOX_STATE_KEY,None) or {}
                    if held_state.get('actual_initial_stop_risk') is None:
                        reserved_risk=math.inf;break
                    reserved_risk+=float(held_state['actual_initial_stop_risk'])
                risk=min(risk,max(0.,shared_risk_limit-reserved_risk))
                if risk<=0:continue
            leverage = self._entry_leverages.get((pair, now)) if pair == requested_pair else None
            if leverage is None:
                reference = self.wallets.get_trade_stake_amount(pair, 3, update=False)
                leverage = min(self.BOX_LEVERAGE, self.dp._exchange.get_max_leverage(pair, reference))
            capacity = self._capacity('grid', current_time, leverage, pair, rate, initial=False)
            liquidity, available, error = self.long_capacity.at(pair, current_time)
            if error:
                continue
            sleeve_gross=0.
            for held in long_open:
                candle=self._latest_completed_precision_candle(held.pair,current_time)
                if candle is None:
                    sleeve_gross=math.inf;break
                sleeve_gross+=held.amount*float(candle['close'])
            sleeve_capacity=max(0.,equity*.99*self.BOX_GROSS_CAP-sleeve_gross)
            position_limit=equity*.99*float(getattr(self,'BOX_POSITION_GROSS_CAP',self.BOX_GROSS_CAP))
            position_limit=min(position_limit,equity*.99*float(row.get('fb_position_gross_cap',self.BOX_GROSS_CAP)))
            cap = min(sleeve_capacity, position_limit, capacity*leverage, liquidity)
            unit_risk = abs(rate-plan['stop'])+self.box_p.fee_per_side*(rate+plan['stop'])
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
                      'sleeve_gross_limit':equity*.99*self.BOX_GROSS_CAP,
                      'position_gross_limit':position_limit,
                      'signal_tier':signal_tier,'signal_risk_scale':signal_risk_scale,
                      'shared_risk_limit':shared_risk_limit,'shared_risk_reserved_before':reserved_risk,
                      'liquidity_cap':liquidity if math.isfinite(liquidity) else None, 'latest_hour_available':available, 'liquidation_boundary':liquidation}
            break
        self.box_choices = {key:chosen}
        if chosen:
            with (self.study_output/'box_decisions.jsonl').open('a') as output:
                output.write(json.dumps({'timestamp':now, **chosen}, default=str)+'\n')
        return chosen

    def leverage(self, pair, current_time, current_rate, proposed_leverage, max_leverage, entry_tag, side, **kwargs):
        if not self.is_box(entry_tag):
            return super().leverage(pair, current_time, current_rate, proposed_leverage, max_leverage, entry_tag, side, **kwargs)
        value = min(self.BOX_LEVERAGE, max_leverage)
        self._entry_leverages[(pair, int(current_time.timestamp()))] = value
        return value

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, min_stake, max_stake, leverage, entry_tag, side, **kwargs):
        if not self.is_box(entry_tag):
            return super().custom_stake_amount(pair, current_time, current_rate, proposed_stake,
                                               min_stake, max_stake, leverage, entry_tag, side, **kwargs)
        try:
            chosen = self._box_choice(current_time, pair, current_rate)
            if not chosen or chosen['pair'] != pair:
                return 0.
            before=chosen['amount']
            stake=fit_choice(chosen,current_time,current_rate,leverage,min_stake,max_stake,
                lambda quantity:self.dp._exchange.amount_to_contract_precision(pair,quantity))
            if stake<=0:return 0.
            if chosen['amount']!=before and hasattr(self,'_sizing_log'):
                self._sizing_log('quantity_boundary_adjustment',pair=pair,time=current_time.isoformat(),
                    original_quantity=before,quantity=chosen['amount'],component='long')
            self.box_plans[pair] = chosen
            return stake
        except Exception:
            logger.exception('Frozen-box stake calculation failed; entry denied for %s', pair)
            return 0.

    def _confirm_entry_checked(self, pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side, **kwargs):
        if not self.is_box(entry_tag):
            return super()._confirm_entry_checked(pair, order_type, amount, rate, time_in_force,
                                                   current_time, entry_tag, side, **kwargs)
        chosen = self._box_choice(current_time, pair, rate)
        chosen=confirmation_choice(chosen,self.box_plans.get(pair),current_time,rate)
        if not chosen or chosen['pair'] != pair or chosen['side'] != (-1 if side == 'short' else 1):
            return False
        leverage = self._entry_leverages.get((pair, int(current_time.timestamp())), self.BOX_LEVERAGE)
        if chosen['leverage'] != leverage or amount*rate/leverage > self._capacity('grid', current_time, leverage, pair, rate, initial=False)*(1+1e-8):
            return False
        allowed=math.isclose(amount, chosen['amount'], rel_tol=1e-10, abs_tol=1e-9)
        if allowed:self.box_plans[pair]=chosen
        return allowed

    def order_filled(self, pair, trade, order, current_time, **kwargs):
        if not self.is_box(trade.enter_tag):
            return super().order_filled(pair, trade, order, current_time, **kwargs)
        if (order.ft_order_side != trade.entry_side or order.ft_is_open or not order.filled
                or trade.get_custom_data(self.BOX_STATE_KEY, None) is not None):
            return
        chosen = self.box_plans.get(pair)
        row = self._box_row(pair, trade.open_date_utc)
        tier=chosen.get('signal_tier','standard') if chosen else 'unknown'
        core=getattr(self,'math_core',long_signal_math)
        exit_parameters=core.parameters_for_tier(self.box_p,tier)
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
        trade.set_custom_data(self.BOX_STATE_KEY, state)
        self._arm_absolute_stop_on_filled_trade(trade, state['stop'])

    def _managed_box_state(self, pair, trade, current_time):
        """Advance a trailing module once per completed, entirely post-entry hour."""
        state = trade.get_custom_data(self.BOX_STATE_KEY, None)
        core=getattr(self,'math_core',long_signal_math)
        exit_parameters=core.parameters_for_tier(self.box_p,(state or {}).get('signal_tier','unknown'))
        if not state or exit_parameters.exit_style not in {'trail','hybrid'}:
            return state
        if not {'entry_rate', 'initial_distance', 'peak_signed', 'last_managed_bar'} <= state.keys():
            return None  # A malformed trailing state must close, never reset its initial risk.
        row = self._box_row(pair, current_time)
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
        stop, peak = self.math_core.advance_stop(
            state['stop'], state['peak_signed'], state['entry_rate'], state['initial_distance'],
            state['atr'], close, direction, exit_parameters)
        assert math.isfinite(stop) and stop > 0 and math.isfinite(peak)
        assert direction*(stop-state['stop']) >= -max(1., abs(state['stop']))*1e-12
        assert peak >= state['peak_signed']-max(1., abs(state['peak_signed']))*1e-12
        state = {**state, 'stop':float(stop), 'peak_signed':float(peak), 'last_managed_bar':stamp}
        trade.set_custom_data(self.BOX_STATE_KEY, state)
        return state

    def custom_stoploss(self, pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs):
        if not self.is_box(trade.enter_tag):
            return super().custom_stoploss(pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs)
        state = self._managed_box_state(pair, trade, current_time)
        return None if not state else stoploss_from_absolute(state['stop'], current_rate=current_rate,
                                                             is_short=trade.is_short, leverage=trade.leverage)

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        self._long_observe_equity(current_time)
        if not self.is_box(trade.enter_tag):
            return super().custom_exit(pair, trade, current_time, current_rate, current_profit, **kwargs)
        state = self._managed_box_state(pair, trade, current_time)
        if not state:
            return 'box_missing_state'
        direction = -1 if trade.is_short else 1
        exit_parameters=getattr(self,'math_core',long_signal_math).parameters_for_tier(self.box_p,state.get('signal_tier','unknown'))
        if direction*(current_rate-state['stop']) <= 0:
            return 'box_gap_stop'
        if (exit_parameters.exit_style != 'trail'
                and direction*(current_rate-state['target']) >= 0):
            return 'box_midpoint'
        if (current_time-trade.open_date_utc).total_seconds() >= exit_parameters.hold_hours*3600:
            return 'box_time'
        row = self._box_row(pair, current_time)
        defer = getattr(self, '_four_defer_missing_exit', None)
        if row is None and callable(defer) and defer(pair, trade, current_time, 'tiered_retest'):
            return None
        if row is None or not bool(row['fb_valid']) or int(row['fb_box_id']) != int(state['box_id']):
            return 'box_invalidated'
        if ((pd.Timestamp(row['date'])+pd.Timedelta(hours=1)-pd.Timestamp(trade.open_date_utc)).total_seconds()
                >=exit_parameters.failure_hours*3600
                and direction*(float(row['close'])-state['entry_rate'])<=exit_parameters.failure_max_r*state['initial_distance']):
            return 'box_failed_followthrough'
        return None

    def adjust_trade_position(self, trade, *args, **kwargs):
        return None if self.is_box(trade.enter_tag) else super().adjust_trade_position(trade, *args, **kwargs)

    def confirm_trade_exit(self, pair, trade, order_type, amount, rate, time_in_force, exit_reason, current_time, **kwargs):
        if self.is_box(trade.enter_tag):
            return True
        return super().confirm_trade_exit(pair, trade, order_type, amount, rate, time_in_force, exit_reason, current_time, **kwargs)
