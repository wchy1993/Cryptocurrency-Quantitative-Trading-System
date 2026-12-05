"""Durable native execution adapter for the frozen R2 breakout entry.

Backtesting delegates unchanged. Live admission is persisted before submission;
callback time is never used as the identity of an entry. Native Order/Trade
objects retain all fills, fees, funding, leverage and VWAP accounting.
"""
from datetime import datetime, timezone
from functools import wraps
import copy
import json
import logging
import math
import os
import uuid

from freqtrade.persistence import Trade
from .breakout_probe import ProbeBreakoutMixin
from .breakout_structure import validate as validate_structure
from .breakout_refinement import validate_risk

logger = logging.getLogger(__name__)
ADMISSION = 'live_probe_admission'
SUBMISSION = 'live_probe_submission'
FAULT = 'live_probe_execution_fault'
FILLS = 'live_probe_processed_fills'


def live(strategy):
    return strategy._live_context_mode()


def initialize(strategy):
    strategy.probe_profile = dict(strategy.config['research_breakout_probe'])
    expected = dict(fraction=.125, confirmation_r=1., side='both', evidence='portfolio',
                    window=18, streak=4, evidence_risk_basis='filled', latched=True)
    if strategy.probe_profile != expected:
        raise ValueError('Only the frozen R2 probe is approved for this live adapter')
    strategy.structure_profile = dict(strategy.config['research_breakout_structure'])
    if strategy.structure_profile != dict(mode='path30', side='long', lookback=24, edge_escape=.3):
        raise ValueError('Only the frozen causal path30 structure is approved')
    validate_structure(strategy.structure_profile)
    strategy._structure_health = None
    strategy.refinement_scope = strategy.config['refinement_scope']
    strategy.refinement_profile = dict(strategy.config['research_breakout_refinement'])
    if strategy.refinement_scope != 'four' or strategy.refinement_profile != {'mode': 'none'}:
        raise ValueError('Live must retain all four frozen sleeves')
    validate_risk(strategy.refinement_profile)
    strategy._refinement_records_key = None
    strategy._refinement_records_cache = []
    strategy._probe_entry_decisions = {}
    strategy._probe_latest_admission = {}
    for name in ('structure_signals', 'refinement_signals'):
        (strategy.study_output / name).mkdir(exist_ok=True)
    strategy._load_probe_admissions()


class ProbeLiveAdapterMixin:
    def _save_probe_admissions(self):
        path = self.four_state_dir / 'probe_admissions_r2.json'
        temp = path.with_suffix('.tmp')
        with temp.open('w') as stream:
            json.dump(self._probe_durable, stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        # Persist the rename as well as its contents before authorizing an order.
        fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _load_probe_admissions(self):
        path = self.four_state_dir / 'probe_admissions_r2.json'
        if path.exists():
            self._probe_durable = json.loads(path.read_text())
            if self._probe_durable['parameters_sha256'] != self.parameters_sha256:
                raise ValueError('Probe admission contract changed')
        else:
            # Positions already present at cutover keep their existing plan.
            # This is a migration identity, never a calendar-dependent signal.
            self._probe_durable = dict(parameters_sha256=self.parameters_sha256,
                legacy_trade_ids=[t.id for t in Trade.get_trades_proxy(is_open=True)
                                  if str(t.enter_tag or '').startswith('bo_v9_')
                                  and not t.get_custom_data(self.KEY, None)], admissions=[])
            self._save_probe_admissions()

    def _probe_admission_for(self, trade):
        saved = trade.get_custom_data(ADMISSION, None)
        if saved:
            return saved
        side = 'short' if trade.is_short else 'long'
        identities={o.order_id for o in trade.orders if o.ft_order_side==trade.entry_side}
        matching = [r for r in self._probe_durable['admissions']
                    if r['pair'] == trade.pair and r['tag'] == trade.enter_tag and r['side'] == side
                    and r.get('trade_id') in (None, trade.id)
                    and r.get('exchange_order_id') in identities]
        if len(matching) != 1:
            raise ValueError('Probe admission is absent or ambiguous')
        return copy.deepcopy(matching[0])

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake,
                            min_stake, max_stake, leverage, entry_tag, side, **kwargs):
        if not live(self):
            return super().custom_stake_amount(pair, current_time, current_rate, proposed_stake,
                min_stake, max_stake, leverage, entry_tag, side, **kwargs)
        try:
            result = super().custom_stake_amount(pair, current_time, current_rate, proposed_stake,
                min_stake, max_stake, leverage, entry_tag, side, **kwargs)
            if result and self._probe_eligible(entry_tag, side):
                decision = self._probe_entry_decisions[(pair, int(current_time.timestamp()))]
                self._probe_latest_admission[(pair, entry_tag, side)] = dict(
                    sampled_at=current_time.timestamp(), signal_hour=int(current_time.timestamp())//3600,
                    decision=copy.deepcopy(decision), quantity=float(result)*leverage/current_rate,
                    leverage=float(leverage))
            return result
        except Exception:
            logger.exception('R2 stake rejected: %s', pair)
            return 0.

    def confirm_trade_entry(self, pair, order_type, amount, rate, time_in_force,
                            current_time, entry_tag, side, **kwargs):
        if not live(self):
            return super().confirm_trade_entry(pair, order_type, amount, rate, time_in_force,
                current_time, entry_tag, side, **kwargs)
        try:
            allowed = super().confirm_trade_entry(pair, order_type, amount, rate, time_in_force,
                current_time, entry_tag, side, **kwargs)
            if not allowed or not self._probe_eligible(entry_tag, side):
                return allowed
            source = self._probe_latest_admission[(pair, entry_tag, side)]
            now = current_time.timestamp()
            if not (0 <= now-source['sampled_at'] <= 60
                    and int(now)//3600 == source['signal_hour']
                    and 0 < amount <= source['quantity']*(1+1e-10)):
                return False
            record = dict(source, id=uuid.uuid4().hex, pair=pair, tag=entry_tag, side=side,
                          approved_at=now, requested_amount=float(amount), requested_rate=float(rate))
            # Do not create two ambiguous admissions on an identical callback.
            recent = self._probe_durable['admissions']
            if recent and all(recent[-1].get(k) == record.get(k) for k in
                              ('pair', 'tag', 'side', 'approved_at', 'requested_amount', 'requested_rate')):
                self._save_probe_admissions()
                self._probe_transport_admission=recent[-1]['id']
                return True
            self._probe_durable['admissions'].append(record)
            try:
                self._save_probe_admissions()
            except Exception:
                self._probe_durable['admissions'].pop()
                raise
            self._probe_transport_admission=record['id']
            return True
        except Exception:
            logger.exception('R2 admission rejected before order submission: %s', pair)
            return False

    def order_filled(self, pair, trade, order, current_time, **kwargs):
        if not live(self) or not str(trade.enter_tag or '').startswith('bo_v9_'):
            return super().order_filled(pair, trade, order, current_time, **kwargs)
        if trade.id in self._probe_durable['legacy_trade_ids']:
            return super(ProbeBreakoutMixin, self).order_filled(pair, trade, order, current_time, **kwargs)
        # Native callbacks can include canceled zero-fill orders. They must not
        # initialize a probe or consume its single filled addition.
        if order.ft_order_side != trade.entry_side or float(order.filled or 0.) <= 0:
            return super(ProbeBreakoutMixin, self).order_filled(pair, trade, order, current_time, **kwargs)
        done = trade.get_custom_data(FILLS, []) or []
        if order.order_id in done:
            return None
        try:
            admission = self._probe_admission_for(trade)
            trade.set_custom_data(ADMISSION, admission)
            self._probe_entry_decisions[(pair, int(self._trade_open_time(trade).timestamp()))] = admission['decision']
            result = super().order_filled(pair, trade, order, current_time, **kwargs)
            if str(order.ft_order_tag) == 'bo_probe_confirmed':
                trade.set_custom_data(SUBMISSION, dict(phase='filled', order_id=order.order_id))
            trade.set_custom_data(FILLS, [*done, order.order_id])
            for record in self._probe_durable['admissions']:
                if record['id'] == admission['id']:
                    record['trade_id'] = trade.id
            self._save_probe_admissions()
            Trade.commit()
            return result
        except Exception as exc:
            trade.set_custom_data(FAULT, dict(reason=type(exc).__name__, at=current_time.isoformat()))
            Trade.commit()
            logger.exception('R2 fill requires native protective exit: trade=%s', trade.id)

    def adjust_trade_position(self, trade, *args, **kwargs):
        if not live(self):
            return super().adjust_trade_position(trade, *args, **kwargs)
        try:
            if trade.get_custom_data(FAULT, None):
                return None
            pending = trade.get_custom_data(SUBMISSION, {}) or {}
            if pending.get('phase') in {'submitting', 'uncertain', 'filled'}:
                return None
            return super().adjust_trade_position(trade, *args, **kwargs)
        except Exception:
            logger.exception('R2 addition denied after validation error: trade=%s', trade.id)
            return None

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        if live(self) and trade.get_custom_data(FAULT, None):
            return 'bo_probe_execution_guard'
        return super().custom_exit(pair, trade, current_time, current_rate, current_profit, **kwargs)


def install(strategy):
    """Install version-scoped native hooks; dormant outside this Live/Dry class."""
    import freqtrade
    from freqtrade.freqtradebot import FreqtradeBot
    from . import probe_stop_sync as protection
    from . import probe_order_recovery as recovery
    from .actual_order_sizing import bindings
    if freqtrade.__version__ != '2026.6':
        raise RuntimeError('R2 execution adapter requires audited Freqtrade 2026.6')
    strategy.probe_live_execution_enabled = True
    if getattr(FreqtradeBot.execute_entry, '_r2_probe_native', False):
        return

    def enabled(engine):
        return bool(getattr(engine.strategy, 'probe_live_execution_enabled', False)) and live(engine.strategy)

    original_entry = FreqtradeBot.execute_entry
    original_fill = FreqtradeBot._update_trade_after_fill
    original_cancel = FreqtradeBot.cancel_stoploss_on_exchange
    original_manage = FreqtradeBot.manage_trade_stoploss_orders
    original_handle = FreqtradeBot.handle_trade

    @wraps(original_cancel)
    def cancel(engine, trade, *args, **kwargs):
        if enabled(engine) and getattr(engine, '_r2_preserve_stop_trade', None) is trade and trade.is_open:
            return trade
        return original_cancel(engine, trade, *args, **kwargs)

    @wraps(original_fill)
    def filled(engine, trade, order, send_msg):
        protected = enabled(engine) and protection.campaign(engine.strategy, trade)
        if not protected or order.ft_order_side != trade.entry_side or float(order.filled or 0.) <= 0:
            return original_fill(engine, trade, order, send_msg)
        previous = getattr(engine, '_r2_preserve_stop_trade', None)
        engine._r2_preserve_stop_trade = trade
        try:
            result = original_fill(engine, trade, order, send_msg)
        finally:
            engine._r2_preserve_stop_trade = previous
        if trade.is_open and not trade.has_open_orders:
            protection.ensure(engine, trade)
        return result

    @wraps(original_entry)
    def entry(engine, pair, stake_amount, price=None, *, is_short=False, ordertype=None,
              enter_tag=None, trade=None, mode='initial', leverage_=None):
        addition = enabled(engine) and trade is not None and enter_tag == 'bo_probe_confirmed'
        if not addition:
            initial = enabled(engine) and trade is None and str(enter_tag or '').startswith('bo_v9_')
            original_create=engine.exchange.create_order
            if initial:
                engine.strategy._probe_transport_admission=None
            def submitted(**opts):
                if not initial:
                    return original_create(**opts)
                identity=engine.strategy._probe_transport_admission
                saved=next((r for r in engine.strategy._probe_durable['admissions'] if r['id']==identity),None)
                if saved is None:
                    raise RuntimeError('Initial R2 order lacks durable authorization')
                row=original_create(**opts)
                saved['exchange_order_id']=str(row['id'])
                try:
                    engine.strategy._save_probe_admissions()
                except Exception:
                    # The exchange already accepted this order: return it to
                    # native bookkeeping even if disk persistence failed. The
                    # fill adapter records a fault and requests a native exit.
                    logger.exception('R2 accepted order admission binding could not persist')
                return row
            with bindings(engine.exchange,create_order=submitted):
                result = original_entry(engine, pair, stake_amount, price, is_short=is_short,
                    ordertype=ordertype, enter_tag=enter_tag, trade=trade, mode=mode, leverage_=leverage_)
            if enabled(engine):
                for current in Trade.get_trades_proxy(pair=pair, is_open=True):
                    if protection.campaign(engine.strategy, current):
                        protection.finish_partial_entry(engine, current)
            return result
        state = trade.get_custom_data(engine.strategy.KEY, None)
        pending = trade.get_custom_data(SUBMISSION, {}) or {}
        if (not state or state['added'] or trade.has_open_orders or trade.nr_of_successful_exits
                or pending.get('phase') in {'submitting', 'uncertain', 'filled'}):
            return False
        if not protection.ensure(engine, trade):
            return False
        # Repeat quantity and budget validation immediately before sending, at
        # the actual native entry price. Never infer permission from free cash.
        now = datetime.now(timezone.utc)
        rate = float(price or engine.exchange.get_rate(pair, side='entry', is_short=is_short, refresh=True))
        maximum = engine.wallets.get_available_stake_amount()
        minimum = engine.exchange.get_min_pair_stake_amount(pair, rate, engine.strategy.stoploss, trade.leverage)
        check = engine.strategy.adjust_trade_position(trade, now, rate, trade.calc_profit_ratio(rate),
            minimum, maximum, rate, rate, trade.calc_profit_ratio(rate), trade.calc_profit_ratio(rate))
        if not check or check[1] != 'bo_probe_confirmed' or stake_amount > check[0]*(1+1e-10):
            return False
        submission=dict(phase='submitting', at=now.isoformat(), client_order_id='r2p'+uuid.uuid4().hex,
            submitted_ms=int(now.timestamp()*1000), rate=rate,
            quantity=float(engine.exchange.amount_to_contract_precision(pair,stake_amount/rate*trade.leverage)))
        trade.set_custom_data(SUBMISSION, submission)
        Trade.commit()
        previous = getattr(engine, '_r2_preserve_stop_trade', None)
        engine._r2_preserve_stop_trade = trade
        before_ids = {o.order_id for o in trade.orders}
        original_params=engine.exchange._get_params
        def entry_params(side,ordertype,leverage,reduceOnly,time_in_force='GTC'):
            values=original_params(side,ordertype,leverage,reduceOnly,time_in_force)
            if not reduceOnly and ordertype=='market' and side==trade.entry_side:
                values=dict(values,newClientOrderId=submission['client_order_id'])
            return values
        try:
            with bindings(engine.exchange,_get_params=entry_params):
                result = original_entry(engine, pair, stake_amount, rate, is_short=is_short,
                    ordertype=ordertype, enter_tag=enter_tag, trade=trade, mode=mode, leverage_=leverage_)
        except Exception:
            if (trade.get_custom_data(SUBMISSION,{}) or {}).get('phase')!='filled':
                trade.set_custom_data(SUBMISSION, dict(submission,phase='uncertain'))
            Trade.commit()
            raise
        finally:
            engine._r2_preserve_stop_trade = previous
        added = [o for o in trade.orders if o.order_id not in before_ids and o.ft_order_side == trade.entry_side]
        if not result and not added:
            trade.set_custom_data(SUBMISSION, dict(phase='rejected', at=now.isoformat()))
            Trade.commit()
        protection.finish_partial_entry(engine, trade)
        if trade.is_open and not trade.has_open_orders:
            protection.ensure(engine, trade)
        return result

    @wraps(original_manage)
    def managed(engine, trade, orders):
        if enabled(engine) and protection.campaign(engine.strategy, trade):
            protection.ensure(engine, trade, orders)
            return
        return original_manage(engine, trade, orders)

    @wraps(original_handle)
    def handled(engine, trade):
        if enabled(engine) and protection.campaign(engine.strategy,trade):
            if not recovery.reconcile(engine,trade):
                return False
        return original_handle(engine,trade)

    entry._r2_probe_native = True
    FreqtradeBot.execute_entry = entry
    FreqtradeBot._update_trade_after_fill = filled
    FreqtradeBot.cancel_stoploss_on_exchange = cancel
    FreqtradeBot.manage_trade_stoploss_orders = managed
    FreqtradeBot.handle_trade = handled
