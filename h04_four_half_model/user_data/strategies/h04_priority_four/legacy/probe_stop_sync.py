"""Whole-position stop ACK reconciliation for R2 native probe fills only."""
from datetime import datetime, timezone
import logging
from ccxt import ROUND_DOWN, ROUND_UP
from freqtrade.persistence import Trade
from .GridStopOrderSyncV2 import (valid_stop, matches, same, positive,
                                 register_order, position_matches)

logger = logging.getLogger(__name__)
KEY = 'live_probe_stop_sync_r2'
FAULT = 'live_probe_execution_fault'


def campaign(strategy, trade):
    if not str(trade.enter_tag or '').startswith('bo_v9_'):
        return False
    if trade.get_custom_data(strategy.KEY, None):
        return True
    if trade.id in strategy._probe_durable['legacy_trade_ids']:
        return False
    try:
        return bool(strategy._probe_admission_for(trade)['decision']['required'])
    except Exception:
        return False


def save(trade, **values):
    state = dict(trade.get_custom_data(KEY, {}) or {}, **values)
    trade.set_custom_data(KEY, state)
    Trade.commit()
    return state


def guard(trade, reason):
    # Native custom_exit submits the regular reduce-only market exit. This
    # remains persisted through restarts and never changes fill accounting.
    trade.set_custom_data(FAULT, dict(reason=reason, at=datetime.now(timezone.utc).isoformat()))
    Trade.commit()
    logger.error('R2 protection requests native exit: trade=%s reason=%s', trade.id, reason)


def finish_partial_entry(engine, trade):
    """Make partial market fills terminal before native amount/stop bookkeeping.

    Freqtrade does not count an open partial entry in Trade.amount. We cancel
    only its remaining entry quantity and let native update_trade_state book
    the exchange-reported filled quantity; no synthetic fills are introduced.
    """
    for order in list(trade.orders):
        if not order.ft_is_open or order.ft_order_side != trade.entry_side:
            continue
        try:
            current = engine.exchange.fetch_order(order.order_id, trade.pair)
            if current.get('status') == 'open' and float(current.get('filled') or 0.) > 0:
                current = engine.exchange.cancel_order_with_result(order.order_id, trade.pair, order.amount)
            if current.get('status') in {'closed', 'canceled', 'cancelled', 'expired', 'rejected'}:
                if float(current.get('filled') or 0.) > 0:
                    engine.update_trade_state(trade, order.order_id, current)
                else:
                    engine.handle_cancel_enter(trade, current, order, 'r2_probe_unfilled')
                    if str(order.ft_order_tag) == 'bo_probe_confirmed':
                        trade.set_custom_data('live_probe_submission', dict(phase='rejected', order_id=order.order_id))
                        Trade.commit()
            elif float(current.get('filled') or 0.) > 0:
                guard(trade, 'partial_entry_not_terminal')
        except Exception:
            guard(trade, 'partial_entry_reconciliation_unknown')
            logger.exception('Cannot reconcile partial R2 entry: trade=%s', trade.id)


def ensure(engine, trade, orders=None):
    if not trade.is_open or positive(trade.amount) is None or trade.has_open_orders:
        return False
    if engine.config.get('dry_run'):
        # Freqtrade simulates stop triggers internally in DRY-RUN. Never query
        # a real account or issue a conditional order from this branch.
        save(trade, phase='dry_run_simulated', amount=float(trade.amount))
        return True
    try:
        return _ensure(engine, trade, orders)
    except Exception:
        guard(trade, 'stop_ack_or_position_unknown')
        logger.exception('R2 protection validation failed: trade=%s', trade.id)
        return False


def _ensure(engine, trade, orders):
    if orders is None:
        orders = [engine.exchange.fetch_stoploss_order(o.order_id, trade.pair) for o in trade.open_sl_orders]
    # Let the native stop loop process a triggered/closed stop before taking
    # any other action. It alone owns execution and position reconciliation.
    if any(o.get('status') == 'closed' or o.get('status_stop') == 'triggered' for o in orders):
        return False
    if not position_matches(engine, trade):
        guard(trade, 'stop_position_mismatch')
        return False
    target = positive(trade.stoploss_or_liquidation)
    if target is None:
        guard(trade, 'missing_native_stop')
        return False
    target = engine.exchange.price_to_precision(trade.pair, target,
        rounding_mode=ROUND_DOWN if trade.is_short else ROUND_UP)
    active = [o for o in orders if valid_stop(trade, o)]
    state = trade.get_custom_data(KEY, {}) or {}
    pending = state.get('phase') in {'unknown_create', 'awaiting_ack', 'cleanup_pending'}
    requested = state.get('requested_stop') if pending else target
    exact = [o for o in active if matches(trade, o, requested)]
    replacement = exact[-1] if exact else None
    if replacement is None and state.get('phase') == 'unknown_create':
        rows = engine.exchange._api.fetch_open_orders(trade.pair, params={'stop': True})
        found = []
        for raw in rows:
            row = engine.exchange._order_contracts_to_amount(raw)
            if (str(row.get('id')) not in state['previous_ids']
                    and float(row.get('timestamp') or 0) >= state['attempt_ms']-2000
                    and matches(trade, row, requested)):
                found.append(row)
        if len(found) != 1:
            guard(trade, 'stop_create_result_unknown')
            return False
        replacement = found[0]
        register_order(trade, replacement, requested)
        save(trade, phase='awaiting_ack', replacement_id=str(replacement['id']))
    if replacement is None and state.get('phase') == 'awaiting_ack':
        replacement = engine.exchange.fetch_stoploss_order(state['replacement_id'], trade.pair)
    if replacement is None:
        rate = engine.exchange.get_rate(trade.pair, side='exit', is_short=trade.is_short, refresh=True)
        if (rate >= requested if trade.is_short else rate <= requested):
            guard(trade, 'stop_crossed_before_ack')
            return False
        previous = engine.exchange._api.fetch_open_orders(trade.pair, params={'stop': True})
        save(trade, phase='unknown_create', requested_stop=requested,
             previous_ids=list({str(o['id']) for o in [*previous, *active]}),
             attempt_ms=int(datetime.now(timezone.utc).timestamp()*1000), amount=float(trade.amount))
        # A timeout remains unknown until an exact new exchange order can be
        # recovered. Never send another create blindly on a callback retry.
        replacement = engine.exchange.create_stoploss(pair=trade.pair, amount=trade.amount,
            stop_price=requested, order_types=engine.strategy.order_types,
            side=trade.exit_side, leverage=trade.leverage)
        register_order(trade, replacement, requested)
        save(trade, phase='awaiting_ack', replacement_id=str(replacement['id']))
    acknowledged = engine.exchange.fetch_stoploss_order(str(replacement['id']), trade.pair)
    register_order(trade, acknowledged, requested)
    if not matches(trade, acknowledged, requested) or not position_matches(engine, trade):
        guard(trade, 'replacement_stop_not_acknowledged')
        return False
    save(trade, phase='cleanup_pending', replacement_id=str(acknowledged['id']))
    for old in active:
        if str(old['id']) == str(acknowledged['id']):
            continue
        canceled = engine.exchange.cancel_stoploss_order_with_result(str(old['id']), trade.pair, float(old['amount']))
        engine.update_trade_state(trade, str(old['id']), canceled, stoploss_order=True)
        if canceled.get('status') not in {'canceled', 'cancelled', 'expired', 'rejected'} or not trade.is_open:
            return False
    save(trade, phase='synced' if same(requested, target) else 'needs_sync',
         requested_stop=requested, amount=float(trade.amount), last_ack_at=datetime.now(timezone.utc).isoformat())
    return same(requested, target)
