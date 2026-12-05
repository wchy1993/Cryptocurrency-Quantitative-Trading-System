"""Grid partial-exit stop reconciliation for Freqtrade 2026.6.

Follow the original strategy's price, including native after-fill widening.
For LIVE, acknowledge a replacement before retiring the previous reduce-only
order. No stop callback is overridden and no risk/entry parameter is changed.
"""
from __future__ import annotations

from datetime import datetime, timezone
from functools import wraps
import logging
import math

from ccxt import ROUND_DOWN, ROUND_UP
from freqtrade.persistence import Order, Trade

logger = logging.getLogger(__name__)
VERSION = "grid_stop_sync_native_rule_v2_20261031"
KEY = "grid_stop_sync_v2"
LEGACY_KEY = "grid_stop_sync_v1"


def positive(value):
    try:
        value = float(value)
        return value if math.isfinite(value) and value > 0 else None
    except (TypeError, ValueError):
        return None


def same(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-10)


def reduced_grid(strategy, trade):
    return (strategy._component(trade.enter_tag) == "grid"
            and trade.is_open and positive(trade.amount) is not None
            and trade.nr_of_successful_exits > 0)


def live(strategy):
    mode = getattr(getattr(strategy, "dp", None), "runmode", None)
    return str(getattr(mode, "value", mode)) == "live"


def stop_price(order):
    return positive(order.get("stopPrice") or order.get("triggerPrice")
                    or order.get("info", {}).get("triggerPrice"))


def valid_stop(trade, order):
    info = order.get("info") or {}
    kind = str(info.get("orderType") or order.get("type") or "").upper()
    reduce_only = order.get("reduceOnly", info.get("reduceOnly"))
    return (order.get("status") == "open"
            and order.get("status_stop") != "triggered"
            and order.get("side") == trade.exit_side
            and kind in {"MARKET", "STOP_MARKET", "STOP", "STOPLOSS"}
            and reduce_only in (True, "true", "TRUE")
            and float(order.get("filled") or 0) == 0
            and stop_price(order) is not None
            and positive(order.get("amount")) is not None)


def matches(trade, order, target):
    return (valid_stop(trade, order) and same(order["amount"], trade.amount)
            and same(stop_price(order), target))


def save_state(trade, **updates):
    previous = trade.get_custom_data(KEY, {}) or {}
    updated = dict(previous, **updates)
    if updated != previous:
        trade.set_custom_data(KEY, updated)
        Trade.commit()
    return updated


def position_matches(engine, trade):
    positions = engine.exchange.fetch_positions(trade.pair)
    active = [p for p in positions if positive(p.get("contracts"))]
    if len(active) != 1:
        return False
    p = active[0]
    quantity = float(p["contracts"]) * float(p.get("contractSize") or 1.)
    return (p.get("symbol") == trade.pair
            and p.get("side") == ("short" if trade.is_short else "long")
            and same(quantity, trade.amount))


def register_order(trade, payload, target):
    identity = str(payload["id"])
    existing = next((o for o in trade.orders if o.order_id == identity), None)
    if existing is None:
        existing = Order.parse_from_ccxt_object(
            payload, trade.pair, "stoploss", trade.amount, target)
        # Leave terminal/triggered responses queued for the native stop loop;
        # only that loop may book an execution and close the campaign.
        existing.ft_is_open = True
        trade.orders.append(existing)
    else:
        if payload.get("status") == "open" and payload.get("status_stop") != "triggered":
            existing.update_from_ccxt_object(payload)
    Trade.commit()


def recover_unknown_create(engine, trade, state, target):
    """Recover an accepted-but-timed-out request without sending a duplicate.

    Only adopt an exact stop absent from the pre-request snapshot and created
    in this request's time window. Ambiguity retains the previous protection
    and blocks Grid increases; it never retries an unacknowledged create.
    """
    rows = engine.exchange._api.fetch_open_orders(trade.pair, params={"stop": True})
    found = []
    for raw in rows:
        order = engine.exchange._order_contracts_to_amount(raw)
        if (str(order.get("id")) not in state.get("previous_ids", [])
                and float(order.get("timestamp") or 0) >= state["attempt_ms"] - 2000
                and matches(trade, order, target)):
            found.append(order)
    if len(found) != 1:
        return None
    register_order(trade, found[0], target)
    save_state(trade, replacement_id=str(found[0]["id"]), phase="awaiting_ack")
    return found[0]


def reconcile(engine, trade, orders):
    strategy = engine.strategy
    active = [o for o in orders if valid_stop(trade, o)]
    state = trade.get_custom_data(KEY, {}) or {}
    if trade.has_open_orders:
        if state.get("phase") not in {"unknown_create", "awaiting_ack", "cleanup_pending"}:
            save_state(trade, phase="waiting_fill")
        return True
    if trade.get_custom_data(LEGACY_KEY, None) and not state.get("native_rule_restored"):
        # One-time repair of V1's extra price clamp. Reuse the exact original
        # after-fill callback with current fills/funding; no hard-coded price.
        # A crossed/triggered old stop must finish through native accounting.
        rate = engine.exchange.get_rate(trade.pair, side="exit", is_short=trade.is_short, refresh=True)
        if not active or (rate >= trade.stop_loss if trade.is_short else rate <= trade.stop_loss):
            return True
        before = trade.stop_loss
        strategy.ft_stoploss_adjust(
            rate, trade, datetime.now(timezone.utc), trade.calc_profit_ratio(rate), 0., after_fill=True)
        state = save_state(trade, native_rule_restored=True, restored_from_stop=before,
                           restored_to_stop=trade.stop_loss, phase="needs_sync")
        logger.info("Grid original after-fill rule restored: trade=%s old=%s native=%s",
                    trade.id, before, trade.stop_loss)
    desired = positive(trade.stoploss_or_liquidation)
    if desired is None:
        return False
    desired = engine.exchange.price_to_precision(
        trade.pair, desired, rounding_mode=ROUND_DOWN if trade.is_short else ROUND_UP)
    # Finish an ambiguous request at its original target before starting
    # another. A newly calculated strategy target is never silently locked.
    pending = state.get("phase") in {"unknown_create", "awaiting_ack", "cleanup_pending"}
    target = positive(state.get("requested_stop")) if pending else None
    target = target or desired
    save_state(trade, desired_stop=desired)
    if not active and not state.get("phase") in {"unknown_create", "awaiting_ack"}:
        # Native missing-stop/emergency handling remains authoritative.
        return False
    exact = [o for o in active if matches(trade, o, target)]
    if len(active) == 1 and exact:
        save_state(trade, phase="synced" if same(target, desired) else "needs_sync", amount=trade.amount,
                   replacement_id=str(exact[0]["id"]))
        return True
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    attempts = getattr(strategy, "_grid_stop_sync_attempts", {})
    if now_ms - attempts.get(trade.id, 0) < 30000:
        return True
    strategy._grid_stop_sync_attempts = dict(attempts)
    strategy._grid_stop_sync_attempts[trade.id] = now_ms
    if not position_matches(engine, trade):
        save_state(trade, phase="position_mismatch")
        logger.error("Grid stop sync deferred: exchange position differs, trade=%s", trade.id)
        return True
    replacement = exact[-1] if exact else None
    if replacement is None and state.get("phase") == "unknown_create":
        replacement = recover_unknown_create(engine, trade, state, target)
        if replacement is None:
            logger.error("Grid stop create remains unacknowledged; retaining old protection, trade=%s", trade.id)
            return True
    if replacement is None and state.get("phase") == "awaiting_ack":
        # The previously registered order will be fetched/processed by the
        # native stop loop. Never place another while its result is unclear.
        return True
    if replacement is None:
        rate = engine.exchange.get_rate(trade.pair, side="exit", is_short=trade.is_short, refresh=True)
        if (rate >= target if trade.is_short else rate <= target):
            save_state(trade, phase="stop_crossed")
            return True
        previous_ids = [str(o["id"]) for o in active]
        # Snapshot all conditional IDs before sending, including orders not
        # in the bot ledger, so a timeout cannot adopt somebody else's order.
        previous_ids += [str(o["id"]) for o in engine.exchange._api.fetch_open_orders(
            trade.pair, params={"stop": True})]
        save_state(trade, phase="unknown_create", amount=trade.amount,
                   attempt_ms=now_ms, previous_ids=list(set(previous_ids)), replacement_id=None,
                   requested_stop=target)
        try:
            replacement = engine.exchange.create_stoploss(
                pair=trade.pair, amount=trade.amount, stop_price=target,
                order_types=strategy.order_types, side=trade.exit_side, leverage=trade.leverage)
        except Exception:
            logger.exception("Grid replacement not acknowledged; old stop retained, trade=%s", trade.id)
            return True
        register_order(trade, replacement, target)
        save_state(trade, phase="awaiting_ack", replacement_id=str(replacement["id"]))
    # A successful POST alone is not the acknowledgement used for retirement.
    acknowledged = engine.exchange.fetch_stoploss_order(str(replacement["id"]), trade.pair)
    register_order(trade, acknowledged, target)
    if not matches(trade, acknowledged, target) or not position_matches(engine, trade):
        return True
    save_state(trade, phase="cleanup_pending", replacement_id=str(acknowledged["id"]))
    for old in active:
        if str(old["id"]) == str(acknowledged["id"]):
            continue
        try:
            result = engine.exchange.cancel_stoploss_order_with_result(
                str(old["id"]), trade.pair, float(old["amount"]))
            engine.update_trade_state(trade, str(old["id"]), result, stoploss_order=True)
            if result.get("status") not in {"canceled", "cancelled", "expired", "rejected"}:
                return True
        except Exception:
            logger.exception("Grid old-stop cleanup pending; replacement retained, trade=%s", trade.id)
            return True
        if not trade.is_open:
            return True
    save_state(trade, phase="synced" if same(target, desired) else "needs_sync", amount=trade.amount)
    logger.info("Grid stop synchronized: trade=%s pair=%s amount=%.12g stop=%.12g order=%s",
                trade.id, trade.pair, trade.amount, target, acknowledged["id"])
    return True


def install():
    """A narrow runtime hook; it is inert for every other strategy/trade."""
    import freqtrade
    from freqtrade.freqtradebot import FreqtradeBot
    if freqtrade.__version__ != "2026.6":
        raise RuntimeError("Grid stop adapter requires audited Freqtrade 2026.6")
    previous = FreqtradeBot.manage_trade_stoploss_orders
    if getattr(previous, "_grid_stop_sync_version", None) == VERSION:
        return
    # Hot reload must remove V1's policy; chaining it would reapply its clamp
    # when V2 delegates missing-stop or unrelated-trade handling.
    if getattr(previous, "_grid_stop_sync_version", None):
        previous = getattr(previous, "_grid_stop_sync_original", None) or previous.__wrapped__

    @wraps(previous)
    def managed(engine, trade, orders):
        strategy = engine.strategy
        enabled = getattr(strategy, "GRID_STOP_SYNC_ENABLED", False)
        if not (enabled and live(strategy) and reduced_grid(strategy, trade)
                and engine.config.get("exchange", {}).get("name") == "binance"):
            return previous(engine, trade, orders)
        try:
            if reconcile(engine, trade, orders):
                return
        except Exception:
            logger.exception("Grid stop sync failed; previous protection retained, trade=%s", trade.id)
            state = trade.get_custom_data(KEY, {}) or {}
            phase = state.get("phase")
            save_state(trade, phase=phase if phase in {
                "unknown_create", "awaiting_ack", "cleanup_pending"} else "sync_error")
            return
        return previous(engine, trade, orders)

    managed._grid_stop_sync_version = VERSION
    managed._grid_stop_sync_original = previous
    FreqtradeBot.manage_trade_stoploss_orders = managed


class GridStopOrderSyncMixin:
    GRID_STOP_SYNC_ENABLED = True

    def adjust_trade_position(self, trade, *args, **kwargs):
        result = super().adjust_trade_position(trade, *args, **kwargs)
        if live(self) and reduced_grid(self, trade) and result is not None:
            amount = result[0] if isinstance(result, tuple) else result
            state = trade.get_custom_data(KEY, {}) or {}
            if amount > 0:
                if (state.get("phase") != "synced"
                        or not same(state.get("amount") or 0., trade.amount)
                        or not same(state.get("desired_stop") or 0., trade.stoploss_or_liquidation)):
                    return None
        return result
