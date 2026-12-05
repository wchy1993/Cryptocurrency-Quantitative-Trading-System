"""Native stop response validation shared with the audited adapter."""
import math
from freqtrade.persistence import Order, Trade

def positive(value):
    try:
        value = float(value)
        return value if math.isfinite(value) and value > 0 else None
    except (TypeError, ValueError):
        return None

def same(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-10)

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
