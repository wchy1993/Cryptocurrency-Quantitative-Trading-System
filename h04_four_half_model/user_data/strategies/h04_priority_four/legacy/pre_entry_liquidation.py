"""Hypothetical liquidation boundary for a new isolated futures position.

Live Exchange.get_liquidation_price reads an already-open exchange position.
It cannot price an order which has not been submitted. Use the exchange's
native formula and the same configured buffer for pre-entry checks only;
existing-position updates keep using the original exchange method.
"""
import math

from freqtrade.enums import MarginMode, TradingMode


def pre_entry_liquidation_price(
    exchange, *, pair, open_rate, is_short, amount, stake_amount, leverage,
    wallet_balance, open_trades=None,
):
    arguments = dict(pair=pair, open_rate=open_rate, is_short=is_short,
        amount=amount, stake_amount=stake_amount, leverage=leverage,
        wallet_balance=wallet_balance, open_trades=open_trades or [])
    if exchange._config['dry_run']:
        # Keep the frozen backtest/paper calculation exactly as it was.
        return exchange.get_liquidation_price(**arguments)

    if (exchange.trading_mode != TradingMode.FUTURES
            or exchange.margin_mode != MarginMode.ISOLATED or open_trades):
        return None
    values = (open_rate, amount, stake_amount, leverage, wallet_balance)
    if not all(math.isfinite(value) and value > 0 for value in values) or leverage < 1:
        return None
    if not math.isclose(wallet_balance, stake_amount, rel_tol=1e-10, abs_tol=1e-10):
        return None
    buffer = float(exchange.liquidation_buffer)
    if not math.isfinite(buffer) or not 0 <= buffer < 1:
        return None

    # On isolated Binance futures this uses cached maintenance tiers only.
    # Never toggle dry_run or replace methods on the running exchange object.
    raw = exchange.dry_run_liquidation_price(**arguments)
    if raw is None or not math.isfinite(raw):
        return None
    distance = abs(open_rate - raw) * buffer
    buffered = raw - distance if is_short else raw + distance
    return max(buffered, 0.0) if math.isfinite(buffered) else None
