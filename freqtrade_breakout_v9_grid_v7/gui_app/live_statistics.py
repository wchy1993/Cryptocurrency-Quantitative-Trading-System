"""Read-only GUI statistics across the successive real-money strategy ledgers."""
from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
import sqlite3
from typing import Any

from readonly_sqlite import open_readonly_sqlite

USER_DATA = Path(__file__).resolve().parent.parent / 'user_data'
# Explicit LIVE sources only: never glob dry-run databases, backups or research.
LIVE_LEDGER_PATHS = tuple(USER_DATA / name for name in (
    'tradesv3.v10f_grid_v8_dual.live.sqlite',
    'tradesv3.v11_adaptive_grid_v8_dual.live.sqlite',
    'tradesv3.breakout_v15_max2.live.sqlite',
    'tradesv3.breakout_v16_mtf_max2.live.sqlite',
    'tradesv3.breakout_v16_grid_v15_combined.live.sqlite',
    'tradesv3.breakout_v17_grid_v16_dynamic.live.sqlite',
    'tradesv3.adaptive_priority_four_v1.live.sqlite',
))
LIVE_STATISTICS_START = datetime(2026, 7, 31, 15, tzinfo=timezone.utc)
LIVE_STATISTICS_SCOPE = '实盘统计自 2026-08-01（日本时间）'


def _date(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)


def _number(value: Any) -> float:
    result = float(value or 0.0)
    if not math.isfinite(result):
        raise ValueError('实盘账本含无效盈亏数值')
    return result


def read_live_statistics(
    paths: tuple[Path, ...] = LIVE_LEDGER_PATHS,
    *, start: datetime = LIVE_STATISTICS_START,
) -> dict[str, Any]:
    """Count each completed campaign once using its net USDT profit.

    An open campaign contributes only its realized partial-exit PnL, not a win
    or loss. Exchange order IDs identify copied/migrated trades; the natural
    entry key also catches copies with no order rows. Successor ledgers win
    over predecessor snapshots. Conflicting completed copies are rejected.
    """
    start = start.astimezone(timezone.utc)
    seen_paths: set[Path] = set()
    unique: dict[tuple[Any, ...], dict[str, Any]] = {}
    order_keys: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    sources = []
    duplicates = 0
    for path in paths:
        path = path.resolve()
        if path in seen_paths or not path.is_file():
            continue
        seen_paths.add(path)
        with open_readonly_sqlite(path) as db:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA query_only = ON')
            db.execute('BEGIN')
            trades = [dict(r) for r in db.execute('SELECT * FROM trades ORDER BY id')]
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            entry_orders: dict[int, str] = {}
            if 'orders' in tables:
                by_id = {t['id']: t for t in trades}
                for order in db.execute('SELECT * FROM orders ORDER BY id'):
                    trade = by_id.get(order['ft_trade_id'])
                    if (trade and order['order_id'] and (order['filled'] or 0) > 0
                            and order['ft_order_side'] == ('sell' if trade['is_short'] else 'buy')):
                        entry_orders.setdefault(trade['id'], str(order['order_id']))
        sources.append(path.name)
        for trade in trades:
            opened = _date(trade['open_date'])
            if opened < start:
                continue
            natural = (trade['exchange'], trade['pair'], bool(trade['is_short']), opened.isoformat())
            order = entry_orders.get(trade['id'])
            order_key = (trade['exchange'], trade['pair'], bool(trade['is_short']), order) if order else None
            key = order_keys.get(order_key, natural) if order_key else natural
            existing = unique.get(key)
            if existing:
                duplicates += 1
                if not existing['is_open'] and not trade['is_open']:
                    if not math.isclose(_number(existing['close_profit_abs']),
                                        _number(trade['close_profit_abs']), abs_tol=1e-7, rel_tol=0):
                        raise ValueError(f"重复实盘记录盈亏不一致：{trade['pair']} {opened.isoformat()}")
                if not existing['is_open'] and trade['is_open']:
                    continue
            unique[key] = trade
            if order_key:
                order_keys[order_key] = key
    closed = [t for t in unique.values() if not t['is_open']]
    if any(t['close_profit_abs'] is None for t in closed):
        raise ValueError('已平仓实盘记录缺少净盈亏，暂不显示不完整统计')
    profits = [_number(t['close_profit_abs']) for t in closed]
    wins, losses, draws = (sum(p > 0 for p in profits), sum(p < 0 for p in profits), sum(p == 0 for p in profits))
    gross_profit = math.fsum(p for p in profits if p > 0)
    gross_loss = -math.fsum(p for p in profits if p < 0)
    closed_profit = math.fsum(profits)
    partial = math.fsum(_number(t.get('realized_profit')) for t in unique.values() if t['is_open'])
    return {
        'scope': LIVE_STATISTICS_SCOPE, 'start_utc': start.isoformat(), 'sources': sources,
        'duplicates_removed': duplicates, 'closed_trade_count': len(closed),
        'winning_trades': wins, 'losing_trades': losses, 'draw_trades': draws,
        'long_trades': sum(not t['is_short'] for t in closed),
        'short_trades': sum(bool(t['is_short']) for t in closed),
        'winning_profit': gross_profit, 'losing_profit_abs': gross_loss,
        'profit_factor': gross_profit/gross_loss if gross_loss else None,
        'profit_factor_infinite': bool(gross_profit > 0 and gross_loss == 0),
        'winrate': wins/len(closed) if closed else None,
        'profit_closed_coin': closed_profit, 'open_realized_profit': partial,
        'realized_profit': closed_profit + partial,
        'open_entries': [(t['pair'], bool(t['is_short']), _date(t['open_date']).isoformat())
                         for t in unique.values() if t['is_open']],
    }


def live_profit_breakdown(stats: dict[str, Any], status: list[dict[str, Any]]) -> tuple[float, float, float]:
    """Add remaining-position PnL once; exclude API rows already closed in DB."""
    def milliseconds(value: str) -> int:
        opened = _date(value)
        return int(opened.replace(microsecond=0).timestamp()) * 1000 + opened.microsecond // 1000

    # Native SQLite dates retain microseconds; RPC open_date is formatted only
    # to seconds. Its open_timestamp preserves milliseconds, so use that common
    # precision without matching a closed trade to a later same-second entry.
    open_entries = {(pair, bool(short), milliseconds(opened))
                    for pair, short, opened in stats['open_entries']}
    floating = []
    for trade in status:
        stamp = trade.get('open_timestamp')
        opened = int(stamp) if stamp is not None else milliseconds(trade['open_date'])
        key = (trade['pair'], bool(trade['is_short']), opened)
        if key not in open_entries:
            continue
        # RPC profit_abs is the remaining position; total_profit_abs includes
        # the same partial-exit profits already present in the ledger.
        value = trade.get('profit_abs')
        if value is None:
            value = _number(trade.get('total_profit_abs')) - _number(trade.get('realized_profit'))
        floating.append(_number(value))
    realized = _number(stats['realized_profit'])
    position = math.fsum(floating)
    return realized, position, realized + position
