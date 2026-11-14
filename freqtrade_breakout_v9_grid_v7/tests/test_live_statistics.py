from pathlib import Path
import shutil
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from freqtrade_gui import TradingConsole, build_parser
from gui_runtime import MODE_LIVE, MODE_DRY
from live_statistics import read_live_statistics, live_profit_breakdown


class LiveStatisticsTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def ledger(self, name, rows, orders=()):
        path = self.root / name
        with sqlite3.connect(path) as db:
            db.execute('CREATE TABLE trades (id INTEGER, exchange TEXT, pair TEXT, is_short INTEGER, '
                       'open_date TEXT, close_date TEXT, is_open INTEGER, close_profit_abs REAL, realized_profit REAL)')
            for ident, opened, profit, realized in rows:
                db.execute('INSERT INTO trades VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
                    (ident, 'binance', 'DOGE/USDT:USDT', 1, opened,
                     '2026-09-15 02:00:00' if profit is not None else None,
                     int(profit is None), profit, realized))
            db.execute('CREATE TABLE orders (id INTEGER, ft_trade_id INTEGER, order_id TEXT, '
                       'ft_order_side TEXT, filled REAL)')
            db.executemany('INSERT INTO orders VALUES (?, ?, ?, ?, ?)', orders)
        return path

    def test_month_boundary_and_aggregate_pf_are_in_usdt(self):
        old = self.ledger('old.live.sqlite', [
            (1, '2026-07-31 14:59:59', 1000., 1000.),
            (2, '2026-07-31 15:00:00', 20., 20.),
            (3, '2026-08-12 00:00:00', -5., -5.)])
        new = self.ledger('new.live.sqlite', [
            (1, '2026-09-01 00:00:00', -15., -15.),
            (2, '2026-09-02 00:00:00', 0., 0.)])
        before = {p: p.read_bytes() for p in [old, new]}
        s = read_live_statistics((old, new))
        self.assertEqual((s['closed_trade_count'], s['winning_trades'], s['losing_trades'], s['draw_trades']), (4, 1, 2, 1))
        self.assertEqual(s['profit_factor'], 1.)
        self.assertEqual(s['winrate'], .25)
        self.assertEqual(s['realized_profit'], 0.)
        self.assertEqual({p: p.read_bytes() for p in [old, new]}, before)

    def test_partial_profit_is_counted_once_and_open_trade_is_not_a_win(self):
        p = self.ledger('live.sqlite', [
            (1, '2026-08-01 00:00:00', 10., 10.),
            (2, '2026-09-14 15:00:00', None, 3.)])
        s = read_live_statistics((p,))
        status = [{'pair': 'DOGE/USDT:USDT', 'is_short': True,
                   'open_date': '2026-09-14 15:00:00+00:00',
                   'profit_abs': -1., 'total_profit_abs': 2., 'realized_profit': 3.}]
        self.assertEqual(s['closed_trade_count'], 1)
        self.assertEqual(s['winning_trades'], 1)
        self.assertEqual(live_profit_breakdown(s, status), (13., -1., 12.))
        del status[0]['profit_abs']
        self.assertEqual(live_profit_breakdown(s, status), (13., -1., 12.))

    def test_stale_api_closed_position_is_not_counted_twice(self):
        p = self.ledger('live.sqlite', [(1, '2026-09-14 15:00:00', 10., 10.)])
        s = read_live_statistics((p,))
        status = [{'pair': 'DOGE/USDT:USDT', 'is_short': True,
                   'open_date': '2026-09-14 15:00:00+00:00', 'profit_abs': 10.}]
        self.assertEqual(live_profit_breakdown(s, status), (10., 0., 10.))

    def test_native_rpc_millisecond_timestamp_matches_microsecond_ledger(self):
        p = self.ledger('live.sqlite', [
            (1, '2026-08-01 00:00:00', 10., 10.),
            (2, '2026-09-14 15:00:00.123456', None, 3.)])
        s = read_live_statistics((p,))
        from datetime import datetime, timezone
        second = int(datetime(2026, 9, 14, 15, tzinfo=timezone.utc).timestamp()) * 1000
        status = [{'pair': 'DOGE/USDT:USDT', 'is_short': True,
                   'open_date': '2026-09-14 15:00:00', 'open_timestamp': second + 123,
                   'profit_abs': -1., 'total_profit_abs': 2., 'realized_profit': 3.}]
        self.assertEqual(live_profit_breakdown(s, status), (13., -1., 12.))

    def test_same_second_reentry_does_not_count_stale_closed_api_row(self):
        p = self.ledger('live.sqlite', [
            (1, '2026-09-14 15:00:00.123456', 10., 10.),
            (2, '2026-09-14 15:00:00.789123', None, 0.)])
        s = read_live_statistics((p,))
        from datetime import datetime, timezone
        second = int(datetime(2026, 9, 14, 15, tzinfo=timezone.utc).timestamp()) * 1000
        stale = dict(pair='DOGE/USDT:USDT', is_short=True, open_date='2026-09-14 15:00:00',
                     open_timestamp=second+123, profit_abs=10.)
        fresh = dict(stale, open_timestamp=second+789, profit_abs=-2.)
        self.assertEqual(live_profit_breakdown(s, [stale, fresh]), (10., -2., 8.))

    def test_same_path_and_copied_trade_are_deduplicated_but_ids_are_local(self):
        old = self.ledger('old.sqlite', [(1, '2026-08-01 00:00:00', 10., 10.)])
        copied = self.root / 'copied.sqlite'; shutil.copy2(old, copied)
        new = self.ledger('new.sqlite', [(1, '2026-09-01 00:00:00', -4., -4.)])
        s = read_live_statistics((old, old, copied, new))
        self.assertEqual(s['closed_trade_count'], 2)
        self.assertEqual(s['realized_profit'], 6.)
        self.assertEqual(s['duplicates_removed'], 1)

    def test_exchange_entry_order_identifies_migrated_trade(self):
        old = self.ledger('old.sqlite', [(1, '2026-08-01 00:00:00', None, 2.)],
                          [(1, 1, 'exchange-123', 'sell', 100.)])
        new = self.ledger('new.sqlite', [(7, '2026-08-01 00:00:00.123', 10., 10.)],
                          [(1, 7, 'exchange-123', 'sell', 100.)])
        s = read_live_statistics((old, new))
        self.assertEqual(s['closed_trade_count'], 1)
        self.assertEqual(s['realized_profit'], 10.)
        self.assertEqual(s['open_realized_profit'], 0.)

    def test_conflicting_completed_copies_fail_instead_of_inflating_profit(self):
        old = self.ledger('old.sqlite', [(1, '2026-08-01 00:00:00', 10., 10.)])
        new = self.ledger('new.sqlite', [(1, '2026-08-01 00:00:00', 12., 12.)])
        with self.assertRaisesRegex(ValueError, '重复实盘记录'):
            read_live_statistics((old, new))

    def test_zero_trades_zero_losses_and_breakeven(self):
        missing = self.root / 'missing.sqlite'
        empty = read_live_statistics((missing,))
        self.assertIsNone(empty['winrate']); self.assertIsNone(empty['profit_factor'])
        self.assertFalse(missing.exists())
        winning = self.ledger('wins.sqlite', [(1, '2026-08-01 00:00:00', 4., 4.)])
        self.assertTrue(read_live_statistics((winning,))['profit_factor_infinite'])
        losing = self.ledger('loss.sqlite', [(1, '2026-08-01 00:00:00', -4., -4.)])
        self.assertEqual(read_live_statistics((losing,))['profit_factor'], 0.)
        draw = self.ledger('draw.sqlite', [(1, '2026-08-01 00:00:00', 0., 0.)])
        d = read_live_statistics((draw,))
        self.assertEqual(d['draw_trades'], 1); self.assertEqual(d['winrate'], 0.)
        self.assertIsNone(d['profit_factor']); self.assertFalse(d['profit_factor_infinite'])

    def console(self, mode):
        console = object.__new__(TradingConsole)
        class Var:
            def __init__(self, value=''): self.value = value
            def set(self, value): self.value = value
            def get(self): return self.value
        console.mode = Var(mode)
        for name in ['equity_var', 'available_var', 'session_pnl_var', 'pnl_hint',
                     'position_count_var', 'position_status_var', 'closed_count_var',
                     'closed_hint', 'quality_var', 'quality_hint']:
            setattr(console, name, Var())
        console.metric_cards = [SimpleNamespace(value_label=Mock()) for _ in range(6)]
        console._selected_max_open_trades = lambda: 2
        console._render_positions = Mock(); console._log = Mock()
        return console

    def test_live_api_snapshot_uses_combined_stats_not_current_api_pf(self):
        p = self.ledger('all.sqlite', [(1, '2026-08-01 00:00:00', 20., 20.),
                                     (2, '2026-09-01 00:00:00', -5., -5.)])
        stats = read_live_statistics((p,)); console = self.console(MODE_LIVE)
        console._apply_api_snapshot({'balance': {'total': 100., 'currencies': []}, 'status': [],
            'profit': {'profit_factor': 99., 'winrate': 1., 'closed_trade_count': 1, 'profit_all_coin': -5.},
            'live_statistics': stats}, reset_baseline=False)
        self.assertEqual(console.quality_var.get(), 'PF 4.000')
        self.assertEqual(console.quality_hint.get(), '胜率 50.00%')
        self.assertEqual(console.closed_count_var.get(), '2')
        self.assertEqual(console.session_pnl_var.get(), '+15.00 U')

    def test_dry_run_does_not_inherit_live_history(self):
        console = self.console(MODE_DRY)
        with patch('freqtrade_gui.read_live_statistics', side_effect=AssertionError('LIVE read')):
            console._apply_api_snapshot({'balance': {'total': 203., 'currencies': []}, 'status': [],
                'profit': {'profit_factor': 2., 'winrate': .5, 'closed_trade_count': 2,
                           'profit_closed_coin': 3., 'profit_all_coin': 3.}}, reset_baseline=False)
        self.assertEqual(console.quality_var.get(), 'PF 2.000')
        self.assertEqual(console.session_pnl_var.get(), '+3.00 U')
        self.assertEqual(console.closed_hint.get(), '当前模拟账本')

    def test_initial_live_mode_does_not_request_engine_start(self):
        args = build_parser().parse_args(['--mode', 'LIVE'])
        self.assertEqual(args.mode, MODE_LIVE)
        self.assertFalse(hasattr(args, 'start'))


if __name__ == '__main__':
    unittest.main()
