"""Check the published package and, optionally, recalculate the six wallet comparisons."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_files(root, expected):
    for name, checksum in expected.items():
        path = root / name
        if not path.is_file() or sha256(path) != checksum:
            raise ValueError(f'Missing file or SHA-256 mismatch: {path}')
    return len(expected)


def verify_wallets():
    import pandas as pd

    index = read(ROOT / 'results/comparison.json')
    for mode, books in index['wallets'].items():
        fee = index['fees_and_volume'][mode]['cost_per_side']
        for name, item in books.items():
            folder = ROOT / item['directory']
            verify_files(folder, {'trades.parquet': item['trades_sha256'],
                                  'hourly_equity.parquet': item['hourly_equity_sha256']})
            ledger = pd.read_parquet(folder / 'trades.parquet')
            curve = pd.read_parquet(folder / 'hourly_equity.parquet')['equity']
            full = item['full']
            pnl = ledger.profit_abs
            start = pd.Timestamp(index['start_utc'])
            end = pd.Timestamp(index['end_exclusive_utc'])
            hours = pd.date_range(start, end, freq='h')
            if (not curve.index.equals(hours) or curve.isna().any() or ledger.is_open.any()
                    or not ledger.fee_open.eq(fee).all() or not ledger.fee_close.eq(fee).all()):
                raise ValueError(f'Unexpected timestamps, position state or fees: {mode}/{name}')
            checks = [(curve.iloc[0], index['initial_usdt']),
                      (curve.iloc[-1], full['end_equity']),
                      (pnl.sum() + index['initial_usdt'], full['end_equity']),
                      (100 * (curve.iloc[-1] / curve.iloc[0] - 1), full['return_pct']),
                      (100 * (1 - curve / curve.cummax()).max(), full['hourly_drawdown_pct']),
                      (100 * pnl.gt(0).mean(), full['win_rate_pct']),
                      (len(ledger), full['trades']), (pnl.gt(0).sum(), full['wins']),
                      (100 * (curve.iloc[-1] / curve.at[end - pd.DateOffset(years=1)] - 1),
                       item['last_year']['return_pct'])]
            if not all(math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-6) for actual, expected in checks):
                raise ValueError(f'Wallet metrics disagree with fills or equity: {mode}/{name}')
            print(f'{mode}/{name}: {len(ledger):,} trades, {curve.iloc[-1]:,.2f} USDT')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ledgers', action='store_true', help='Reconcile the six trade ledgers and hourly curves')
    args = parser.parse_args()
    count = verify_files(ROOT, read(ROOT / 'SHA256SUMS.json'))
    print(f'{count} published files verified')
    if args.ledgers:
        verify_wallets()
