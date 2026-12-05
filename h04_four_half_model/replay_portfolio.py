"""Replay the frozen half-model four-strategy wallet from verified historical market files."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
from tempfile import mkdtemp
from unittest.mock import patch

from verify import ROOT, read, sha256, verify_files


def replay(market_store, execution, end_date):
    import pandas as pd

    index = read(ROOT / 'results/comparison.json')
    start = pd.Timestamp(index['start_utc'])
    published_end = pd.Timestamp(index['end_exclusive_utc'])
    end = pd.to_datetime(end_date, utc=True) if end_date else published_end
    if not start < end <= published_end:
        raise ValueError('The requested end must be inside the archived three-year period')
    market_store = market_store.resolve()
    manifest_path = ROOT / 'inputs/shared_inputs.json'
    manifest = read(manifest_path)
    verify_files(market_store, manifest['files'])
    verify_files(market_store, {'shared_inputs.json': sha256(manifest_path)})
    verify_files(ROOT / 'inputs', {'binance_contracts.json': manifest['contracts']})

    # Bind paths before importing the frozen modules, which derive their constants at import.
    research = ROOT / 'h04_research'
    sys.path[:0] = [str(research / 'short_v4'), str(research)]
    import prepare
    prepare.STORE = market_store
    import entry_wallet as native
    import mapped_minutes
    import risk_wallet
    import run as native_engine
    import shared_final

    local = ROOT / 'local_runs'
    local.mkdir(exist_ok=True)
    external_maps = market_store / 'ranking/minutes' / sha256(manifest_path)
    if not external_maps.is_dir():
        mapped_minutes.WORK = local / 'mapped'
    cache = mapped_minutes.prepare_cache()
    # The exchange snapshot ships with this package. Prices and features come from the market store.
    native_engine.STORE = ROOT / 'inputs'
    cfg = read(ROOT / 'config/backtest.json')
    cfg.update(datadir=str(market_store / 'data'), strategy_path=str(research / 'short_v4'),
               user_data_dir=str(ROOT / 'user_data'), h04_minute_cache=str(cache))
    if risk_wallet.seal() != read(risk_wallet.FINAL)['risk_engine']:
        raise ValueError('Frozen strategy, model, or risk code differs from the selected release')

    work = Path(mkdtemp(prefix=execution + '_', dir=local))
    with ExitStack() as stack:
        stack.enter_context(patch.object(native, 'setup', return_value=(cfg, None, start, end)))
        stack.enter_context(patch.object(native, 'CACHE', work))
        if execution == 'original':
            receipt = work / 'receipt.json'
            stack.enter_context(patch.object(risk_wallet, 'path', return_value=receipt))
            risk_wallet.run('evaluation', 'four', risk_wallet.HALF, 0)
        else:
            receipt = work / 'shared/half_model_5bp.json'
            stack.enter_context(patch.object(shared_final, 'RESULTS', work))
            shared_final.run()
    result = read(receipt)
    generated = ROOT / result['directory']
    if end == published_end:
        reference = index['wallets'][execution]['half_model']
        for file in ('trades.parquet', 'hourly_equity.parquet'):
            expected = ROOT / reference['directory'] / file
            if sha256(generated / file) != sha256(expected):
                pd.testing.assert_frame_equal(pd.read_parquet(generated / file), pd.read_parquet(expected),
                                              rtol=1e-10, atol=1e-8)
        print('Full-period fills and equity match the published wallet.')
    print(f"Receipt: {receipt}\nClosed trades: {result['full']['trades']:,}\nFinal equity: {result['full']['end_equity']:,.2f} USDT")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--market-store', required=True, type=Path, help='Directory containing data/futures, features and shared_inputs.json')
    parser.add_argument('--execution', choices=('original', 'limited'), default='original')
    parser.add_argument('--end', help='Optional exclusive UTC end for a shorter diagnostic replay')
    args = parser.parse_args()
    replay(args.market_store, args.execution, args.end)
