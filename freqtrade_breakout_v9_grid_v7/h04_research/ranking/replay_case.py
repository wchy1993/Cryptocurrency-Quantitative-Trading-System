"""Run the pinned 1m engine for an isolated H04 account or its original portfolio."""

import argparse
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mapped_minutes import WORK, prepare_cache
from prepare import PACKAGE, ROOT, STORE, digest, read_json, save_json
from run import (
    Arguments,
    CallbackGuard,
    DetailReplay,
    RunMode,
    indexed_trade_state,
    pinned_exchange,
    setup_optimize_configuration,
)
from audit import audit


def audit_december(out):
    """Independently settle every actual fill in the short flat-start window."""
    native = read_json(out / 'summary.json')
    trades = pd.read_parquet(out / 'trades.parquet')
    if digest(out / 'trades.parquet') != native['trades_sha256']:
        raise ValueError('Fresh trade ledger hash mismatch')
    if not (trades.fee_open.eq(0.0008).all() and trades.fee_close.eq(0.0008).all()):
        raise ValueError('Unexpected fee in the December replay')
    if not np.isclose(native['initial'] + trades.profit_abs.sum(), native['final'], rtol=1e-9, atol=0.02):
        raise ValueError('December trade ledger differs from the final wallet')
    for t in trades.itertuples():
        cash = t.funding_fees
        for order in t.orders:
            sign = 1 if order['ft_order_side'] == 'buy' else -1
            fee = t.fee_open if order['ft_is_entry'] else t.fee_close
            cash += (-sign - fee) * order['amount'] * order['safe_price']
        if not np.isclose(cash, t.profit_abs, rtol=1e-8, atol=0.012):
            raise ValueError('Fresh fill costs differ from native PnL')
    wins = int(trades.profit_abs.gt(0).sum())
    report = dict(
        full=dict(
            initial_equity=native['initial'],
            end_equity=native['final'],
            trades=len(trades),
            wins=wins,
            win_rate_pct=100 * wins / len(trades) if len(trades) else None,
            return_pct=100 * (native['final'] / native['initial'] - 1),
        )
    )
    save_json(out / 'audit.json', report)
    return report


def replay(name, mode, weights=None, timerange='20231201-20261201', fresh=False):
    if not name.isidentifier() or mode not in ('solo', 'four'):
        raise ValueError('Invalid replay name or mode')
    data_root = STORE
    strategy_name = 'H04RankingResearch'
    checker = audit
    if fresh:
        if timerange != '20261201-20261204':
            raise ValueError('December input snapshot covers the three complete held-back days')
        data_root = WORK / 'december'
        cache = data_root / 'minutes'
        input_hash = digest(data_root / 'manifest.json')
        strategy_name = 'H04FreshRankingResearch'
        checker = audit_december
    else:
        cache = prepare_cache()
        input_hash = digest(STORE / 'shared_inputs.json')
    out = WORK / 'runs' / name
    model_hash = digest(weights) if weights else None
    if (out / 'summary.json').exists():
        previous = read_json(out / 'summary.json')
        if (previous['mode'], previous['model_sha256'], previous['timerange'], previous['shared_inputs']) != (
            mode,
            model_hash,
            timerange,
            input_hash,
        ):
            raise ValueError('Existing result has a different specification')
        if digest(out / 'trades.parquet') != previous['trades_sha256']:
            raise ValueError('Trade ledger hash mismatch')
        hashes = {
            'economic_profile': PACKAGE / 'frozen_backtest_reference.json',
            'native_runner_sha256': HERE.parent / 'run.py',
            'historical_adapter_sha256': HERE.parent / 'replay.py',
            'adapter_sha256': HERE / 'H04RankingResearch.py',
        }
        if any(previous[key] != digest(path) for key, path in hashes.items()):
            raise ValueError('Existing result used another engine or economic configuration')
        return checker(out)
    out.mkdir(parents=True, exist_ok=False)
    cfg = read_json(PACKAGE / 'frozen_backtest_reference.json')
    cfg.update(
        strategy=strategy_name,
        strategy_path=str(HERE),
        user_data_dir=str(ROOT / 'user_data'),
        datadir=str(data_root / 'data'),
        research_output=str(out),
        research_rotation_audit_path=str(out / 'rotation.jsonl'),
        timerange=timerange,
        export='none',
        dry_run=True,
        h04_minute_cache=str(cache),
    )
    if mode == 'solo':
        cfg.update(comparison_mode='cs08_solo_parity', refinement_scope='solo')
    if weights:
        cfg['h04_rank_path'] = str(weights.resolve(strict=True))
    if fresh:
        cfg['h04_features'] = str(data_root / 'features')
    cfg.pop('api_server', None)
    config_file = out / 'config.json'
    save_json(config_file, cfg)
    args = Arguments(
        ['backtesting', '-c', str(config_file), '--datadir', cfg['datadir'], '--cache', 'none', '--no-color']
    ).get_parsed_arg()
    cfg = setup_optimize_configuration(args, RunMode.BACKTEST)
    logging.getLogger().addHandler(CallbackGuard(logging.WARNING))
    engine = DetailReplay(cfg, exchange=pinned_exchange(cfg))
    try:
        if set(engine.pairlists.whitelist) != set(cfg['exchange']['pair_whitelist']):
            raise ValueError('Native whitelist differs from the frozen universe')
        data, period = engine.load_bt_data()
        strategy = engine.strategylist[0]
        with indexed_trade_state():
            engine.backtest_one_strategy(strategy, data, period)
        result = engine.all_bt_content[strategy_name]
        trades = result['results']
        if mode == 'solo' and not trades.enter_tag.astype('string').str.startswith('bo_').fillna(False).all():
            raise ValueError('Non-H04 trade in the standalone account')
        balance = float(result['final_balance'])
        if not np.isclose(balance, 3000 + trades.profit_abs.sum(), rtol=1e-9, atol=0.02):
            raise ValueError('Trade ledger differs from the native final wallet')
        trades.to_parquet(out / 'trades.parquet', index=False)
        result['wallet_summary'].to_parquet(out / 'wallet.parquet', index=False)
        if strategy.ranking:
            strategy.ranking.save_log(out)
        save_json(
            out / 'summary.json',
            dict(
                name=name,
                mode=mode,
                timerange=timerange,
                initial=3000.0,
                final=balance,
                model_sha256=model_hash,
                trades_sha256=digest(out / 'trades.parquet'),
                shared_inputs=input_hash,
                economic_profile=digest(PACKAGE / 'frozen_backtest_reference.json'),
                native_runner_sha256=digest(HERE.parent / 'run.py'),
                historical_adapter_sha256=digest(HERE.parent / 'replay.py'),
                adapter_sha256=digest(HERE / 'H04RankingResearch.py'),
                trades=len(trades),
            ),
        )
    finally:
        engine.cleanup()
    return checker(out)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('name')
    cli.add_argument('mode', choices=('solo', 'four'))
    cli.add_argument('--weights', type=Path)
    cli.add_argument('--timerange', default='20231201-20261201')
    cli.add_argument('--fresh', action='store_true')
    opt = cli.parse_args()
    print(replay(opt.name, opt.mode, opt.weights, opt.timerange, opt.fresh)['full'], flush=True)
