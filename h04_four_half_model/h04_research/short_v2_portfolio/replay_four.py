"""Replay a fully funded H04 portfolio with only the short leg replaced."""
import argparse
import logging
from pathlib import Path
import sys
from tempfile import mkdtemp

import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path[:0] = [str(RESEARCH / 'ranking'), str(RESEARCH)]
from mapped_minutes import prepare_cache
from prepare import PACKAGE, ROOT, STORE, digest, read_json, save_json
from run import Arguments, CallbackGuard, DetailReplay, RunMode, indexed_trade_state, pinned_exchange, setup_optimize_configuration

WORK = STORE / 'short_v2_portfolio'
RESULTS = HERE / 'results'
CONTROL = STORE / 'ranking' / 'runs' / 'original_four_v2_comparison'
ORIGINAL = STORE / 'runs' / 'baseline'
PERIOD = '20231201-20261201'


def inputs():
    lock = read_json(RESEARCH / 'short_v2' / 'results' / 'validation_lock.json')
    files = dict(model='weakness_short_model.json', choice='weakness_short_v2_rule.json',
                 source='WeaknessRetestShort.py', v1_source='ConfirmedWeaknessShort.py')
    for key, name in files.items():
        if digest(ROOT / 'user_data' / 'strategies' / name) != lock[key]:
            raise ValueError('Frozen V2 dependency changed: ' + name)
    frozen = read_json(RESEARCH / 'results' / 'baseline.json')['snapshot']
    if (digest(STORE / 'shared_inputs.json') != frozen['shared_inputs']
            or digest(PACKAGE / 'frozen_backtest_reference.json') != frozen['economic_profile']):
        raise ValueError('Portfolio data or economic configuration changed')
    return dict(short_model=lock['model'], short_rule=lock['choice'], short_code=lock['source'], short_parent=lock['v1_source'],
                shared_inputs=frozen['shared_inputs'], economics=frozen['economic_profile'],
                integration=digest(HERE / 'H04ShortV2Portfolio.py'), engine=digest(RESEARCH / 'run.py'),
                parent=digest(RESEARCH / 'replay.py'), cache_adapter=digest(RESEARCH / 'ranking' / 'H04RankingResearch.py'))


def replay(period, label):
    if not label.isidentifier():
        raise ValueError('Expected a plain run name')
    signatures = inputs()
    receipt = RESULTS / (label + '.json')
    if receipt.exists():
        old = read_json(receipt)
        if (old['signatures'] == signatures and old['timerange'] == period
                and digest(ROOT / old['directory'] / 'trades.parquet') == old['trades_sha256']):
            return old
        raise ValueError('Named receipt belongs to a different specification')
    WORK.mkdir(parents=True, exist_ok=True)
    out = Path(mkdtemp(prefix=label + '_', dir=WORK))
    cache = prepare_cache()
    cfg = read_json(PACKAGE / 'frozen_backtest_reference.json')
    cfg.update(strategy='H04ShortV2Portfolio', strategy_path=str(HERE), user_data_dir=str(ROOT / 'user_data'),
               datadir=str(STORE / 'data'), research_output=str(out), research_rotation_audit_path=str(out / 'rotation.jsonl'),
               timerange=period, dry_run=True, export='none', h04_minute_cache=str(cache))
    cfg.pop('api_server', None)
    p = out / 'config.json'
    save_json(p, cfg)
    cli = Arguments(['backtesting', '-c', str(p), '--datadir', cfg['datadir'], '--cache', 'none', '--no-color']).get_parsed_arg()
    runtime = setup_optimize_configuration(cli, RunMode.BACKTEST)
    guard = CallbackGuard(logging.WARNING)
    logging.getLogger().addHandler(guard)
    engine = DetailReplay(runtime, exchange=pinned_exchange(runtime))
    try:
        if engine.pairlists.whitelist != cfg['exchange']['pair_whitelist']:
            raise ValueError('Native whitelist or tie order changed')
        data, span = engine.load_bt_data()
        with indexed_trade_state():
            engine.backtest_one_strategy(engine.strategylist[0], data, span)
        result = engine.all_bt_content[cfg['strategy']]
        trades = result['results']
        tags = trades.enter_tag
        if tags.str.startswith('quality_rotation').any() or not tags.str.startswith('cs1|').any():
            raise ValueError('Wrong active short sleeve')
        balance = float(result['final_balance'])
        if not np.isclose(balance, 3000 + trades.profit_abs.sum(), atol=.02, rtol=1e-9):
            raise ValueError('Native settlement differs from summed trades')
        trades.to_parquet(out / 'trades.parquet', index=False)
        result['wallet_summary'].to_parquet(out / 'wallet.parquet', index=False)
        record = dict(initial=3000., final=balance, timerange=period, trades=len(trades),
                      trades_sha256=digest(out / 'trades.parquet'), signatures=signatures,
                      directory=out.relative_to(ROOT).as_posix())
        save_json(out / 'summary.json', record)
        save_json(receipt, record)
        print(record, flush=True)
        return record
    finally:
        engine.cleanup()
        logging.getLogger().removeHandler(guard)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--period', default=PERIOD)
    parser.add_argument('--name', default='four_with_v2')
    args = parser.parse_args()
    replay(args.period, args.name)
