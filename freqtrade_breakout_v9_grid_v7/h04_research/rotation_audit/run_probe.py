"""Replay the short-rotation breadth probes, release window, or isolated wallet."""
import argparse
import logging
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path[:0] = [str(RESEARCH / 'ranking'), str(RESEARCH)]
from audit import audit
from mapped_minutes import MappedMinutes, prepare_cache
from prepare import PACKAGE, ROOT, STORE, digest, read_json, save_json
from replay_case import audit_december
from run import Arguments, CallbackGuard, DetailReplay, RunMode, indexed_trade_state, pinned_exchange, setup_optimize_configuration

WORK = STORE / 'rotation_audit'
FRESH = STORE / 'ranking' / 'december'
STUDY = read_json(HERE / 'study.json')
CASES = {'effective_60': 0.60, 'more_strict': 0.70, 'release_65': 0.65, 'standalone_65': 0.65}


class ReleaseWindowReplay(DetailReplay):
    def _time_generator(self, start_date, end_date):
        hours = iter(super()._time_generator(start_date, end_date))
        first = next(hours)
        if first != pd.Timestamp('2026-11-15', tz='UTC'):
            raise ValueError(f'Unexpected first tradable hour {first}')
        yield first
        yield from hours


def release_minutes():
    """Append the 72 verified December hours to the required frozen November slice."""
    out = WORK / 'post_minutes'
    if out.is_dir():
        return out
    historical = MappedMinutes(prepare_cache())
    extra = MappedMinutes(FRESH / 'minutes')
    start = int(pd.Timestamp('2026-11-12', tz='UTC').timestamp())
    cut = int(pd.Timestamp('2026-12-01', tz='UTC').timestamp())
    end = int(pd.Timestamp('2026-12-04', tz='UTC').timestamp())
    WORK.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=WORK) as directory:
        bundle = Path(directory) / 'minutes'
        bundle.mkdir()
        for pair in read_json(STORE / 'binance_contracts.json'):
            old_t, old_b = historical.arrays(pair)
            new_t, new_b = extra.arrays(pair)
            i, j = old_t.searchsorted([start, cut])
            k, m = new_t.searchsorted([cut, end])
            timestamps = np.concatenate([old_t[i:j], new_t[k:m]])
            np.testing.assert_array_equal(timestamps, np.arange(start, end, 60))
            stem = pair.replace('/', '_').replace(':', '_')
            (bundle / stem).mkdir()
            np.save(bundle / stem / 'time.npy', timestamps)
            np.save(bundle / stem / 'ohlcv.npy', np.concatenate([old_b[i:j], new_b[k:m]]))
        bundle.rename(out)
    return out


def replay(case):
    level = CASES[case]
    post = case == 'release_65'
    market = FRESH if post else STORE
    timerange = STUDY['release_test' if post else 'baseline']
    out = WORK / 'runs' / case
    market_hash = digest(market / ('manifest.json' if post else 'shared_inputs.json'))
    verify = audit_december if post else audit
    specification = dict(breadth=level, timerange=timerange, market_hash=market_hash,
                         study_hash=digest(HERE / 'study.json'), adapter_hash=digest(HERE / 'RotationAuditResearch.py'))
    engine_range = timerange
    if post:
        # Freqtrade's first tradable hour is start_date + timeframe. Feed the
        # prior closed bar so the release date's 00:00 signals can execute.
        start, end = (pd.to_datetime(t, format='%Y%m%d', utc=True) for t in timerange.split('-'))
        engine_range = f'{int(start.timestamp()) - 3600}-{int(end.timestamp())}'
        specification['native_timerange'] = engine_range
    strategy_name = 'RotationAuditResearch'
    if case == 'effective_60':
        strategy_name = 'EffectiveBreadthResearch'
        specification['short_target_override'] = digest(HERE / 'EffectiveBreadthResearch.py')
        specification['breadth_check'] = digest(HERE / 'breadth_check.json')
    if case == 'standalone_65':
        strategy_name = 'RotationStandaloneResearch'
        specification['standalone_adapter'] = digest(HERE / 'RotationStandaloneResearch.py')
    if (out / 'summary.json').exists():
        summary = read_json(out / 'summary.json')
        if summary['specification'] != specification:
            raise ValueError('Saved research case used another specification')
        return verify(out)['full']
    cache = release_minutes() if post else prepare_cache()
    cfg = read_json(PACKAGE / 'frozen_backtest_reference.json')
    cfg.update(strategy=strategy_name, strategy_path=str(HERE), user_data_dir=str(ROOT / 'user_data'),
               datadir=str(market / 'data'), research_output=str(out), research_rotation_audit_path=str(out / 'rotation.jsonl'),
               timerange=engine_range, export='none', dry_run=True, h04_minute_cache=str(cache), audit_breadth=level)
    if post:
        cfg['h04_features'] = str(FRESH / 'features')
    cfg.pop('api_server', None)
    out.mkdir(parents=True, exist_ok=False)
    config_file = out / 'config.json'
    save_json(config_file, cfg)
    args = Arguments(['backtesting', '-c', str(config_file), '--datadir', cfg['datadir'],
                      '--cache', 'none', '--no-color']).get_parsed_arg()
    runtime = setup_optimize_configuration(args, RunMode.BACKTEST)
    logging.getLogger().addHandler(CallbackGuard(logging.WARNING))
    engine_class = ReleaseWindowReplay if post else DetailReplay
    engine = engine_class(runtime, exchange=pinned_exchange(runtime))
    try:
        if set(engine.pairlists.whitelist) != set(cfg['exchange']['pair_whitelist']):
            raise ValueError('Native and frozen whitelists differ')
        data, period = engine.load_bt_data()
        strategy = engine.strategylist[0]
        with indexed_trade_state():
            engine.backtest_one_strategy(strategy, data, period)
        result = engine.all_bt_content[cfg['strategy']]
        trades = result['results']
        if case == 'standalone_65' and not trades.enter_tag.str.startswith('quality_rotation').all():
            raise ValueError('Another sleeve traded in the isolated account')
        balance = float(result['final_balance'])
        if strategy.rotation.p.breadth != level or not np.isclose(balance, 3000 + trades.profit_abs.sum(), rtol=1e-9, atol=.02):
            raise ValueError('Rotation setting or final ledger differs from the specification')
        trades.to_parquet(out / 'trades.parquet', index=False)
        save_json(out / 'summary.json', dict(specification=specification, initial=3000., final=balance,
                  timerange=timerange, trades_sha256=digest(out / 'trades.parquet'), trades=len(trades)))
    finally:
        engine.cleanup()
    return verify(out)['full']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=CASES)
    print(replay(parser.parse_args().case), flush=True)
