"""Start a named native replay once, or verify and reuse its complete result."""
import argparse
from pathlib import Path

from prepare import STORE, digest, read_json


def backtest(name, timerange, model):
    if not name.isidentifier():
        raise ValueError('Run names must be identifiers')
    out = STORE/'runs'/name
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        if not (out/'summary.json').is_file():
            raise ValueError(f'Active or incomplete run in {out}. Preserve this attempt and use a fresh name.')
        previous = read_json(out/'summary.json')
        if (previous['timerange'] != timerange or previous['model_sha256'] != (digest(model) if model else None)
                or previous['trades_sha256'] != digest(out/'trades.parquet')
                or previous['inputs_sha256'] != digest(STORE/'inputs.json')
                or previous['market_sha256'] != digest(STORE/'binance_contracts.json')
                or previous['runner_sha256'] != digest(Path(__file__).with_name('run.py'))
                or previous['strategy_sha256'] != digest(Path(__file__).with_name('replay.py'))):
            raise ValueError(f'Run name {name!r} belongs to different inputs')
        print(f'Verified existing result in {out}')
        return
    from run import run
    run(name,timerange,model)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('timerange')
    parser.add_argument('--model',type=Path)
    opts = parser.parse_args()
    backtest(opts.name, opts.timerange, opts.model)
