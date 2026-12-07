"""Create the strictly lagged quiet calendar from the independent primary account."""
import pandas as pd

from quiet import QuietClock, event_tape
from wallet import PROJECT, RESULTS, WORK, digest, read_json


def make_clock():
    receipt = read_json(RESULTS / 'primary_5bp_20261201.json')
    file = PROJECT / receipt['directory'] / 'trades.parquet'
    if not file.exists():
        file = RESULTS / 'wallets/primary_shadow/trades.parquet'
    if digest(file) != receipt['trades_sha256']:
        raise ValueError('Changed primary trade ledger')
    df = pd.read_parquet(file)
    if df.enter_tag.str.startswith('recovery_').any() or df.is_open.any():
        raise ValueError('Invalid three-sleeve shadow')
    events = event_tape(df)
    clock = QuietClock(events)
    grid = pd.date_range('2024-01-01', '2026-12-01', freq='15min', inclusive='left', tz='UTC')
    path = WORK / 'quiet_5bp.parquet'
    path.parent.mkdir(exist_ok=True, parents=True)
    events.to_parquet(path)
    print(len(df), 'primary trades;', clock.allowed(grid.as_unit('s').asi8).mean(), 'eligible fraction')


if __name__ == '__main__':
    make_clock()
