"""Fund a fresh native account for the specified period and matching assumptions."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'short_v4'))
import entry_wallet as native
from locations import PROJECT, read_json, digest
from shared_stress import SharedCapacity
from audit import sleeve

RESULTS = HERE / 'results'
WORK = PROJECT / 'research/h04_deep/recovery_complement'
START = '2024-01-01'
END = '2026-12-01'


def run(version, bps, end=END, quiet=False):
    cfg, _, _, _ = native.setup('evaluation', 'four', 'quality', bps)
    selected = {'old': 'RecoveryOnly', 'primary': 'PrimaryThree', 'new': 'ComplementOnly'}[version]
    cfg.update(strategy=selected, strategy_path=str(HERE))
    a, b = pd.to_datetime([START, end], utc=True)
    key = RESULTS / f"{version}_{bps}bp_{b:%Y%m%d}{'_quiet' if quiet else ''}.json"
    files = [Path(__file__), HERE / (selected + '.py'), HERE / 'RecoveryOnly.py', HERE / 'quiet.py']
    if version == 'new':
        files += [HERE / p for p in ('signals.py', 'selection.json')]
        cfg['complement_selection'] = str(HERE / 'selection.json')
    if quiet:
        cfg['recovery_quiet_hours'] = str(WORK / f'quiet_{bps}bp.parquet')
        files += [Path(cfg['recovery_quiet_hours'])]
    signature = {path.name: digest(path) for path in files}
    signature.update(start=START, end=end, bps=bps, mode=version, quiet=quiet)
    group = lambda tag: 'Short rotation' if str(tag).startswith('cs1|') else sleeve(tag)
    if key.is_file():
        receipt = read_json(key)
        if receipt['engine'] == signature and digest(PROJECT / receipt['directory'] / 'trades.parquet') == receipt['trades_sha256']:
            return receipt
        raise ValueError(f'Inputs changed since {key.name}')
    with patch.multiple(native, setup=lambda *args:(cfg, None, a, b), receipt=lambda *args:key,
                        CACHE=WORK, signature=lambda:signature, CapacityReplay=SharedCapacity, sleeve=group):
        native.run('evaluation', 'four', 'v2' if version != 'primary' else 'quality', bps)
    rec = read_json(key)
    df = pd.read_parquet(PROJECT / rec['directory'] / 'trades.parquet')
    recovery = df.enter_tag.str.startswith('recovery_')
    if len(df) == 0 or (recovery.any() if version == 'primary' else not recovery.all()):
        raise ValueError('Unexpected strategy isolation')
    return rec


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('version', choices=('old', 'new', 'primary'))
    parser.add_argument('bps', type=int, choices=(0, 5))
    parser.add_argument('--end', default=END)
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args()
    run(args.version, args.bps, args.end, args.quiet)
