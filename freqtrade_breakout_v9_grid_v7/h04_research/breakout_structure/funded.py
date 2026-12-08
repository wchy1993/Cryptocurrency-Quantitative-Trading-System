"""Run original and structural policies through the same released H04 minute wallet."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import pandas as pd

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path.insert(0, str(RESEARCH / 'short_v4'))
import entry_wallet as native
from shared_stress import SharedCapacity
from locations import PROJECT, digest, read_json, save_json

RESULTS = HERE / 'results'
STORE = PROJECT / 'research/h04_deep'
WORK = STORE / 'breakout_structure'
RULES = read_json(HERE / 'protocol.json')
CASES = {
    'dev': ('2024-01-01', '2026-01-01', 5),
    'full': ('2024-01-01', '2026-12-01', 5),
    'reset': ('2026-01-01', '2026-12-01', 5),
    'cost10': ('2024-01-01', '2026-12-01', 10),
    'published': ('2024-01-01', '2026-12-01', 0),
    'top30': ('2024-01-01', '2026-12-01', 5),
    'strict': ('2024-01-01', '2026-12-01', 5),
}


def model_hashes():
    source = PROJECT / 'user_data/strategies/h04_breakout_structure.py'
    return {f.name: digest(f) for f in (source, HERE / 'StructureResearch.py', HERE / 'protocol.json')}


def run(profile, case):
    if profile != 'original' and profile not in RULES['profiles']:
        raise ValueError(profile)
    a, b, cost = CASES[case]
    start, end = pd.to_datetime([a, b], utc=True)
    if case != 'dev' and profile != 'original':
        lock = read_json(HERE / 'selection.json')
        if profile != lock['profile'] or model_hashes() != lock['files']:
            raise ValueError('Only the unchanged development nominee may enter confirmation')
    cfg, _, _, _ = native.setup('evaluation', 'four', 'quality', cost)
    use_adapter = profile != 'original' or case in ('top30', 'strict')
    cfg.update(strategy='StructureResearch' if use_adapter else 'H04RankingResearch',
               strategy_path=str(HERE if use_adapter else RESEARCH / 'ranking'),
               user_data_dir=str(PROJECT / 'user_data'), datadir=str(STORE / 'data'),
               h04_minute_cache=str(STORE / 'ranking/minutes' / digest(STORE / 'shared_inputs.json')),
               comparison_mode='cs08_solo_parity', refinement_scope='solo',
               structure_profile=profile, structure_pool=case if case in ('top30', 'strict') else 'release')
    report = RESULTS / f'{profile}_{case}.json'
    engine_files = [Path(__file__), RESEARCH/'replay.py', RESEARCH/'run.py', RESEARCH/'ranking/H04RankingResearch.py',
                    RESEARCH/'short_v3/execution.py', RESEARCH/'short_v4/entry_wallet.py', RESEARCH/'short_v4/shared_stress.py',
                    STORE/'shared_inputs.json', STORE/'binance_contracts.json',
                    PROJECT/'user_data/strategies/h04_priority_four/MANIFEST.json']
    signature = dict(files={f.name: digest(f) for f in engine_files},
                     model=model_hashes() if use_adapter else {}, case=case, profile=profile, start=a, end=b)
    def write(path, record):
        if path == report:
            record.update(stage=case, pool=cfg['structure_pool'], policy=profile)
        save_json(path, record)
    with patch.multiple(native, setup=lambda *unused: (cfg, None, start, end),
                        receipt=lambda *unused: report, CACHE=WORK, signature=lambda: signature,
                        CapacityReplay=SharedCapacity, save_json=write):
        native.run('evaluation', 'four', 'v2', cost)
    record = read_json(report)
    book = pd.read_parquet(PROJECT / record['directory'] / 'trades.parquet')
    if book.empty or not book.enter_tag.str.startswith('bo_').all() or book.is_open.any():
        raise ValueError('Incomplete or mixed H04 wallet')
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', choices=['original', *RULES['profiles']])
    parser.add_argument('case', choices=CASES)
    args = parser.parse_args()
    run(args.profile, args.case)
