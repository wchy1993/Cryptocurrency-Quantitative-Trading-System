"""Run the separately registered continuation-floor trial on the frozen H04 wallet."""
import argparse
from pathlib import Path
from unittest.mock import patch

import funded
from funded import HERE, PROJECT, digest, native, read_json

EXTENSION = read_json(HERE/'extension.json')['name']
PROFILES = [*funded.RULES['profiles'], EXTENSION]
base_hashes = funded.model_hashes


def hashes_for(profile):
    files = base_hashes()
    if profile == EXTENSION:
        files.update({f.name: digest(f) for f in (HERE/'extension.json', HERE/'AcceptedResearch.py',
                     Path(__file__), PROJECT/'user_data/strategies/h04_accepted_floor.py')})
    return files


def run(profile, case):
    if profile != EXTENSION:
        return funded.run(profile, case)
    replay = native.run
    def with_floor(*args):
        # funded.run has already frozen this case's native configuration and dates.
        cfg, _, _, _ = native.setup(*args)
        cfg['strategy'] = 'AcceptedResearch'
        return replay(*args)
    with patch.dict(funded.RULES, profiles=PROFILES), patch.object(funded, 'model_hashes', lambda: hashes_for(profile)), patch.object(native, 'run', with_floor):
        return funded.run(profile, case)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', choices=['original', *PROFILES])
    parser.add_argument('case', choices=funded.CASES)
    args = parser.parse_args()
    run(args.profile, args.case)
