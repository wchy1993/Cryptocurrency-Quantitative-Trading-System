"""Prospective segment reset to 3,000 U, with no carried balances or prior trades."""
import argparse
from unittest.mock import patch

import replay_long
import replay_refinement
from pullback_refinement import REFINEMENTS


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rule')
    args=parser.parse_args()
    folder=replay_long.RESULTS/'forward'
    folder.mkdir(exist_ok=True)
    module=replay_refinement if args.rule in REFINEMENTS else replay_long
    with patch.multiple(module, START='2026-01-01', RESULTS=folder):
        if module is replay_refinement:
            module.run(args.rule,5,replay_long.END)
        else:
            module.evaluate(args.rule,5)
