"""Offline source/runtime readiness. No credentials, network, GUI or trader."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'gui_app'))
from gui_runtime import verify_release


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources-only', action='store_true')
    args = parser.parse_args()
    report = verify_release(require_runtime=not args.sources_only)
    package = PROJECT / 'user_data/strategies/h04_priority_four'
    manifest = json.loads((package / 'MANIFEST.json').read_text())
    changed = [name for name, digest in manifest['files'].items()
        if hashlib.sha256((package / name).read_bytes()).hexdigest() != digest]
    errors = list(report.errors) + ['Package checksum mismatch: ' + name for name in changed]
    print(json.dumps(dict(ok=not errors, strategy=report.details.get('strategy'),
        pairs=report.details.get('pair_count'), max_open_trades=report.details.get('max_open_trades'),
        dependencies=len(report.details.get('dependency_sha256', {})),
        errors=errors, warnings=list(report.warnings)), ensure_ascii=False, indent=2))
    return 1 if errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
