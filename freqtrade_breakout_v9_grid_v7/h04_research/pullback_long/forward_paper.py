"""Check or run the two frozen H04 pullback paper accounts."""

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
from unittest.mock import patch

from filelock import FileLock
from freqtrade.commands import Arguments
from freqtrade.configuration import Configuration
from freqtrade.configuration.config_validation import validate_config_consistency
from freqtrade.enums import RunMode
from freqtrade.main import main as freqtrade_main
from freqtrade.resolvers import StrategyResolver


PROJECT = Path(__file__).resolve().parents[2]
CONFIGS = {'v2': 'config.pullback-v2-control.paper.json',
           'floor': 'config.pullback-floor-forward.paper.json'}


def paper_environment():
    if os.name == 'nt':
        from aiohttp import connector
        from aiohttp.resolver import ThreadedResolver

        # CCXT constructs its own TCPConnector. Use Windows DNS for its concurrent market lookups.
        connector.DefaultResolver = ThreadedResolver

    # Personal Freqtrade environment overrides would invalidate the matched experiment.
    # These changes only apply inside this launcher process.
    for key in list(os.environ):
        if key.upper().startswith('FREQTRADE__'):
            del os.environ[key]
    os.environ.update(
        FREQTRADE__DRY_RUN='true',
        FREQTRADE__API_SERVER__ENABLED='false',
        FREQTRADE__API_SERVER__JWT_SECRET_KEY=secrets.token_hex(32),
    )


def check_pair():
    configs = []
    for role, file in CONFIGS.items():
        opts = Arguments(['trade', '-c', file]).get_parsed_arg()
        cfg = Configuration(opts, RunMode.DRY_RUN).get_config()
        bot = StrategyResolver.load_strategy(cfg)
        validate_config_consistency(cfg)
        expected_rule = 'original' if role == 'v2' else 'normal_trail'
        if (bot.PULLBACK_RULE != expected_rule or cfg['dry_run'] is not True
                or cfg['api_server']['enabled'] or cfg['dry_run_wallet'] != 3000
                or cfg['fee'] != .0008 or len(cfg['exchange']['pair_whitelist']) != 50
                or not bot.order_types['stoploss_on_exchange']):
            raise ValueError(f'Unexpected paper configuration for {role}')
        configs.append(cfg)

    original, floor = configs
    distinct = {'strategy', 'bot_name', 'db_url', 'priority_four_state_dir', 'research_output'}
    differences = {k for k in original.keys() | floor.keys() if original.get(k) != floor.get(k)}
    loader_metadata = {'add_config_files', 'config_files', 'original_config'}
    if differences - loader_metadata != distinct:
        raise ValueError(f'Paper configurations differ in unexpected fields: {sorted(differences)}')
    print('Paper pair verified: two isolated 3000 USDT wallets, 50 contracts, matching trading settings.')


def public_hour(file):
    from freqtrade.exchange import Exchange
    from freqtrade.freqtradebot import FreqtradeBot

    opts = Arguments(['trade', '-c', file]).get_parsed_arg()
    cfg = Configuration(opts, RunMode.DRY_RUN).get_config()
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        evidence = folder / 'evidence'
        cfg.update(db_url='sqlite://', priority_four_state_dir=str(folder / 'state'),
                   research_output=str(evidence), datadir=folder / 'data')
        # Only exercise the native public-feed and analysis stages of the trading loop.
        with patch.object(Exchange, 'create_order', side_effect=AssertionError('Read-only check')) as orders:
            bot = FreqtradeBot(cfg)
            try:
                pairs = bot.active_pair_whitelist
                bot.dataprovider.refresh(bot.pairlists.create_pair_list(pairs),
                                         bot.strategy.gather_informative_pairs())
                bot.strategy.analyze(pairs)
                bot.strategy.analyze(pairs)
                log = (evidence / 'live_adapter_events.jsonl').read_text(encoding='utf-8')
                events = [json.loads(line) for line in log.splitlines()]
                hours = [event for event in events if event['event'] == 'pullback_forward_hour']
                now = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
                if (len(hours) != 1 or hours[0]['pairs_ready'] != 50
                        or datetime.fromisoformat(hours[0]['decision_hour_utc']) != now):
                    raise RuntimeError(f'{file} has no confirmed current 50-contract batch')
            finally:
                bot.cleanup()
            orders.assert_not_called()
        return hours[0]


def check_public_pair():
    v2, floor = [public_hour(file) for file in CONFIGS.values()]
    if v2['decision_hour_utc'] != floor['decision_hour_utc']:
        raise RuntimeError('The UTC hour changed between observations. Repeat on one common hour.')
    if v2['candidates'] != floor['candidates']:
        raise RuntimeError('The two public-hour signal lists or scores differ')
    print(f"Public-hour check passed at {v2['decision_hour_utc']}. "
          f"50 contracts, {len(v2['candidates'])} entry candidates, zero orders.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'snapshot', *CONFIGS])
    action = parser.parse_args().action
    os.chdir(PROJECT)
    paper_environment()
    logs = Path('user_data/logs')
    logs.mkdir(parents=True, exist_ok=True)
    # Freqtrade creates its shared data directories during first-time config loading.
    with FileLock(str(logs / 'pullback-forward-init.lock')):
        check_pair()
    if action == 'snapshot':
        check_public_pair()
    elif action in CONFIGS:
        freqtrade_main(['trade', '-c', CONFIGS[action], '--logfile',
                        str(logs / f'pullback-forward-{action}.log')])


if __name__ == '__main__':
    main()
