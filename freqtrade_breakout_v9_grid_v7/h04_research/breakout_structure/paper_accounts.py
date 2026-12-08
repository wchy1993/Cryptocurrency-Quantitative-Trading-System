"""Validate or start one of two isolated 3,000 USDT Freqtrade paper accounts."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory
from datetime import datetime, timezone
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PAPER = HERE/'paper'
NAMES = dict(control='H04BreakoutControlPaper',candidate='H04BreakoutAcceptedPaper')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(role, root):
    package = PROJECT/'user_data/strategies/h04_priority_four'
    bootstrap = PROJECT/'user_data/strategy_bootstrap'
    state = root/role
    state.mkdir(parents=True,exist_ok=True)
    config = json.loads((PROJECT/'config.gui.json').read_bytes())
    lock = json.loads((HERE/'selection.json').read_bytes())
    if lock['profile'] != 'accepted_floor' or lock['files']['h04_accepted_floor.py'] != sha(package.parent/'h04_accepted_floor.py'):
        raise ValueError('Selected protection code changed')
    config.update(strategy=NAMES[role],strategy_path=str(PAPER),user_data_dir=str(PROJECT/'user_data'),
                  bot_name='breakout_'+role+'_paper',dry_run=True,dry_run_wallet=3000,initial_state='running',
                  force_entry_enable=False,db_url='sqlite:///'+(state/'paper.sqlite').as_posix(),
                  priority_four_state_dir=str(state/'legacy'),research_output=str(state/'legacy/evidence'),
                  priority_four_bootstrap=str(bootstrap/'priority_four_v1/bootstrap'),
                  structural_bootstrap=str(bootstrap/'h04_priority_four_v1/bootstrap'),
                  structural_history_manifest=str(bootstrap/'h04_priority_four_v1/bootstrap_manifest.json'),
                  structural_state_dir=str(state/'structure'),structural_output=str(state/'structure/evidence'),
                  structural_calculation_workers=7,h04_closed_candle_stream=True,
                  structural_profile_sha256=sha(package/'continuation/profile.json'),
                  structural_release_sha256=sha(package/'MANIFEST.json'))
    config['exchange'].update(key='',secret='',password='')
    config['api_server'].update(enabled=False,jwt_secret_key=secrets.token_hex(32))
    config['telegram']={'enabled':False,'token':'','chat_id':''}
    # Each process gets a unique config file, while the account journal and SQLite
    # path remain stable across restarts. Keep ephemeral config outside the account.
    return config


def write_config(folder,role,config):
    path=folder/(role+'.json')
    path.write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    return path


def check_lock(path):
    try:
        with path.open('a') as fd:
            if os.name=='nt':
                sys.path.insert(0,str(PAPER))
                from paper_runtime import windows_flock
                windows_flock(fd.fileno(),6)
            else:
                import fcntl
                fcntl.flock(fd.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except (PermissionError,BlockingIOError):
        return 19
    return 0


def check(work):
    from freqtrade.commands import Arguments
    from freqtrade.configuration import Configuration
    from freqtrade.configuration.config_validation import validate_config_consistency
    from freqtrade.enums import RunMode
    from freqtrade.resolvers import StrategyResolver
    opened=[]
    try:
        for role in NAMES:
            cfg=prepare(role,work/'accounts')
            path=write_config(work,role,cfg)
            args=Arguments(['trade','-c',str(path)]).get_parsed_arg()
            final=Configuration(args, RunMode.DRY_RUN).get_config()
            bot=StrategyResolver.load_strategy(final)
            opened.append(bot)
            validate_config_consistency(final)
            assert bot.__class__.__name__==NAMES[role] and bot.comparison_mode=='cs08_solo_parity'
            assert final['dry_run'] is True and final['dry_run_wallet']==3000 and len(final['exchange']['pair_whitelist'])==50
            assert not final['api_server']['enabled'] and not final['force_entry_enable'] and bot.order_types['stoploss_on_exchange']
            assert final['fee']==.0008 and final['trading_mode']=='futures' and final['margin_mode']=='isolated'
            lock_path=Path(final['structural_state_dir'])/'runtime.lock'
            probe=subprocess.run([sys.executable,str(Path(__file__).resolve()),'_lock',str(lock_path)])
            if probe.returncode!=19:
                raise ValueError('A second process could claim an active H04 journal')
        if opened[0].config['db_url']==opened[1].config['db_url']:
            raise ValueError('H04 paper accounts share their database')
    finally:
        for bot in opened:
            bot._cs08._lock.close()
    reopened=StrategyResolver.load_strategy(final)
    try:
        assert reopened._cs08.journal['identity']['db_url']==final['db_url'] and not reopened._cs08.journal['orders']
    finally:
        reopened._cs08._lock.close()
    print('OK: two native paper strategies, 3000 USDT each, 50 contracts, one H04 sleeve, exclusive state and restart.')


def public_hour(role, work):
    from freqtrade.commands import Arguments
    from freqtrade.configuration import Configuration
    from freqtrade.enums import RunMode
    from freqtrade.exchange import Exchange
    from freqtrade.freqtradebot import FreqtradeBot
    config = prepare(role,work/'snapshot')
    config.update(structural_calculation_workers=2,datadir=str(work/'snapshot-data'))
    path = write_config(work,role,config)
    args = Arguments(['trade','-c',str(path)]).get_parsed_arg()
    final = Configuration(args,RunMode.DRY_RUN).get_config()
    with patch.object(Exchange,'create_order',side_effect=AssertionError('Read-only comparison')) as orders:
        bot = FreqtradeBot(final)
        try:
            pairs = bot.active_pair_whitelist
            strategy = bot.strategy
            for attempt in range(3):
                bot.dataprovider.refresh(bot.pairlists.create_pair_list(pairs),strategy.gather_informative_pairs())
                strategy.analyze(pairs)
                now = datetime.now(timezone.utc)
                stamp = int(now.timestamp())//3600*3600
                if strategy._cs08._ready_hour == stamp:
                    break
            if len(pairs)!=50 or strategy._cs08._ready_hour!=stamp:
                raise RuntimeError(f'Current UTC hour did not become ready on all 50 contracts for {role}')
            candidates = []
            evidence = []
            for pair in sorted(pairs):
                candles,_ = bot.dataprovider.get_analyzed_dataframe(pair,strategy.timeframe)
                row = candles.iloc[-1]
                if int(row.date.timestamp())+3600!=stamp:
                    raise RuntimeError(f'Stale published frame for {pair}')
                _, signals = strategy._cs08._frames[pair]
                last = signals.iloc[-1]
                if int(last.date.timestamp())+3600!=stamp:
                    raise RuntimeError(f'Stale structural frame for {pair}')
                values=[float(last[field]) for field in ('close','atr','eff12','close_position','family','entry_score','entry_stop_distance')]
                evidence.append([pair,*[round(v,10) if math.isfinite(v) else None for v in values]])
                if row.enter_long==1 or row.enter_short==1:
                    if not str(row.enter_tag).startswith('bo_'):
                        raise ValueError('A different sleeve entered the H04 paper signal list')
                    candidates.append(dict(pair=pair,tag=str(row.enter_tag),side='short' if row.enter_short==1 else 'long'))
            result = dict(role=role,decision_hour_utc=datetime.fromtimestamp(stamp,timezone.utc).isoformat(),
                          observed_utc=now.isoformat(),pairs=len(pairs),signals=candidates,
                          feature_digest=hashlib.sha256(json.dumps(evidence,separators=(',',':')).encode()).hexdigest(),
                          inside_entry_window=now.timestamp()-stamp<=30)
        finally:
            bot.cleanup()
        orders.assert_not_called()
    return result


def snapshot(work):
    results = [public_hour(role,work) for role in NAMES]
    a,b = results
    if a['decision_hour_utc']!=b['decision_hour_utc'] or a['signals']!=b['signals'] or a['feature_digest']!=b['feature_digest']:
        raise ValueError('Snapshots need the same completed hour and the same H04 entry decisions')
    output = dict(roles=results,orders=0,calculation_workers_per_observation=2)
    destination=PROJECT/'research/h04_deep/breakout_structure/public_snapshot.json'
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps(output),flush=True)


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='_lock':
        raise SystemExit(check_lock(Path(sys.argv[2])))
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['check','snapshot',*NAMES])
    mode=parser.parse_args().mode
    for key in list(os.environ):
        if key.upper().startswith('FREQTRADE__'):
            del os.environ[key]
    os.chdir(PROJECT)
    sys.path.insert(0,str(PAPER))
    sys.path.insert(0,str(PROJECT/'user_data/strategies'))
    with TemporaryDirectory(prefix='h04-breakout-paper-',ignore_cleanup_errors=True) as directory:
        work=Path(directory)
        if mode=='check':
            check(work)
        elif mode=='snapshot':
            snapshot(work)
        else:
            from freqtrade.main import main
            config=prepare(mode,PROJECT/'user_data/strategy_state/breakout_structure_paper')
            main(['trade','-c',str(write_config(work,mode,config)),'--logfile',str(Path(config['structural_state_dir']).parent/'freqtrade.log')])
