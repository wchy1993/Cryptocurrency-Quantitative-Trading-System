"""GUI preparation must preserve DB, locks, accounting, and manual Live control."""
from pathlib import Path
import ast
import importlib.util
import sys
import shutil

ROOT=Path(__file__).resolve().parents[2]
PROJECT=ROOT


def module():
    path=ROOT/'gui_app/gui_runtime.py'
    spec=importlib.util.spec_from_file_location('h04_gui_test_runtime',path)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    return m


def test_gui_dry_and_live_are_stopped_until_user_start():
    m=module();credentials=m.ApiCredentials.create()
    for mode,suffix in [(m.MODE_DRY,'dryrun'),(m.MODE_LIVE,'live')]:
        overlay=m.build_runtime_overlay(mode,18889,credentials)
        assert overlay['initial_state']=='stopped'
        assert overlay['dry_run'] is (mode==m.MODE_DRY)
        assert overlay['strategy']=='H04PriorityFourLiveFreqtrade'
        assert overlay['max_open_trades']==4
        assert overlay['priority_four_state_dir'].endswith('priority_four_v1/'+suffix)
        assert overlay['structural_state_dir'].endswith('h04_priority_four_v1/'+suffix)
        assert overlay['structural_release_sha256']
        assert overlay['force_entry_enable'] is False
        timed=m.build_runtime_overlay(mode,18889,credentials,time_difference_ms=2000)
        assert timed['exchange']['ccxt_async_config']['rateLimit']==5
        assert timed['exchange']['ccxt_async_config']['enableRateLimit'] is True
        assert 'rateLimit' not in timed['exchange']['ccxt_config']


def test_history_database_and_duplicate_trader_locks_are_retained():
    m=module()
    assert m.ENGINE_LOCK_PATH.name=='breakout_v15_max2_engine.lock'
    assert m.GUI_LOCK_PATH.name=='breakout_v15_max2_gui.lock'
    # Construction only: no credentials are read, no subprocess is started.
    s=m.build_launch_spec(m.MODE_DRY,write_overlay=False,bundle=m.SecretBundle('','','isolated_test'),port=18889)
    assert s.database_path.name=='tradesv3.adaptive_priority_four_v1.dryrun.sqlite'
    assert s.max_open_trades==4
    assert not any(k.startswith('FREQTRADE__EXCHANGE__') for k in s.environment)


def test_gui_business_code_has_only_display_text_changes():
    # Ignoring literal strings isolates presentation edits. Every arithmetic,
    # branch, API call, and accounting operation in the UI must remain identical.
    class MaskText(ast.NodeTransformer):
        def visit_Constant(self,node):
            if isinstance(node.value,str):node.value='<text>'
            return node
    a=ast.parse((ROOT/'tests/fixtures/deployed_gui/freqtrade_gui.py').read_text())
    b=ast.parse((ROOT/'gui_app/freqtrade_gui.py').read_text())
    assert ast.dump(MaskText().visit(a))==ast.dump(MaskText().visit(b))


def test_auxiliary_history_and_statistics_functions_are_unchanged():
    def functions(path):
        tree=ast.parse(path.read_text())
        return {n.name:ast.dump(n) for n in tree.body if isinstance(n,ast.FunctionDef)}
    a=functions(ROOT/'tests/fixtures/deployed_gui/gui_runtime.py')
    b=functions(ROOT/'gui_app/gui_runtime.py')
    allowed={'verify_release','build_runtime_overlay','classify_component'}
    assert {n for n in a if a[n]!=b.get(n)}<=allowed


def test_h04_names_distinguish_continuation_and_legacy_history():
    m=module()
    assert m.classify_component('bo_rebuild_continuation_long')=='H04 趋势延续'
    assert m.classify_component('bo_v9_s4').startswith('Breakout / H04')
    assert m.classify_component('recovery_short')=='Recovery 多空补充'


def test_installed_gui_verifies_without_research_directory(tmp_path):
    (tmp_path/'gui_app').mkdir()
    for name in ['gui_app/gui_runtime.py','config.gui.json','gui_manifest.json']:
        shutil.copy2(ROOT/name,tmp_path/name)
    for name in ['user_data']:
        (tmp_path/name).symlink_to(ROOT/name,target_is_directory=True)
    assert not (tmp_path/'research').exists()
    spec=importlib.util.spec_from_file_location('h04_self_contained_gui_test',tmp_path/'gui_app/gui_runtime.py')
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    assert m.BACKTEST_CONFIG_PATH==tmp_path/'user_data/strategies/h04_priority_four/frozen_backtest_reference.json'
    report=m.verify_release(require_runtime=False)
    assert report.ok,report.errors
