"""顺势优先四策略 v2: frozen candidate plus realtime/native execution adapters."""
from dataclasses import asdict, replace
from datetime import datetime, timezone
import copy
import hashlib
import json
from pathlib import Path

import pandas as pd

from .legacy.PriorityFourResearchFreqtrade import PriorityFourResearchFreqtrade
from .legacy.BreakoutGridRotationDrawdown25LiveFreqtrade import BreakoutGridRotationDrawdown25LiveFreqtrade
from .legacy.realtime_data import RealtimeDataMixin, ClosedHistory
from .legacy.live_execution import LiveExecutionMixin, install_entry_ordering, install_market_limit
from .legacy.native_capacity import HistoricalCapacity
from .legacy.breakout_dynamic import validate_profile
from .legacy import logic_v2_math as selected_long_math, recovery_math
from .legacy.state_compat import compatible_state_hashes
from .legacy.actual_order_sizing import ActualOrderSizingMixin, install as install_actual_order_sizing
from .legacy.breakout_refinement import BreakoutRefinementMixin
from .legacy.breakout_structure import StructuralBreakoutMixin
from .legacy.breakout_probe import ProbeBreakoutMixin
from .legacy.probe_live import ProbeLiveAdapterMixin, initialize as initialize_live_probe, install as install_live_probe

PACKAGE = Path(__file__).resolve().parent / 'legacy'
PARAMETERS_SHA256 = '5dfdc81b50b706742e7535c02a382990559df44cbeeaf91f7ed27acb40255348'
BOOTSTRAP_MANIFEST_SHA256 = '58cb49e38b82f2d1ea4731c08f4795d9a3cd9759125528d019940c17a0081200'


class AdaptivePriorityFourLiveFreqtrade(ProbeLiveAdapterMixin, ProbeBreakoutMixin, ActualOrderSizingMixin, StructuralBreakoutMixin, BreakoutRefinementMixin, RealtimeDataMixin, LiveExecutionMixin, PriorityFourResearchFreqtrade):
    MAX_OPEN_TRADES = 4
    STRATEGY_VERSION = 'adaptive_priority_four_breakout_probe_r2_liqfix_20261109'
    ADAPTIVE_STATE_BASENAME = 'adaptive_priority_four_v1'
    # Preserve the selected parent's exact market/stop contract, including the
    # 30-second exchange-stop refresh interval and last-price trigger.
    order_types = copy.deepcopy(PriorityFourResearchFreqtrade.order_types)

    def __init__(self, config):
        raw = (PACKAGE / 'frozen_parameters.json').read_bytes()
        self.parameters_sha256 = hashlib.sha256(raw).hexdigest()
        if self.parameters_sha256 != PARAMETERS_SHA256:
            raise ValueError('Frozen parameter checksum mismatch')
        self.STATE_COMPATIBLE_PARAMETER_HASHES = compatible_state_hashes(raw, PACKAGE)
        frozen = json.loads(raw)
        pairs = frozen.pop('pairs')
        if float(config.get('recovery_scale', 1.)) != 1.:
            raise ValueError('Frozen strategy parameter drift: recovery_scale')
        if config['exchange']['pair_whitelist'] != pairs:
            raise ValueError('The frozen 50-pair universe/order must be preserved')
        for key, value in frozen.items():
            if key in config and config[key] != value:
                raise ValueError('Frozen strategy parameter drift: ' + key)
            config[key] = copy.deepcopy(value)
        self.execution_sizing_policy = json.loads((PACKAGE / "execution_sizing_policy.json").read_text())
        super().__init__(config)
        if str(getattr(config.get('runmode'), 'value', config.get('runmode'))) == 'backtest':
            self.order_types = copy.deepcopy(PriorityFourResearchFreqtrade.order_types)

    def _four_log(self, event, **values):
        with (self.study_output / 'live_adapter_events.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(event=event, at=datetime.now(timezone.utc).isoformat(), **values),
                                    default=str, allow_nan=False) + '\n')

    def bot_start(self, **kwargs):
        if not self._live_context_mode():
            result = super().bot_start(**kwargs)
            install_actual_order_sizing(self)
            return result

        if (self.order_types.get('entry') != 'market' or self.order_types.get('exit') != 'market'
                or not self.order_types.get('stoploss_on_exchange')):
            raise ValueError('Native market orders and exchange stop protection are required')

        # Explicitly initialize the research wrappers' configuration/state. The
        # algebra remains inherited; no runmode spoofing or backtest-only guard
        # is disabled. Only their static-file loaders are replaced in Live.
        self.study_mode = self.config['study_mode']
        self.study_output = Path(self.config['research_output'])
        self.study_output.mkdir(parents=True, exist_ok=True)
        for name in ('signals', 'recovery_signals'):
            (self.study_output / name).mkdir(exist_ok=True)
        self.four_state_dir = Path(self.config['priority_four_state_dir'])
        self.four_state_dir.mkdir(parents=True, exist_ok=True)
        self.ADAPTIVE_STATE_DIR = self.four_state_dir
        self.optimization = dict(self.config['research_optimization'])
        self._opt_rejected = set()
        self.priority_signals = {}
        self.priority_output = self.study_output
        self.dynamic_profile = dict(self.config['research_breakout_profile'])
        validate_profile(self.dynamic_profile)
        self.dynamic_context = pd.DataFrame({'dynamic_market_breadth': pd.Series(dtype=float)},
                                            index=pd.DatetimeIndex([], tz='UTC', name='date'))
        self.dynamic_output = self.study_output
        self.math_core = selected_long_math
        self.box_p = replace(selected_long_math.Parameters(), fee_per_side=float(self.config['fee']),
                             **self.config['box_parameters'])
        self.BOX_RISK_FRACTION = float(self.config['long_risk_fraction'])
        self.BOX_GROSS_CAP = float(self.config['long_gross_cap'])
        self.BOX_POSITION_GROSS_CAP = float(self.config['long_position_gross_cap'])
        self.BOX_LEVERAGE = float(self.config['long_leverage'])
        self.long_max_positions = int(self.config['long_max_positions'])
        self.long_capacity = HistoricalCapacity({}, 0.)
        self.math_context = None
        self.box_frames = {}; self.box_candidates = {}; self.box_choices = {}; self.box_plans = {}
        self.box_benchmark = None; self.primary_signatures = {}
        self.recovery_math = recovery_math
        self.recovery_p = replace(recovery_math.Parameters(), fee_per_side=float(self.config['fee']),
                                  **self.config['recovery_parameters'])
        self.RECOVERY_RISK_FRACTION = float(self.config['recovery_risk'])
        self.RECOVERY_GROSS_CAP = float(self.config['recovery_gross'])
        self.RECOVERY_POSITION_GROSS_CAP = self.RECOVERY_GROSS_CAP
        self.RECOVERY_LEVERAGE = 5.
        self.recovery_frames = {}; self.recovery_candidates = {}; self.recovery_choices = {}; self.recovery_plans = {}
        self.recovery_benchmark = None; self.recovery_context = None; self.recovery_primary_signatures = {}
        self.rotation_respect_mode = self.config['rotation_respect_mode']
        self._ru_output = self.study_output
        self._ru_policy = self.config['research_rotation_policy']
        self._ru_leverage = float(self.config['research_rotation_leverage'])
        self._ru_unsafe_entries = set()
        self._ru_capacity_lookup = HistoricalCapacity({}, 0.)
        self._ru_consensus = None
        self.four_ready_at = None
        self._four_frames = {}

        # This is the already production-tested parent startup, including stop
        # ACK monitoring, native state persistence and synchronized MTF context.
        BreakoutGridRotationDrawdown25LiveFreqtrade.bot_start(self, **kwargs)
        self.profile = {**self.profile, 'margin_caps': {**self.profile['margin_caps'], 'recovery': 1/3}}
        original_refresh = self.rotation.refresh
        def refresh(frames, **opts):
            original_refresh(frames, **opts)
            self.rotation.signals['entry_long'][:] = False
            self._ru_consensus = None
        self.rotation.refresh = refresh
        self.rotation._ready = self._retained_rotation_ready

        bootstrap = Path(self.config['priority_four_bootstrap'])
        if hashlib.sha256((bootstrap.parent / 'bootstrap_manifest.json').read_bytes()).hexdigest() != BOOTSTRAP_MANIFEST_SHA256:
            raise ValueError('Bootstrap manifest checksum mismatch')
        self.closed_history = ClosedHistory(self.rotation.pairs, bootstrap,
            bootstrap.parent / 'bootstrap_manifest.json', self.four_state_dir / 'hourly', datetime.now(timezone.utc))
        self._load_four_risk_state()
        self._load_entry_plans()
        initialize_live_probe(self)
        self.priority_four_execution = True
        install_market_limit(self.dp._exchange)
        install_entry_ordering()
        install_actual_order_sizing(self)
        install_live_probe(self)
        for name, params in [('box', self.box_p), ('recovery', self.recovery_p)]:
            (self.study_output / (name + '_parameters.json')).write_text(json.dumps(asdict(params), indent=2) + '\n')
        self._four_log('started', parameters_sha256=self.parameters_sha256,
                       version=self.STRATEGY_VERSION, max_open_trades=self.MAX_OPEN_TRADES,
                       long_peak=self._long_risk_peak, primary_peak=self._peak_equity)
