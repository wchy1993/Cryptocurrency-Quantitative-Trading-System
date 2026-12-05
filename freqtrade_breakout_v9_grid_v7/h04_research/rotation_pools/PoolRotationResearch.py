"""Isolated native short rotation on a research whitelist; sealed GUI settings stay separate."""
from pathlib import Path

import pandas as pd
from freqtrade.data.history import load_pair_history
from freqtrade.enums import CandleType, RunMode

from inputs import BASE, PACKAGE, REFERENCE, PoolMinutes, read_json
from reference_signals import reference_signals
from RotationStandaloneResearch import RotationStandaloneResearch
from h04_priority_four.legacy.PriorityFourResearchFreqtrade import PriorityFourResearchFreqtrade
from h04_priority_four.legacy_runtime import AdaptivePriorityFourLiveFreqtrade


class PoolRotationResearch(RotationStandaloneResearch):
    def __init__(self, config):
        if config['runmode'] != RunMode.BACKTEST or not config['dry_run']:
            raise ValueError('This independent research wallet requires backtesting')
        # The GUI constructor pins its own 50-asset set. Construct the native
        # research portfolio directly and verify all its sealed economic inputs.
        frozen = read_json(PACKAGE/'legacy'/'frozen_parameters.json')
        for key,value in frozen.items():
            if key != 'pairs' and config.get(key) != value:
                raise ValueError(f'Frozen economics changed for {key}')
        self.execution_sizing_policy = read_json(PACKAGE/'legacy'/'execution_sizing_policy.json')
        self.comparison_mode = BASE['comparison_mode']
        self.original_impulse_core, self.original_impulse_scope = True,'both'
        self._legacy_callback = False
        self._cs08, self._cs08_inputs, self._sizing_routes = None,{},{}
        self.minutes = PoolMinutes()
        self.excluded_intervals = [(pd.Timestamp(x['start_utc']),pd.Timestamp(x['end_utc']))
                                   for x in config['research_live_conditions']['blocked_entry_intervals']]
        PriorityFourResearchFreqtrade.__init__(self,config)

    def bot_start(self, **kwargs):
        AdaptivePriorityFourLiveFreqtrade.bot_start(self, **kwargs)

    def populate_indicators(self, dataframe, metadata):
        # Rotation reads its own non-truncated hourly OHLCV in _ensure_rotation_history.
        return dataframe

    def _ensure_rotation_history(self):
        variant = self.config['rotation_pool_variant']
        if variant == 'original':
            return super()._ensure_rotation_history()
        if self.rotation.book is not None:
            return
        if variant not in ('anchor','anchor_rebound'):
            raise ValueError(f'Unknown rotation policy {variant}')
        rt = self.rotation
        data = Path(self.config['datadir'])
        frames = {p:load_pair_history(pair=p,timeframe='1h',datadir=data,data_format='feather',
                                      candle_type=CandleType.FUTURES) for p in sorted(set(rt.pairs)|set(REFERENCE))}
        rt.book, rt.signals, self._ru_consensus = reference_signals(
            frames, rt.pairs, REFERENCE, rt.p, rebound=variant=='anchor_rebound',
            start=self.config.get('rotation_history_start'))
        rt.candidates = {}
        rt.ready_at = int(rt.book['times'][-1])+3600
