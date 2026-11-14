"""Pure frozen indicator calculations in workers; no wallet, exchange or orders."""
from types import SimpleNamespace
import pandas as pd
from freqtrade.enums import RunMode
from .legacy_runtime import AdaptivePriorityFourLiveFreqtrade
from .legacy.breakout_dynamic import DynamicBreakoutMixin, market_context
from .legacy import long_signal_math, recovery_math, logic_v2_math
from .legacy.QualityRotationRuntime import build_rotation_book
from .legacy.QualityRotationPolicy import policy
from .legacy.BreakoutV12MultiRegimeGridV9Freqtrade import build_v12_market_context


def synchronized_context(snapshots,pairs):
    # The first five columns in this builder are algebraically identical to
    # build_synchronized_market_context (same seed, universe order and count).
    # The independent audit compares every full-prefix column with the old
    # two-builder merge, including missing/misaligned-market behavior.
    return build_v12_market_context(snapshots,tuple(pairs),require_aligned_latest=True)


def long_indicators(task):
    pair,raw,*windows=task
    frame=long_signal_math.indicators(raw)
    # EMA/ATR, age, daily and 4h recursion see the COMPLETE prefix above.
    # Cross-sectional ranks/breadth below are independent at each timestamp.
    return pair,(frame.tail(windows[0]).reset_index(drop=True) if windows else frame)


def contexts(task):
    kind, frames, parameter, pairs, target = task
    if kind=='long':return long_signal_math.build_context(frames,parameter)
    if kind=='recovery':return recovery_math.build_context(frames,parameter)
    if kind=='dynamic':return market_context(frames,int(parameter))
    if kind=='rotation':
        book=build_rotation_book(frames,pairs,end=target)
        signals=policy(book,parameter)
        signals['entry_long'][:]=False
        # Policy recursion is complete. Keep all 180 days used by the budget
        # ledger plus 288 hours, including its 72-hour consensus warmup.
        n=len(book['times']);keep=180*24+288
        assert all(len(v)==n for v in [*book.values(),*signals.values()])
        return ({k:v[-keep:] for k,v in book.items()},
                {k:v[-keep:] for k,v in signals.items()})
    raise ValueError(kind)


def pair_features(task):
    (pair,raw,quarters,benchmark,config,market,dynamic,long_context,recovery_context,
     box_p,recovery_p,dates) = task
    # This is a new calculator, without calling bot_start or installing hooks.
    # DynamicBreakoutMixin is the exact point below the retained-history loader.
    calculator=AdaptivePriorityFourLiveFreqtrade(dict(config))
    calculator.dp=SimpleNamespace(runmode=RunMode.DRY_RUN,
        get_pair_dataframe=lambda **kw:quarters)
    calculator._market_context_cache=market
    calculator.dynamic_profile=config['research_breakout_profile']
    calculator.dynamic_context=dynamic
    calculator._rotation_frames={}
    calculator._live_pair_snapshots={}
    attach=calculator._v16_attach_intrahour_path
    # Base indicators and signal-cap state have already seen the full prefix
    # when this point is reached. The remaining path rules are pointwise plus
    # one eight-bar lag, so only the requested overlap and its lag are needed.
    calculator._v16_attach_intrahour_path=lambda frame,metadata:attach(
        frame.tail(max(256,len(dates)+8)).reset_index(drop=True),metadata)
    # The selected LongComplement entry merge always disables legacy Grid.
    # Its diagnostic columns need no multi-year replay. All recursive base
    # indicators and the ACTIVE Breakout signal cap have already completed
    # before _populate_grid is called; active V2 uses its separate math below.
    # Preserve ample overlap for the old Grid's pointwise/20-bar diagnostics.
    grid=calculator._populate_grid
    calculator._populate_grid=lambda frame:grid(
        frame.tail(max(256,len(dates)+32)).reset_index(drop=True))
    primary=DynamicBreakoutMixin.populate_indicators(calculator,raw,{'pair':pair})
    primary=primary.set_index('date').reindex(pd.DatetimeIndex(dates)).reset_index()
    # Frozen V2 has only a six-bar retest state and a six-bar normal filter
    # AFTER the full-prefix indicators. 256 derived rows give >150 prior bars
    # before the 99 published rows; no recursive indicator is restarted here.
    assert (box_p.family=='tiered_retest' and box_p.normal_family=='expansion_retest'
            and box_p.entry_logic=='quality_retest' and box_p.support_anchor=='none'
            and box_p.v2_mode=='gate' and box_p.strong_gate=='climax'
            and box_p.normal_gate=='none' and box_p.signal_direction=='long')
    box_raw=raw.loc[raw.date>=long_context[pair].date.iloc[0]]
    box=logic_v2_math.features(box_raw,benchmark,box_p,context=long_context,pair=pair)
    recovery=recovery_math.features(raw,benchmark,recovery_p,context=recovery_context,pair=pair)
    # Every formula above sees the full prefix. Callbacks need only the current
    # native overlap; persisted position plans retain their entry-time values.
    box=box.set_index('date',drop=False).reindex(pd.DatetimeIndex(dates))
    recovery=recovery.set_index('date',drop=False).reindex(pd.DatetimeIndex(dates))
    return pair,primary,box,recovery
