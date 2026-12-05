"""Frozen C-S08-ExecFix with independent, causal short admission."""
from .core_features import *
from .core_features import signals as baseline_signals
from .short_entry_policy import apply_short_admission
from .flow_admission import apply_flow_admission

def signals(frame, parameters,spacing_state=None):
    frame=frame.copy()
    frame['roc8_runner']=frame.close.pct_change(8,fill_method=None)
    f=apply_flow_admission(apply_short_admission(baseline_signals(frame, parameters,spacing_state=spacing_state), parameters),parameters)
    mode=parameters.get('short_relative_leader')
    if mode:
        # A low-participation break in a relative leader is weak evidence
        # while BTC's fast trend still rises. Volume-confirmed reversals and
        # already weak assets retain their original admission.
        adverse=f.family.eq(-1)&f.volume_ratio.lt(2.)&f.btc_trend.gt(0)&f.strength_rank.ge(.5)
        if mode=='admission':f.loc[adverse,'family']=0
        elif mode=='own_reversal_exception':
            reversed_structure=f.ema4_20.lt(f.ema4_50)&f.slow_slope4.lt(0)
            f.loc[adverse&~reversed_structure,'family']=0
        elif mode=='ranking':f.loc[adverse,'entry_score']-=.15
        else:raise ValueError(mode)
        f['relative_leader_adverse']=adverse
    return f
