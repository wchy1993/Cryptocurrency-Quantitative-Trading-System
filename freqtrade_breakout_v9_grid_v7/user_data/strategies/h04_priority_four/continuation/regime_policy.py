"""Causal entry-time soft budgets; independent of outcomes and calendar labels.

The budget hook runs after family recovery, before quantity sizing. It constrains
the entire planned trade (including later additions) and never vetoes entry.
"""
import math


def _value(row, key):
    value = row.get(key) if isinstance(row, dict) else getattr(row, key, None)
    try:
        return float(value)
    except (ValueError, TypeError):
        return float('nan')


def regime_decision(profile, row):
    mode = profile.get('regime_soft_mode')
    family = _value(row, 'family')
    fraction = float(profile.get('regime_soft_fraction', .5))
    if not 0 < fraction <= 1:
        raise ValueError('regime_soft_fraction must be in (0, 1]')
    flags = dict(m11_min_merge=False, long_conflict=False, short_rebound=False)
    required = ['macro_ready', 'macro_bear', 'btc_trend', 'slow_breadth',
                'slow_slope4', 'ema4_20', 'ema4_50', 'volume_ratio',
                'roc168', 'btc_roc168_context', 'strength_rank', 'bo_score']
    values = {key: _value(row, key) for key in required}
    ready = values['macro_ready'] == 1
    finite = all(math.isfinite(value) for value in values.values())
    if ready and finite:
        slow_bear = values['macro_bear'] == 1
        independent = (values['strength_rank'] >= .75
                       and values['roc168'] > values['btc_roc168_context']
                       and values['slow_slope4'] > 0)
        flags['m11_min_merge'] = family == 1 and slow_bear and values['bo_score'] < 4
        flags['long_conflict'] = (family > 0 and slow_bear
            and values['btc_trend'] < 0 and values['slow_breadth'] < .5
            and not independent)
        flags['short_rebound'] = (family == -1 and values['volume_ratio'] < 2
            and values['btc_trend'] > 0 and values['slow_breadth'] > .5
            and values['slow_slope4'] >= 0 and values['ema4_20'] >= values['ema4_50'])
    valid = {None, 'm11_min_merge', 'long_conflict', 'short_rebound', 'both_conflicts'}
    if mode not in valid:
        raise ValueError('Unknown regime_soft_mode: ' + str(mode))
    active = ((flags['long_conflict'] or flags['short_rebound'])
              if mode == 'both_conflicts' else flags.get(mode, False))
    return dict(mode=mode, fraction=fraction if active else 1., active=active,
                flags=flags, ready=ready, finite=finite,
                scope='entry_planned_whole_trade_budget',
                merge='min_with_family_recovery_no_extra_product',
                recovery='recompute_for_each_entry_no_latch')


def merge_budget(budget_after_family, family_fraction, decision):
    """Do not stack a second risk penalty on an already defensive family."""
    family_fraction = float(family_fraction)
    if not 0 < family_fraction <= 1:
        raise ValueError('family_fraction must be in (0, 1]')
    combined = min(family_fraction, float(decision['fraction']))
    return float(budget_after_family) * combined / family_fraction
