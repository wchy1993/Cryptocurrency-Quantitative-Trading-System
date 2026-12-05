"""Offline-only causal Breakout experiments, inside the unchanged quantity cap."""
import json
import math
import re

import pandas as pd
from freqtrade.strategy import Trade


def validate_risk(profile):
    allowed = {'mode', 'scale', 'score_max', 'lookback_days', 'max_records',
               'minimum_records', 'minimum_streak', 'require_strong_market',
               'breadth_threshold', 'positive_r_cap', 'minimum_loss_r'}
    if set(profile)-allowed:
        raise ValueError('Unknown refinement parameter')
    if profile.get('mode', 'none') not in {'none', 'loss_streak', 'negative_evidence'}:
        raise ValueError('Unknown refinement mode')
    if not 0 < float(profile.get('scale', .5)) <= 1:
        raise ValueError('Refinement may only reduce positive risk')
    if int(profile.get('score_max', 2)) not in {1, 2, 3, 4}:
        raise ValueError('Invalid score group')
    if not 1 <= int(profile.get('minimum_streak', 3)) <= int(profile.get('minimum_records', 3)) <= int(profile.get('max_records', 12)):
        raise ValueError('Invalid history requirements')
    if int(profile.get('lookback_days', 90)) not in {60, 90, 120}:
        raise ValueError('Undeclared lookback')
    if not 0 < float(profile.get('breadth_threshold', .5)) < 1:
        raise ValueError('Invalid breadth threshold')
    if not math.isfinite(float(profile.get('positive_r_cap', 10.))) or float(profile.get('positive_r_cap', 10.)) <= 0:
        raise ValueError('Invalid positive R cap')
    loss_floor = float(profile.get('minimum_loss_r', 0.))
    if not math.isfinite(loss_floor) or not 0 <= loss_floor <= .25:
        raise ValueError('Invalid material loss threshold')


def evidence_scale(profile, side, score, breadth, records, now):
    """Use only already-closed, comparable shorts; no dates or symbols as rules."""
    validate_risk(profile)
    result = dict(scale=1., reason='not_eligible', count=0, losing_streak=0,
                  capped_r=0., trade_ids=[], latest_close=None)
    mode = profile.get('mode', 'none')
    if mode == 'none' or side != 'short' or score > int(profile.get('score_max', 2)):
        return result
    lower = now-int(profile.get('lookback_days', 90))*86400
    eligible = sorted((r for r in records
        if lower <= r['closed_at'] <= now and math.isfinite(r['r'])
        and r.get('is_short', True) and r.get('score', 0) <= int(profile.get('score_max', 2))),
        key=lambda r: (r['closed_at'], r['trade_id']))[-int(profile.get('max_records', 12)):]
    streak = 0
    loss_floor = float(profile.get('minimum_loss_r', 0.))
    for record in reversed(eligible):
        # A near-flat, fee-sized loss does not establish another failed breakout.
        # Its actual PnL remains in the account and in capped-R evidence.
        if record['r'] >= -loss_floor: break
        streak += 1
    total = math.fsum(min(float(profile.get('positive_r_cap', 10.)), r['r']) for r in eligible)
    result.update(count=len(eligible), losing_streak=streak, capped_r=total,
                  trade_ids=[r['trade_id'] for r in eligible],
                  latest_close=eligible[-1]['closed_at'] if eligible else None)
    if len(eligible) < int(profile.get('minimum_records', 3)):
        result['reason'] = 'insufficient_history'
        return result
    if profile.get('require_strong_market', False) and (
            not math.isfinite(breadth) or breadth < float(profile.get('breadth_threshold', .5))):
        result['reason'] = 'market_not_strong'
        return result
    adverse = streak >= int(profile.get('minimum_streak', 3))
    if mode == 'negative_evidence': adverse = adverse and total < 0
    result.update(scale=float(profile.get('scale', .5)) if adverse else 1.,
                  reason=mode if adverse else 'healthy_evidence')
    return result


class BreakoutRefinementMixin:
    def bot_start(self, **kwargs):
        mode = str(getattr(self.config.get('runmode'), 'value', self.config.get('runmode')))
        if mode != 'backtest':
            raise RuntimeError('Isolated refinement is backtesting only')
        self.refinement_scope = self.config['refinement_scope']
        if self.refinement_scope not in {'solo', 'four'}:
            raise ValueError('Invalid refinement scope')
        self.refinement_profile = dict(self.config.get('research_breakout_refinement', {'mode': 'none'}))
        validate_risk(self.refinement_profile)
        self._refinement_records_key = None
        self._refinement_records_cache = []
        result = super().bot_start(**kwargs)
        (self.study_output/'refinement_signals').mkdir(exist_ok=True)
        (self.study_output/'refinement_runtime_profile.json').write_text(json.dumps(dict(
            scope=self.refinement_scope, risk=self.refinement_profile,
            dynamic=self.dynamic_profile), indent=2, allow_nan=False)+'\n')
        return result

    def populate_entry_trend(self, dataframe, metadata):
        frame = super().populate_entry_trend(dataframe, metadata)
        if self.refinement_scope == 'solo':
            frame = frame.copy()
            other = ~frame['enter_tag'].fillna('').astype(str).str.startswith('bo_')
            frame.loc[other, ['enter_long', 'enter_short']] = 0
            frame.loc[other, 'enter_tag'] = None
        name = metadata['pair'].replace('/', '_').replace(':', '_')+'.feather'
        frame[['date', 'enter_long', 'enter_short', 'enter_tag']].reset_index(drop=True).to_feather(
            self.study_output/'refinement_signals'/name)
        return frame

    def _refinement_closed_shorts(self, current_time):
        # A direction-specific history; every record includes an explicit availability time.
        closed = Trade.get_trades_proxy(is_open=False)
        cache_key = (current_time.timestamp(), len(closed))
        if cache_key == self._refinement_records_key:
            return self._refinement_records_cache
        records = []
        for trade in closed:
            match = re.match(r'^bo_v9_s(\d+)_', str(trade.enter_tag or ''))
            if match is None or not trade.is_short:
                continue
            when = self._trade_close_time(trade)
            if when is None or when > current_time:
                continue
            unit = float(trade.get_custom_data('initial_unit_risk', 0.) or 0.)
            fills = trade.select_filled_orders(trade.entry_side)
            profit = getattr(trade, 'close_profit_abs', None)
            if not fills or profit is None or unit <= 0:
                continue
            risk = float(fills[0].safe_amount)*unit
            if risk > 0:
                records.append(dict(trade_id=trade.id, closed_at=when.timestamp(),
                    r=float(profit)/risk, score=int(match.group(1)), is_short=True))
        self._refinement_records_key = cache_key
        self._refinement_records_cache = records
        return records

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake,
                            min_stake, max_stake, leverage, entry_tag, side, **kwargs):
        is_breakout = str(entry_tag or '').startswith('bo_')
        if self.refinement_scope == 'solo' and not is_breakout:
            return 0.
        inherited = super().custom_stake_amount(pair, current_time, current_rate,
            proposed_stake, min_stake, max_stake, leverage, entry_tag, side, **kwargs)
        if not inherited or not is_breakout or side != 'short' or self.refinement_profile.get('mode', 'none') == 'none':
            return inherited
        match = re.match(r'^bo_v9_s(\d+)_', str(entry_tag))
        if match is None:
            return inherited
        row = self._latest_row(pair, current_time)
        if row is None:
            return inherited
        available = pd.Timestamp(row['date'])+pd.Timedelta(hours=1)
        if available > pd.Timestamp(current_time):
            raise RuntimeError('Refinement received uncompleted market context')
        breadth = float(row.get('dynamic_market_breadth', float('nan')))
        evidence = evidence_scale(self.refinement_profile, side, int(match.group(1)), breadth,
            self._refinement_closed_shorts(current_time), current_time.timestamp())
        stake = min(float(max_stake), float(inherited)*evidence['scale'])
        if stake < float(min_stake or 0.): stake = 0.
        event = dict(pair=pair, time=current_time.isoformat(), tag=entry_tag,
            context_available=available.isoformat(), breadth=breadth if math.isfinite(breadth) else None,
            inherited_stake=float(inherited), returned_stake=stake, **evidence)
        with (self.study_output/'breakout_refinement_events.jsonl').open('a') as stream:
            stream.write(json.dumps(event, allow_nan=False)+'\n')
        return stake

    def confirm_trade_entry(self, pair, order_type, amount, rate, time_in_force,
                            current_time, entry_tag, side, **kwargs):
        if self.refinement_scope == 'solo' and not str(entry_tag or '').startswith('bo_'):
            return False
        return super().confirm_trade_entry(pair, order_type, amount, rate, time_in_force,
            current_time, entry_tag, side, **kwargs)
