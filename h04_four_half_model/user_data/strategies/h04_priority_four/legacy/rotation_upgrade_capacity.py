"""Respect executable closed-history liquidity before exact-quantity confirmation."""
import json
import math
from pathlib import Path
from .native_capacity import HistoricalCapacity
from .rotation_upgrade_budget_math import bounded_amount


class CapacityAwareRotationMixin:
    def _rotation_choice(self, current_time, requested_pair, current_rate):
        chosen = super()._rotation_choice(current_time, requested_pair, current_rate)
        if self._ru_policy not in {'consensus_capacity', 'capacity_only'} or chosen is None:
            return chosen
        if chosen.get('_ru_capacity_sized'):
            return chosen if chosen['amount'] > 0 else None
        if getattr(self, '_ru_capacity_lookup', None) is None:
            # Same frozen causal computation as execution: last24 fully closed
            # hourly quote-volume bars /1440 *5%. No current/future hour volume.
            self._ru_capacity_lookup = HistoricalCapacity.from_directory(
                Path(self.config['datadir'])/'futures', self.rotation.pairs, float(self.config.get('research_capacity_participation',.05)))
        pair = chosen['pair']
        cap, known, error = self._ru_capacity_lookup.at(pair, current_time)
        rate = self._rotation_rate(pair, current_time, requested_pair, current_rate)
        original = chosen['amount']
        amount, limit = bounded_amount(original, rate, self.dp.market(pair), cap,
            lambda q:self.dp._exchange.amount_to_contract_precision(pair,q))
        chosen.update(_ru_capacity_sized=True, amount=amount,
                      risk_multiplier=chosen['risk_multiplier']*amount/original)
        with (self._ru_output/'capacity_choice_decisions.jsonl').open('a') as f:
            f.write(json.dumps(dict(time=current_time.isoformat(), pair=pair, original_amount=original,
                amount=amount, rate=rate, capacity=cap if math.isfinite(cap) else None, latest_hour_available=known,
                history_error=error, limit=limit))+'\n')
        return chosen if amount > 0 else None
