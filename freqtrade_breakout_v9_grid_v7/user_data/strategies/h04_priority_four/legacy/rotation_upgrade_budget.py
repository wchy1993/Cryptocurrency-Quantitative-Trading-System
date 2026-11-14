"""Previously researched causal short allocation, reapplied before quantity caps."""
import json
import numpy as np
from freqtrade.strategy import Trade
from .rotation_upgrade_budget_math import consensus_arrays, prior_budget, bounded_amount


class ConsensusBudgetMixin:
    def _rotation_choice(self, current_time, requested_pair, current_rate):
        chosen = super()._rotation_choice(current_time, requested_pair, current_rate)
        if self._ru_policy not in {'short_consensus', 'consensus_fast_structure', 'consensus_two_stage', 'consensus_trend55', 'consensus_capacity'} or chosen is None or chosen['side'] > 0:
            return chosen
        if chosen.get('_ru_sized'):
            return chosen if chosen['amount'] > 0 else None
        if getattr(self, '_ru_consensus', None) is None:
            self._ru_consensus = consensus_arrays(self.rotation.book, self.rotation.signals, self.rotation.p.slots)
        now = int(current_time.timestamp())
        def observation(pair, opened):
            stamp = int(opened)//3600*3600-3600
            i = int(np.searchsorted(self.rotation.book['times'], stamp))
            assert self.rotation.book['times'][i] == stamp
            j = self.rotation.assets[pair]
            return dict(pair=pair, side=-1, opened=int(opened), signal_bar_open=stamp,
                        raw=float(self._ru_consensus['short']['weight'][i,j]))
        signal = observation(chosen['pair'], now)
        past = []
        for t in Trade.get_trades_proxy(is_open=False):
            opened = int(t.open_date_utc.timestamp())
            if self._component(t.enter_tag)=='rotation' and t.is_short and now-180*86400 <= opened < now:
                assert t.close_date_utc.timestamp() <= now
                past.append(observation(t.pair, opened))
        weight, mean, past = prior_budget(past, now, -1, 180, signal['raw'])
        multiplier = .85*weight
        pair = chosen['pair']
        rate = self._rotation_rate(pair, current_time, requested_pair, current_rate)
        equity, _, _, _ = self._account(current_time, pair, rate)
        p = self.rotation.p
        desired = equity*.99*p.risk_fraction*p.short_tilt_weight/(chosen['plan'][2]+2*.0008)/rate
        cap = min(equity*.99*p.gross_cap/p.slots,
                  self._capacity('rotation',current_time,3.,pair,rate,initial=True)*3.)
        original = chosen['amount']
        amount, qty_cap = bounded_amount(desired*multiplier, rate, self.dp.market(pair), cap,
            lambda q:self.dp._exchange.amount_to_contract_precision(pair,q))
        chosen.update(_ru_sized=True, amount=amount,
                      risk_multiplier=chosen['risk_multiplier']*amount/original)
        event = dict(time=current_time.isoformat(), signal=signal, past=past, mean=mean,
                     multiplier=multiplier, original_amount=original, amount=amount,
                     desired_base_amount=desired, cap=qty_cap)
        with (self._ru_output/'budget_decisions.jsonl').open('a') as f:
            f.write(json.dumps(event)+'\n')
        return chosen if amount > 0 else None
