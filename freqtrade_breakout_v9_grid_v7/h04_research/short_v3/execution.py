"""Common funded execution stresses for all three strategies, independent of their signals."""
from collections import Counter

import numpy as np
from freqtrade.optimize.backtesting import OPEN_IDX
from RegimeShortV3 import volume_budget
from run import DetailReplay


class CapacityReplay(DetailReplay):
    def install(self,strategy,minutes,quality,extra_bps):
        self.minutes=minutes
        self.fee=.0008+extra_bps/10000
        self.used={}
        self.waiting={}
        self.stats=Counter()
        self.max_delay=0
        original_stake=strategy.custom_stake_amount

        def capped(pair,current_time,current_rate,proposed_stake,min_stake,max_stake,leverage,entry_tag,side,**kwargs):
            cap=self.available(pair,current_time)*current_rate/leverage
            return original_stake(pair,current_time,current_rate,proposed_stake,min_stake,min(max_stake,cap),
                                  leverage,entry_tag,side,**kwargs)
        strategy.custom_stake_amount=capped
        if quality:
            # Its confirmer verifies an exact contract lot against its plan.
            # Resize the plan itself, before the native stake and clearance checks.
            original_choice=strategy._rotation_choice
            def bounded_choice(current_time,requested_pair,current_rate):
                selected=original_choice(current_time,requested_pair,current_rate)
                if not selected:
                    return selected
                pair=selected['pair']
                old=selected['amount']
                cap=self.available(pair,current_time)
                if old>cap:
                    qty=strategy.dp._exchange.amount_to_contract_precision(pair,cap)
                    if qty<=0:
                        return None
                    selected['amount']=qty
                    selected['risk_multiplier']*=qty/old
                return selected
            strategy._rotation_choice=bounded_choice

    def available(self,pair,now):
        stamps,bars=self.minutes.arrays(pair)
        return volume_budget(stamps,bars[:,4],now.timestamp())

    def manage_open_orders(self,trade,current_time,row):
        for o in trade.orders:
            if not o.ft_is_open or o.id not in self.waiting:
                continue
            if o.ft_order_side==trade.entry_side and current_time>o.order_date_utc:
                self.stats['unfilled_entries_expired']+=1
                self.waiting.pop(o.id)
                return True
            return False
        return super().manage_open_orders(trade,current_time,row)

    def _check_trade_exit(self,trade,row,current_time):
        if any(o.ft_is_open and o.id in self.waiting and o.ft_order_side==trade.exit_side for o in trade.orders):
            return
        return super()._check_trade_exit(trade,row,current_time)

    def _get_close_rate(self,row,trade,current_time,exit_,trade_dur):
        price=super()._get_close_rate(row,trade,current_time,exit_,trade_dur)
        if trade.is_short and exit_.exit_type.value in ('stop_loss','trailing_stop_loss') and row[OPEN_IDX]>=trade.stop_loss:
            price=max(price,row[OPEN_IDX])
        return price

    def _try_close_open_order(self,order,trade,current_date,row):
        if order is None:
            return False
        stamp=int(current_date.timestamp())
        key=(trade.pair,stamp)
        times,bars=self.minutes.arrays(trade.pair)
        i=times.searchsorted(stamp)
        if i>=len(times) or times[i]!=stamp:
            raise ValueError('Missing execution minute')
        is_entry=order.ft_order_side==trade.entry_side
        prior=self.waiting.get(order.id)
        if prior is None and not self._get_order_filled(order.ft_price,row):
            return False
        # Volume is used in matching, never to select another symbol at minute zero.
        room=max(0.,.05*bars[i,4]-self.used.get(key,0.))
        if order.safe_amount>room*(1+1e-10):
            if prior is None:
                self.stats['thin_entry_attempts' if is_entry else 'deferred_exit_orders']+=1
                self.waiting[order.id]=stamp
            return False
        if prior is not None and not is_entry and stamp>prior:
            price=float(row[OPEN_IDX])
            order.ft_price=order.price=order.average=price
            order.cost=order.safe_amount*price*(1+self.fee)
            self.max_delay=max(self.max_delay,(stamp-prior)//60)
        filled=super()._try_close_open_order(order,trade,current_date,row)
        if filled:
            self.used[key]=self.used.get(key,0.)+order.safe_amount
            self.waiting.pop(order.id,None)
        return filled
