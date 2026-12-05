"""Offline two-stage entry experiment with original whole-position risk limits."""
import json
import math
import re
import pandas as pd
from freqtrade.persistence import Trade
from .breakout_dynamic import evidence_allows
from .native_capacity import limits
from .quantity_precision import representable_stake
from .latch_evidence import latched_evidence


class SignalAnchorView:
    """Exit logic references the original breakout; native accounting keeps true VWAP.

    This view is passed only to strategy exit callbacks. It never enters native
    persistence/order execution or replaces the actual Trade in the account.
    Bound accounting methods delegate to the real trade and its actual VWAP.
    """
    def __init__(self,trade,anchor):
        object.__setattr__(self,'_actual_trade',trade)
        object.__setattr__(self,'_signal_anchor',float(anchor))
    @property
    def open_rate(self):return self._signal_anchor
    def __getattr__(self,key):return getattr(self._actual_trade,key)
    def __setattr__(self,key,value):
        if key=='open_rate':raise RuntimeError('Signal anchor is immutable')
        setattr(self._actual_trade,key,value)


def add_quantity(*, target, held, anchor, unit, stop, rate, side, fee, budget,
                 remaining, max_notional, leverage, max_margin, gross_room):
    if min(target, held, anchor, unit, stop, rate, budget, leverage)<=0:return 0.
    existing_risk=held*max(0.,side*(anchor-stop)+fee*(anchor+stop))
    extra_risk=max(0.,side*(rate-stop)+fee*(rate+stop))
    if extra_risk<=0:return 0.
    return max(0.,min(target-held,remaining,max_notional/rate-held,
        max_margin*leverage/rate,gross_room/rate,(budget-existing_risk)/extra_risk))


def evidence_requires_probe(records,now,profile,side):
    if profile.get('evidence','always')=='always':return dict(required=True,reason='always',ids=[])
    if profile.get('latched',False):return latched_evidence(records,now,profile,side)
    selected=sorted([r for r in records if now-90*86400<=r['closed_at']<=now
                     and (profile['evidence']=='portfolio' or r['side']==side)],
                    key=lambda r:(r['closed_at'],r['id']))[-int(profile.get('window',18)):]
    streak=0
    for r in reversed(selected):
        if r['r']>.1:break
        if r['r']<-.1:streak+=1
    capped=math.fsum(min(10.,r['r']) for r in selected)
    required=len(selected)>=6 and capped<0. and streak>=int(profile.get('streak',3))
    return dict(required=required,reason='negative_expectancy_and_failures' if required else 'normal_entry',
                ids=[r['id'] for r in selected],count=len(selected),capped_r=capped,streak=streak,
                latest_close=max((r['closed_at'] for r in selected),default=None))


class ProbeBreakoutMixin:
    KEY='research_entry_probe'

    def bot_start(self, **kwargs):
        self.probe_profile=dict(self.config.get('research_breakout_probe',{}))
        self._probe_entry_decisions={}
        if set(self.probe_profile)-{'fraction','confirmation_r','side','evidence','window','streak','evidence_risk_basis','latched'}:raise ValueError('Undeclared probe parameter')
        if self.probe_profile:
            if self.probe_profile.get('fraction') not in {.125,.2,.25,.5} or self.probe_profile.get('confirmation_r') not in {.5,1.}:
                raise ValueError('Undeclared probe hypothesis')
            if self.probe_profile.get('side','both') not in {'both','long','short'}:raise ValueError('Unknown probe side')
            if self.probe_profile.get('evidence','always') not in {'always','portfolio','side'}:raise ValueError('Unknown evidence group')
            if int(self.probe_profile.get('window',18)) not in {12,18} or int(self.probe_profile.get('streak',3)) not in {3,4}:raise ValueError('Undeclared evidence setting')
            if self.probe_profile.get('evidence_risk_basis','planned') not in {'planned','filled'}:raise ValueError('Unknown risk evidence basis')
            if not isinstance(self.probe_profile.get('latched',False),bool):raise ValueError('Latched observer must be boolean')
        return super().bot_start(**kwargs)

    def _probe_eligible(self, tag, side):
        return bool(self.probe_profile) and str(tag or '').startswith('bo_') and self.probe_profile.get('side','both') in {'both',side}

    def _probe_evidence_risk(self,trade,entries):
        state=trade.get_custom_data(self.KEY,None)
        if state and self.probe_profile.get('evidence_risk_basis','planned')=='planned':
            return state['evidence_risk']
        unit=float(trade.get_custom_data('initial_unit_risk',0.))
        # Sum filled quantities rather than first-leg quantity avoids inflation
        # after an addition; unused planned exposure does not dilute failures.
        qty=sum(float(o.safe_amount) for o in entries) if state else float(entries[0].safe_amount)
        return qty*unit

    def _probe_records(self,current_time):
        records=[]
        for trade in Trade.get_trades_proxy(is_open=False):
            if not str(trade.enter_tag or '').startswith('bo_'):continue
            closed=self._trade_close_time(trade)
            if closed is None or closed>current_time:continue
            fills=trade.select_filled_orders(trade.entry_side)
            if not fills:continue
            risk=self._probe_evidence_risk(trade,fills)
            profit=getattr(trade,'close_profit_abs',None)
            if profit is None or risk<=0:continue
            records.append(dict(id=trade.id,closed_at=closed.timestamp(),side='short' if trade.is_short else 'long',r=float(profit)/risk))
        return records

    def _probe_exit_view(self,trade):
        state=trade.get_custom_data(self.KEY,None)
        if state is None:return trade
        return SignalAnchorView(trade,state['anchor'])

    def _trade_r(self,trade,rate):
        return super()._trade_r(self._probe_exit_view(trade),rate)

    def custom_stoploss(self,pair,trade,current_time,current_rate,current_profit,after_fill,**kwargs):
        return super().custom_stoploss(pair,self._probe_exit_view(trade),current_time,current_rate,current_profit,after_fill,**kwargs)

    def custom_exit(self,pair,trade,current_time,current_rate,current_profit,**kwargs):
        return super().custom_exit(pair,self._probe_exit_view(trade),current_time,current_rate,current_profit,**kwargs)

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake,
                            min_stake, max_stake, leverage, entry_tag, side, **kwargs):
        # The parent already applied the actual whole-quantity ceiling; split that executable plan.
        stake=super().custom_stake_amount(pair,current_time,current_rate,proposed_stake,
            min_stake,max_stake,leverage,entry_tag,side,**kwargs)
        if not self._probe_eligible(entry_tag,side) or not stake:return stake
        if self.probe_profile.get('evidence','always')=='always':evidence=dict(required=True,reason='always',ids=[])
        else:evidence=evidence_requires_probe(self._probe_records(current_time),current_time.timestamp(),self.probe_profile,side)
        self._probe_entry_decisions[(pair,int(current_time.timestamp()))]=evidence
        if hasattr(self,'study_output'):
            with (self.study_output/'probe_entry_evidence.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(time=current_time.isoformat(),pair=pair,tag=entry_tag,side=side,**evidence),allow_nan=False)+'\n')
        if not evidence['required']:return stake
        result=float(stake)*float(self.probe_profile['fraction'])
        return result if result>=float(min_stake or 0.) else 0.

    def order_filled(self,pair,trade,order,current_time,**kwargs):
        result=super().order_filled(pair,trade,order,current_time,**kwargs)
        side='short' if trade.is_short else 'long'
        if not self._probe_eligible(trade.enter_tag,side):return result
        state=trade.get_custom_data(self.KEY,None)
        if order.ft_order_side==trade.entry_side and trade.nr_of_successful_entries==1 and state is None:
            decision=self._probe_entry_decisions.get((pair,int(self._trade_open_time(trade).timestamp())))
            if decision is None:raise RuntimeError('Missing probe admission decision')
            if not decision['required']:return result
            anchor=float(trade.open_rate);unit=float(trade.get_custom_data('initial_unit_risk',0.))
            hard=float(trade.get_custom_data('bo_precision_guard_hard_stop',0.))
            if unit<=0 or hard<=0:raise RuntimeError('Probe filled without original risk/stop plan')
            full=float(trade.amount)/float(self.probe_profile['fraction'])
            fee=max(float(trade.fee_open),float(trade.fee_close))
            unit_budget=max(unit,abs(anchor-hard)+fee*(anchor+hard))
            state=dict(anchor=anchor,unit=unit,target=full,budget=full*unit_budget,
                       evidence_risk=full*unit,initial_hard_stop=hard,added=False)
            trade.set_custom_data(self.KEY,state)
        elif order.ft_order_side==trade.entry_side and str(order.ft_order_tag)=='bo_probe_confirmed':
            if state is None:raise RuntimeError('Missing initial probe state')
            state['added']=True;trade.set_custom_data(self.KEY,state)
        return result

    def adjust_trade_position(self,trade,current_time,current_rate,current_profit,
                              min_stake,max_stake,current_entry_rate,current_exit_rate,
                              current_entry_profit,current_exit_profit,**kwargs):
        inherited=super().adjust_trade_position(trade,current_time,current_rate,current_profit,
            min_stake,max_stake,current_entry_rate,current_exit_rate,current_entry_profit,current_exit_profit,**kwargs)
        if inherited is not None:return inherited
        state=trade.get_custom_data(self.KEY,None)
        if state is None or state['added'] or trade.has_open_orders or trade.nr_of_successful_entries!=1 or trade.nr_of_successful_exits:
            return None
        age=(current_time-self._trade_open_time(trade)).total_seconds()/60.
        if not 3<=age<=240:return None
        candle=self._latest_completed_precision_candle(trade.pair,current_time)
        if candle is None:return None
        available=pd.Timestamp(candle['date'])+pd.Timedelta(minutes=1)
        if available>pd.Timestamp(current_time):raise RuntimeError('Uncompleted probe evidence')
        if available<=pd.Timestamp(self._trade_open_time(trade)):return None
        side=-1 if trade.is_short else 1
        fee=max(float(trade.fee_open),float(trade.fee_close))
        threshold=float(self.probe_profile['confirmation_r'])
        progress=(side*(float(candle['close'])-state['anchor'])-fee*(float(candle['close'])+state['anchor']))/state['unit']
        now_progress=(side*(current_entry_rate-state['anchor'])-fee*(current_entry_rate+state['anchor']))/state['unit']
        if min(progress,now_progress)<threshold:return None
        stop=float(trade.stop_loss or state['initial_hard_stop'])
        # A crossed stop never licenses an addition, even before another callback exits.
        if side*(current_entry_rate-stop)<=0:return None
        exchange=self.dp._exchange;market=self.dp.market(trade.pair)
        _,maximum,_,max_cost=limits(market)
        tier_margin=float(exchange.get_max_pair_stake_amount(trade.pair,current_entry_rate,trade.leverage))
        # Match native wallet validation of already committed original margin,
        # as well as the marked whole-position notional constraint below.
        remaining_native_margin=max(0.,tier_margin-float(trade.stake_amount))
        max_whole_notional=min(max_cost,tier_margin*trade.leverage)
        equity,_,_,gross=self._account(current_time,trade.pair,current_entry_rate)
        qty=add_quantity(target=state['target'],held=float(trade.amount),anchor=float(trade.open_rate),
            unit=state['unit'],stop=stop,rate=current_entry_rate,side=side,fee=fee,budget=state['budget'],
            remaining=self._headroom_remaining(trade.pair,trade),max_notional=max_whole_notional,
            leverage=trade.leverage,max_margin=min(max_stake,self.wallets.get_available_stake_amount(),remaining_native_margin),
            gross_room=max(0.,equity*float(self.MAX_GROSS_NOTIONAL)-gross))
        precision=lambda q:exchange.amount_to_contract_precision(trade.pair,q)
        stake,qty=representable_stake(qty,current_entry_rate,trade.leverage,float(min_stake or 0.),
            min(max_stake,self.wallets.get_available_stake_amount()),precision)
        if stake<=0:return None
        whole_margin=(trade.amount+qty)*current_entry_rate/trade.leverage
        if exchange.get_max_leverage(trade.pair,whole_margin)+1e-12<trade.leverage:return None
        self._sizing_log('probe_addition',time=current_time.isoformat(),pair=trade.pair,
            trade_id=trade.id,source_available=available.isoformat(),quantity=qty,
            held_quantity=float(trade.amount),target=state['target'],stop=stop,
            rate=float(current_entry_rate),anchor=float(trade.open_rate),fee=fee,side=side,
            budget=state['budget'],whole_limit=maximum*.9)
        return stake,'bo_probe_confirmed'

    def _dynamic_evidence(self,current_time,side,score):
        if not self.probe_profile:return super()._dynamic_evidence(current_time,side,score)
        records=[]
        for trade in Trade.get_trades_proxy(is_open=False):
            match=re.match(r'^bo_v9_s(\d+)_',str(trade.enter_tag or ''))
            if match is None or bool(trade.is_short)!=(side=='short'):continue
            old_score=int(match.group(1))
            if (side=='long' and old_score<4) or (side=='short' and old_score>2):continue
            closed=self._trade_close_time(trade)
            if closed is None or closed>current_time:continue
            entries=trade.select_filled_orders(trade.entry_side)
            if not entries:continue
            risk=self._probe_evidence_risk(trade,entries)
            profit=getattr(trade,'close_profit_abs',None)
            if profit is not None and risk>0:records.append(dict(trade_id=trade.id,closed_at=closed.timestamp(),r=float(profit)/risk))
        return evidence_allows(records,current_time,self.dynamic_profile)
