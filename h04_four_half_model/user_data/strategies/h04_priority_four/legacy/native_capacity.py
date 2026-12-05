"""Uniform native entry/DCA capacity cap using completed historical 1h volume.

This is a frozen past-average proxy, not an order-book or historical tick proof.
Every order uses the same 5% cap. Exits are audited but never restricted.
"""
from __future__ import annotations
import atexit
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


class HistoricalCapacity:
    def __init__(self,frames,participation=.05):
        if participation not in (0.,.05):raise ValueError('Capacity mode must be disabled or historical 5%')
        self.data={};self.participation=participation
        if participation==0.:return
        for pair,frame in frames.items():
            frame=frame.sort_values('date')
            dates=pd.DatetimeIndex(pd.to_datetime(frame['date'],utc=True))
            if dates.has_duplicates:raise ValueError('Duplicate hourly timestamp')
            available=dates.as_unit('s').asi8+3600
            quote=frame['close'].astype(float)*frame['volume'].astype(float)
            valid=np.isfinite(quote)&(quote>=0)
            mean=quote.where(valid).rolling(24,min_periods=24).sum().to_numpy()/1440*participation
            contiguous=np.zeros(len(frame),dtype=bool)
            if len(frame)>=24:contiguous[23:]=available[23:]-available[:-23]==23*3600
            mean[~contiguous]=np.nan
            self.data[pair]=(available,mean)

    @classmethod
    def from_directory(cls,directory,pairs,participation=.05):
        if participation==0.:return cls({},participation)
        directory=Path(directory)
        frames={pair:pd.read_feather(directory/(pair.replace('/','_').replace(':','_')+'-1h-futures.feather'),
                                     columns=['date','close','volume']) for pair in pairs}
        return cls(frames,participation)

    def at(self,pair,now):
        # Infinity is only an internal neutral bound; it is logged as null.
        # No volume observation or liquidity fill claim exists in this mode.
        if self.participation==0.:return math.inf,None,None
        stamp=int(now.timestamp());dates,caps=self.data[pair]
        index=int(np.searchsorted(dates,stamp,side='right'))-1
        if index<0:return 0.,None,'insufficient_completed_history'
        known=int(dates[index])
        if stamp-known>=3600:return 0.,known,'missing_latest_completed_hour'
        cap=float(caps[index])
        if not math.isfinite(cap) or cap<=0:return 0.,known,'invalid_or_incomplete_24h_volume'
        return cap,known,None


def limits(market):
    minima=[0.];maxima=[math.inf];cost_min=[0.];cost_max=[math.inf]
    for name in ('amount','market'):
        entry=market.get('limits',{}).get(name) or {}
        if entry.get('min') is not None:minima.append(float(entry['min']))
        if entry.get('max') is not None:maxima.append(float(entry['max']))
    cost=market.get('limits',{}).get('cost') or {}
    if cost.get('min') is not None:cost_min.append(float(cost['min']))
    if cost.get('max') is not None:cost_max.append(float(cost['max']))
    for item in market.get('info',{}).get('filters',[]):
        kind=item.get('filterType')
        if kind in ('LOT_SIZE','MARKET_LOT_SIZE'):
            if float(item.get('minQty',0))>0:minima.append(float(item['minQty']))
            if float(item.get('maxQty',0))>0:maxima.append(float(item['maxQty']))
        if kind in ('MIN_NOTIONAL','NOTIONAL'):
            value=float(item.get('notional',item.get('minNotional',0)) or 0.)
            if value>0:cost_min.append(value)
            if float(item.get('maxNotional',0) or 0)>0:cost_max.append(float(item['maxNotional']))
    return max(minima),min(maxima),max(cost_min),min(cost_max)


def bounded_stake(*,attempted_stake,rate,leverage,capacity,min_stake,max_stake,
                  wallet_available,market,amount_floor):
    values=(attempted_stake,rate,leverage,capacity,min_stake,max_stake,wallet_available)
    if not all(math.isfinite(float(x)) for x in values) or rate<=0 or leverage<=0:
        raise ValueError('Invalid capacity budget inputs')
    min_q,max_q,min_cost,max_cost=limits(market)
    allowed_stake=max(0.,min(attempted_stake,max_stake,wallet_available))
    raw=min((allowed_stake/rate)*leverage,capacity/rate,max_q,max_cost/rate)
    quantity=float(amount_floor(max(0.,raw)))
    if quantity>raw+max(1e-12,raw*1e-12):raise ValueError('Amount precision rounded upward')
    notional=quantity*rate;stake=notional/leverage
    reason=None
    if quantity<=0:reason='zero_after_precision'
    elif quantity<min_q:reason='below_market_quantity_minimum'
    elif notional<min_cost:reason='below_market_cost_minimum'
    elif stake<min_stake:reason='below_native_minimum_stake'
    record={'attempted_stake':attempted_stake,'attempted_quantity':(attempted_stake/rate)*leverage,
            'raw_capped_quantity':raw,'capped_quantity':quantity,'capacity_notional':capacity,
            'rate':rate,'leverage':leverage,'minimum_stake':min_stake,'maximum_stake':max_stake,
            'wallet_available':wallet_available,'minimum_quantity':min_q,
            'maximum_quantity':max_q if math.isfinite(max_q) else None,
            'minimum_cost':min_cost,'maximum_cost':max_cost if math.isfinite(max_cost) else None,
            'capped_notional':notional,'rejection_reason':reason}
    if reason:return 0.,record
    # Native converts stake -> quantity again. Adjacent float adjustment keeps
    # this exact floored quantity, never authorizes the next quantity increment.
    safe=stake
    for _ in range(8):
        native_q=float(amount_floor(safe/rate*leverage))
        if native_q>=quantity:break
        safe=math.nextafter(safe,math.inf)
    if native_q!=quantity or quantity*rate>capacity+max(1e-10,capacity*1e-12):
        raise ValueError('Native quantity roundtrip exceeds frozen capacity')
    record['native_roundtrip_quantity']=native_q
    return safe,record


def install(config,metadata,output,backtesting_class=None,capacity_lookup=None):
    fraction=float(config.get('research_capacity_participation',0.))
    if fraction==0:
        def save_disabled():
            (Path(output)/'capacity_events.json').write_text(json.dumps({
                'mode':'disabled_live_sizing','events':[],
                'same_minute_filled_entry_notional':[],
                'limitation':'No research turnover cap; native wallet/tier and strategy risk controls remain. This is not a liquidity fill guarantee.'},indent=2)+'\n')
        save_disabled()
        return {'events':[],'restore':lambda:None,'save':save_disabled}
    if fraction!=.05:raise ValueError('Only frozen .05 participation supported')
    from freqtrade.optimize.backtesting import Backtesting, DATE_IDX
    cls=backtesting_class or Backtesting;output=Path(output)
    lookup=capacity_lookup or HistoricalCapacity.from_directory(Path(config['datadir'])/'futures',
                           config['exchange']['pair_whitelist'],fraction)
    originals={name:getattr(cls,name) for name in ['_enter_trade','get_valid_entry_price_and_stake','_process_exit_order']}
    events=[];contexts={};minute_totals=defaultdict(float)

    def valid(self,pair,row,propose_rate,stake_amount,direction,current_time,entry_tag,trade,
              order_type,price_precision,precision_mode_price):
        native=originals['get_valid_entry_price_and_stake'](self,pair,row,propose_rate,stake_amount,direction,
                    current_time,entry_tag,trade,order_type,price_precision,precision_mode_price)
        rate,stake,leverage,minimum=native
        ctx=contexts.get(id(self))
        if ctx is None:raise RuntimeError('Capacity budget called without matching entry context')
        actual_rate=ctx['requested_rate'] or rate
        attempted=ctx['requested_stake'] if ctx['requested_stake'] else stake
        # Replacements cannot resurrect a zero native validation or exceed its
        # wallet/tier/strategy result by applying requested_stake afterwards.
        attempted=min(float(attempted),float(stake))
        if stake<=0 or leverage<=0:
            ctx['rejection_reason']='native_stake_validation';return native[0],0.,native[2],native[3]
        floor=self.exchange.get_min_pair_stake_amount(pair,actual_rate,-.05 if trade is None else 0.,leverage=leverage) or 0.
        ceiling=self.exchange.get_max_pair_stake_amount(pair,actual_rate,leverage=leverage)
        capped,details=bounded_stake(attempted_stake=attempted,rate=actual_rate,leverage=leverage,
            capacity=ctx['capacity_notional'],min_stake=max(float(minimum or 0.),float(floor)),
            max_stake=float(ceiling),wallet_available=float(self.wallets.get_available_stake_amount()),
            market=metadata['markets'][pair],amount_floor=lambda q:self.exchange.amount_to_contract_precision(pair,q))
        ctx.update(details,native_validated_stake=stake,requested_stake_before_capacity=ctx['requested_stake'])
        return rate,capped,leverage,max(float(minimum or 0.),float(floor))

    def enter(self,pair,row,direction,stake_amount=None,trade=None,
              requested_rate=None,requested_stake=None,entry_tag1=None):
        now=row[DATE_IDX]
        if hasattr(now,'to_pydatetime'):now=now.to_pydatetime()
        cap,known,error=lookup.at(pair,now)
        ctx={'event':'capacity_entry_attempt','timestamp':int(now.timestamp()),'pair':pair,
             'direction':direction,'adjustment':trade is not None,'trade_id':trade.id if trade is not None else None,
             'requested_rate':requested_rate,'requested_stake':requested_stake,
             'capacity_notional':cap,'latest_hour_available':known,'rejection_reason':error,
             'parent_confirm_called':False,'parent_confirm_allowed':None,'order_created':False,'filled':False}
        if error:
            events.append(ctx);return trade
        previous=contexts.get(id(self));contexts[id(self)]=ctx
        old_confirm=self.strategy.confirm_trade_entry
        had_instance='confirm_trade_entry' in self.strategy.__dict__
        instance_value=self.strategy.__dict__.get('confirm_trade_entry')
        def confirm(*args,**kwargs):
            ctx['parent_confirm_called']=True
            try:allowed=old_confirm(*args,**kwargs)
            except Exception as exc:
                ctx['parent_confirm_error']=repr(exc);raise
            ctx['parent_confirm_allowed']=bool(allowed)
            if not allowed:ctx['rejection_reason']='parent_confirm_rejected'
            return allowed
        before={id(o) for o in trade.orders} if trade is not None else set()
        self.strategy.confirm_trade_entry=confirm
        try:
            # requested_rate stays native, including its initial-vs-adjustment
            # classification. requested_stake is already budgeted by valid().
            result=originals['_enter_trade'](self,pair,row,direction,stake_amount,trade,
                                             requested_rate=requested_rate,requested_stake=None,
                                             entry_tag1=entry_tag1)
            if result is not None:
                new=[o for o in result.orders if id(o) not in before and o.ft_order_side==result.entry_side]
                ctx['order_created']=bool(new)
                ctx['orders']=[{'order_id':o.id,'quantity':float(o.safe_amount),'price':float(o.safe_price),
                                'filled':float(o.filled or 0.),'notional':float(o.safe_amount)*float(o.safe_price)} for o in new]
                ctx['filled']=any(o.filled for o in new)
                for order in new:
                    if float(order.safe_amount)*float(order.safe_price)>cap+max(1e-10,cap*1e-12):
                        raise RuntimeError('Actual native entry exceeded capacity budget')
                    if order.filled:minute_totals[(int(now.timestamp()),pair)]+=float(order.filled)*float(order.safe_price)
            if not ctx['order_created'] and not ctx.get('rejection_reason'):
                ctx['rejection_reason']='native_no_order_created'
            return result
        except Exception as exc:
            ctx['execution_error']=repr(exc);raise
        finally:
            if had_instance:self.strategy.confirm_trade_entry=instance_value
            else:del self.strategy.confirm_trade_entry
            if previous is None:contexts.pop(id(self),None)
            else:contexts[id(self)]=previous
            events.append(ctx)

    def process_exit(self,order,trade,current_time,row,pair):
        was_open=bool(order.ft_is_open)
        result=originals['_process_exit_order'](self,order,trade,current_time,row,pair)
        if was_open and not order.ft_is_open:
            cap,known,error=lookup.at(pair,current_time)
            notional=float(order.safe_amount)*float(order.safe_price)
            events.append({'event':'capacity_exit_diagnostic','timestamp':int(current_time.timestamp()),
                           'pair':pair,'trade_id':trade.id,'order_id':order.id,'capacity_notional':cap,
                           'latest_hour_available':known,'history_error':error,'notional':notional,
                           'exceeds_proxy':notional>cap,'exit_restricted':False})
        return result
    cls.get_valid_entry_price_and_stake=valid;cls._enter_trade=enter;cls._process_exit_order=process_exit
    def save():
        result={'events':events,'same_minute_filled_entry_notional':[{'timestamp':stamp,'pair':pair,'notional':value}
                 for (stamp,pair),value in sorted(minute_totals.items())],
                'limitation':'Per-order 5% of past 24h average minute quote; no orderbook fill guarantee or aggregate-minute cap.'}
        (output/'capacity_events.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    atexit.register(save)
    return {'events':events,'save':save,'restore':lambda:[setattr(cls,name,fn) for name,fn in originals.items()]}
