"""Version-scoped native order lifecycle, durable client IDs and stop ACKs."""
from datetime import datetime,timezone
from functools import wraps
import copy
import logging
import math
import uuid
from freqtrade.persistence import Order,Trade
from .actual_order_sizing import bindings
from . import stop_sync

LOGGER=logging.getLogger(__name__)

class EntryExpiredBeforeSubmission(Exception):
    """An approved request expired locally; no exchange request was sent."""

def record_for(strategy,identity):
    rows=[r for r in strategy.journal['orders'] if r['id']==identity]
    if len(rows)!=1:raise ValueError('Submission identity absent/ambiguous')
    return rows[0]

def validate_response(record,row):
    if (row.get('symbol')!=record['pair'] or row.get('side')!=('sell' if record['side']=='short' else 'buy')
        or str(row.get('type','')).lower()!='market' or row.get('reduceOnly') in (True,'true','TRUE')
        or row.get('clientOrderId')!=record['client_id']
        or float(row.get('timestamp') or 0)<record['submitted_ms']-2000
        or not 0<float(row.get('amount') or 0)<=record['quantity']*(1+1e-10)):
        raise ValueError('Recovered order does not match durable request')

def recover(engine):
    """GET an uncertain client ID; never resend or invent fills on a timeout."""
    s=engine.strategy
    for record in list(s.unresolved()):
        try:
            if engine.config.get('dry_run'):
                if not record.get('exchange_order_id'):return False
                row=engine.exchange.fetch_order(record['exchange_order_id'],record['pair'])
            else:
                raw=engine.exchange._api.fetch_order(None,record['pair'],params={'origClientOrderId':record['client_id']})
                row=engine.exchange._order_contracts_to_amount(raw);validate_response(record,row)
            identity=str(row['id']);record['exchange_order_id']=identity;s._save_journal()
            if row.get('status') in {'canceled','cancelled','expired','rejected'} and not float(row.get('filled') or 0):
                record['phase']='rejected';s._save_journal();continue
            found=[t for t in Trade.get_trades_proxy() if any(str(o.order_id)==identity for o in t.orders)]
            if len(found)>1:raise ValueError('Order bound to multiple trades')
            trade=found[0] if found else None
            if trade is None and record['kind']=='addition':
                opened=[t for t in Trade.get_trades_proxy(is_open=True) if t.id==record['trade_id']]
                if len(opened)!=1:raise ValueError('Addition has no unique open trade')
                trade=opened[0]
                fees=engine.exchange.get_funding_fees(pair=trade.pair,amount=trade.amount,is_short=trade.is_short,open_date=trade.date_last_filled_utc)
                trade.set_funding_fees(fees)
            if trade is None:
                # Native Trade/Order objects are constructed only from the exact
                # exchange GET response; update_trade_state owns actual fills.
                pair=record['pair'];rate=float(row.get('average') or row.get('price') or record['rate'])
                fee=engine.exchange.get_fee(symbol=pair,taker_or_maker='taker')
                trade=Trade(pair=pair,base_currency=engine.exchange.get_pair_base_currency(pair),
                    stake_currency=engine.config['stake_currency'],stake_amount=record['quantity']*record['rate']/record['leverage'],
                    amount=0.,amount_requested=record['quantity'],is_open=True,fee_open=fee,fee_close=fee,
                    open_rate=rate,open_rate_requested=record['rate'],
                    open_date=datetime.fromtimestamp(row['timestamp']/1000,timezone.utc),exchange=engine.exchange.id,
                    strategy=s.get_strategy_name(),enter_tag=record['tag'],timeframe=60,leverage=record['leverage'],
                    is_short=record['side']=='short',trading_mode=engine.trading_mode,funding_fees=0.,
                    amount_precision=engine.exchange.get_precision_amount(pair),price_precision=engine.exchange.get_precision_price(pair),
                    precision_mode=engine.exchange.precisionMode,precision_mode_price=engine.exchange.precision_mode_price,
                    contract_size=engine.exchange.get_contract_size(pair))
                trade.adjust_stop_loss(rate,s.stoploss,initial=True)
            if not any(str(o.order_id)==identity for o in trade.orders):
                order=Order.parse_from_ccxt_object(row,trade.pair,trade.entry_side,record['quantity'],record['rate'])
                order.ft_order_tag=record['tag'];trade.orders.append(order)
                Trade.session.add(trade);Trade.commit()
            record['trade_id']=trade.id;s._save_journal()
            engine.update_trade_state(trade,identity,row)
            stop_sync.finish_partial_entry(engine,trade)
            if trade.is_open and not trade.has_open_orders:stop_sync.ensure(engine,trade)
            # A known still-open market order remains pending and occupies the
            # sole slot; subsequent iterations reconcile it without resubmission.
            if record['phase'] not in {'filled','filled_guarded'}:return False
        except Exception as e:
            s.log('order_recovery_pending',client_id=record['client_id'],error=repr(e))
            return False
    return True

def install(strategy):
    from freqtrade.freqtradebot import FreqtradeBot
    strategy.structural_execution_enabled=True
    if getattr(FreqtradeBot.execute_entry,'_structural_c',False):return
    original_entry=FreqtradeBot.execute_entry
    original_fill=FreqtradeBot._update_trade_after_fill
    original_cancel=FreqtradeBot.cancel_stoploss_on_exchange
    original_manage=FreqtradeBot.manage_trade_stoploss_orders
    original_create_stop=FreqtradeBot.create_stoploss_order
    original_handle=FreqtradeBot.handle_trade
    original_enter_positions=FreqtradeBot.enter_positions

    def enabled(engine):return bool(getattr(engine.strategy,'structural_execution_enabled',False))

    @wraps(original_cancel)
    def cancel(engine,trade,*args,**kwargs):
        if enabled(engine) and getattr(engine,'_structural_preserve_stop',None) is trade and trade.is_open:return trade
        return original_cancel(engine,trade,*args,**kwargs)

    @wraps(original_fill)
    def filled(engine,trade,order,send_msg):
        if not enabled(engine) or not stop_sync.campaign(engine.strategy,trade) or order.ft_order_side!=trade.entry_side:
            return original_fill(engine,trade,order,send_msg)
        previous=getattr(engine,'_structural_preserve_stop',None);engine._structural_preserve_stop=trade
        try:result=original_fill(engine,trade,order,send_msg)
        finally:engine._structural_preserve_stop=previous
        if trade.is_open and not trade.has_open_orders:stop_sync.ensure(engine,trade)
        return result

    @wraps(original_entry)
    def entry(engine,pair,stake_amount,price=None,*,is_short=False,ordertype=None,enter_tag=None,trade=None,mode='initial',leverage_=None):
        if not enabled(engine) or not str(trade.enter_tag if trade is not None else enter_tag or '').startswith('bo_rebuild_'):
            return original_entry(engine,pair,stake_amount,price,is_short=is_short,ordertype=ordertype,enter_tag=enter_tag,trade=trade,mode=mode,leverage_=leverage_)
        s=engine.strategy;s._entry_transport=None
        if trade is not None:
            if mode!='pos_adjust' or enter_tag!='rebuild_confirmed' or not recover(engine) or not stop_sync.ensure(engine,trade):return False
            now=datetime.now(timezone.utc)
            rate=float(price or engine.exchange.get_rate(pair,side='entry',is_short=is_short,refresh=True))
            minimum=engine.exchange.get_min_pair_stake_amount(pair,rate,s.stoploss,trade.leverage)
            maximum=engine.wallets.get_available_stake_amount()
            check=s.adjust_trade_position(trade,now,rate,trade.calc_profit_ratio(rate),minimum,maximum,
                rate,rate,trade.calc_profit_ratio(rate),trade.calc_profit_ratio(rate))
            if not check or stake_amount>check[0]*(1+1e-10):return False
            quantity=engine.exchange.amount_to_contract_precision(pair,stake_amount/rate*trade.leverage)
            record=dict(id=uuid.uuid4().hex,client_id='sc'+uuid.uuid4().hex[:28],kind='addition',phase='approved',
                pair=pair,side='short' if is_short else 'long',tag=enter_tag,quantity=float(quantity),rate=rate,
                leverage=float(trade.leverage),approved_at=now.timestamp(),plan=copy.deepcopy(trade.get_custom_data('rebuild_plan')),
                trade_id=trade.id)
            s.journal['orders'].append(record);s._save_journal();s._entry_transport=record['id'];price=rate
        elif mode!='initial' or s.unresolved():return False
        create=engine.exchange.create_order;params=engine.exchange._get_params

        def tagged_params(side,ordertype,leverage,reduceOnly,time_in_force='GTC'):
            value=params(side,ordertype,leverage,reduceOnly,time_in_force)
            if not reduceOnly and ordertype=='market':
                record=record_for(s,s._entry_transport)
                value=dict(value,newClientOrderId=record['client_id'])
            return value

        def submitted(**opts):
            record=record_for(s,s._entry_transport)
            if (record['phase']!='approved' or opts['pair']!=record['pair'] or opts['reduceOnly']
                or opts['side']!=('sell' if record['side']=='short' else 'buy') or opts['ordertype']!='market'
                or not 0<opts['amount']<=record['quantity']*(1+1e-10)
                or not math.isclose(opts['rate'],record['rate'],rel_tol=1e-10)):
                raise ValueError('Native request differs from durable admission')
            def check_deadline():
                if record['kind']!='initial':return
                age=datetime.now(timezone.utc).timestamp()-record['plan']['source_available']
                if not 0<=age<=30:
                    record.update(phase='rejected',reason='expired_before_submission',request_sent=False)
                    s._save_journal();s.log('entry_expired_before_submission',pair=record['pair'],age_seconds=age)
                    raise EntryExpiredBeforeSubmission()
            check_deadline()
            record.update(phase='submitting',submitted_ms=int(datetime.now(timezone.utc).timestamp()*1000));s._save_journal()
            # Durable journal writes can themselves cross the entry deadline.
            # Recheck before calling transport, never resend an uncertain order.
            check_deadline()
            try:
                with bindings(engine.exchange,_get_params=tagged_params):row=create(**opts)
            except Exception:
                record['phase']='uncertain';s._save_journal();raise
            record.update(phase='acknowledged',exchange_order_id=str(row['id']))
            # Return an accepted response to native bookkeeping even when disk
            # fails now: the pre-request client ID is already durable.
            try:s._save_journal()
            except Exception:LOGGER.exception('Accepted order journal write failed')
            return row

        previous=getattr(engine,'_structural_preserve_stop',None);engine._structural_preserve_stop=trade
        try:
            with bindings(engine.exchange,create_order=submitted):
                result=original_entry(engine,pair,stake_amount,price,is_short=is_short,ordertype=ordertype,
                    enter_tag=enter_tag,trade=trade,mode=mode,leverage_=leverage_)
        except EntryExpiredBeforeSubmission:
            result=False
        finally:engine._structural_preserve_stop=previous
        if s._entry_transport:
            record=record_for(s,s._entry_transport)
            if record['phase']=='approved':record['phase']='rejected';s._save_journal()
        for held in Trade.get_trades_proxy(pair=pair,is_open=True):
            stop_sync.finish_partial_entry(engine,held)
            if not held.has_open_orders:stop_sync.ensure(engine,held)
        return result

    @wraps(original_manage)
    def managed(engine,trade,orders):
        if enabled(engine) and stop_sync.campaign(engine.strategy,trade):return stop_sync.ensure(engine,trade,orders)
        return original_manage(engine,trade,orders)

    @wraps(original_create_stop)
    def created_stop(engine,trade,stop_price):
        if enabled(engine) and stop_sync.campaign(engine.strategy,trade):return stop_sync.ensure(engine,trade)
        return original_create_stop(engine,trade,stop_price)

    @wraps(original_handle)
    def handled(engine,trade):
        # Unknown entry status forbids exposure increases, never exit handling.
        if enabled(engine):recover(engine)
        return original_handle(engine,trade)

    @wraps(original_enter_positions)
    def enter_positions(engine):
        if not enabled(engine):return original_enter_positions(engine)
        if not recover(engine):return 0
        target=engine.strategy.priority_target(datetime.now(timezone.utc));old=engine.active_pair_whitelist
        if target and target['pair'] in old:engine.active_pair_whitelist=[target['pair']]+[p for p in old if p!=target['pair']]
        try:return original_enter_positions(engine)
        finally:engine.active_pair_whitelist=old

    entry._structural_c=True
    FreqtradeBot.execute_entry=entry
    FreqtradeBot._update_trade_after_fill=filled
    FreqtradeBot.cancel_stoploss_on_exchange=cancel
    FreqtradeBot.manage_trade_stoploss_orders=managed
    FreqtradeBot.create_stoploss_order=created_stop
    FreqtradeBot.handle_trade=handled
    FreqtradeBot.enter_positions=enter_positions
