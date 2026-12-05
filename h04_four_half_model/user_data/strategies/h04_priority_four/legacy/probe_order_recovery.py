"""Recover an ambiguous R2 addition by its durable Binance client order ID."""
import logging
from freqtrade.persistence import Order, Trade
from . import probe_stop_sync as protection

logger=logging.getLogger(__name__)
KEY='live_probe_submission'


def reconcile(engine, trade):
    state=trade.get_custom_data(KEY,{}) or {}
    if state.get('phase') not in {'submitting','uncertain'}:
        return True
    if engine.config.get('dry_run') or not state.get('client_order_id'):
        return False
    try:
        raw=engine.exchange._api.fetch_order(None,trade.pair,
            params={'origClientOrderId':state['client_order_id']})
        row=engine.exchange._order_contracts_to_amount(raw)
        if (row.get('clientOrderId')!=state['client_order_id'] or row.get('symbol')!=trade.pair
                or row.get('side')!=trade.entry_side or str(row.get('type','')).lower()!='market'
                or row.get('reduceOnly') in (True,'true','TRUE')
                or float(row.get('timestamp') or 0)<state['submitted_ms']-2000
                or not 0<float(row.get('amount') or 0)<=state['quantity']*(1+1e-10)):
            raise ValueError('Recovered addition does not match its exact submission')
        identity=str(row['id'])
        existing=next((o for o in trade.orders if o.order_id==identity),None)
        if existing is None:
            # The original native entry settles accrued funding immediately
            # before appending its order. Do that once for the adopted order.
            funding=engine.exchange.get_funding_fees(pair=trade.pair,amount=trade.amount,
                is_short=trade.is_short,open_date=trade.date_last_filled_utc)
            trade.set_funding_fees(funding)
            order=Order.parse_from_ccxt_object(row,trade.pair,trade.entry_side,state['quantity'],state['rate'])
            order.ft_order_tag='bo_probe_confirmed'
            trade.orders.append(order)
            Trade.commit()
        engine.update_trade_state(trade,identity,row)
        if row.get('status') in {'canceled','cancelled','expired','rejected'} and not float(row.get('filled') or 0):
            trade.set_custom_data(KEY,dict(state,phase='rejected',order_id=identity))
            Trade.commit()
        protection.finish_partial_entry(engine,trade)
        if trade.is_open and not trade.has_open_orders:
            return protection.ensure(engine,trade)
        return False
    except Exception:
        # Never resend an ambiguous addition or fabricate its fill. A later
        # native loop/restart retries only the GET for the same client ID.
        logger.exception('R2 submitted addition unresolved; no resubmission: trade=%s',trade.id)
        return False
