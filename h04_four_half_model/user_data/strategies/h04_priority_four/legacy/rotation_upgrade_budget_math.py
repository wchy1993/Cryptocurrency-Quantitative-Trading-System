"""Trailing-only signal labels and strictly prior same-side budget normalization."""
import math
import numpy as np
import pandas as pd

def consensus_arrays(book,signals,slots,hours=72):
    roc=pd.DataFrame(book['close']).pct_change(hours,fill_method=None).to_numpy()
    result={}
    for side,label in [(1,'long'),(-1,'short')]:
        valid=np.isfinite(signals['score_'+label])
        score=np.where(valid,side*roc/np.maximum(book['sigma48']*np.sqrt(hours),1e-8),-np.inf)
        score=np.where(np.isfinite(score),score,-np.inf)
        order=np.argsort(-score,axis=1,kind='stable');rank=np.empty_like(order)
        rank[np.arange(len(rank))[:,None],order]=np.arange(rank.shape[1])
        signed=side*roc
        weight=np.where(valid & (rank<slots) & (signed>0),1.,.5)
        result[label]={'rank':rank,'signed_roc':signed,'weight':weight}
    return result

def prior_budget(observations,now,side,days,raw):
    lower=now-days*86400
    past=[o for o in observations if o['side']==side and lower<=o['opened']<now]
    mean=(6*.75+sum(o['raw'] for o in past))/(6+len(past))
    return raw/mean,mean,past

def bounded_amount(requested,rate,market,notional_cap,round_down):
    assert rate>0 and math.isfinite(requested) and requested>=0
    limits=market.get('limits',{});caps=[float(notional_cap)/rate]
    cap=limits.get('amount',{}).get('max')
    if cap is not None:caps.append(float(cap))
    for rule in market.get('info',{}).get('filters',[]):
        if rule.get('filterType') in {'LOT_SIZE','MARKET_LOT_SIZE'}:
            cap=float(rule.get('maxQty') or 0.)
            if cap>0:caps.append(cap)
    limit=max(0.,min(caps));amount=float(round_down(min(requested,limit)))
    assert amount<=min(requested,limit)*(1+1e-9)+1e-10
    if amount<float(limits.get('amount',{}).get('min') or 0.) or amount*rate<float(limits.get('cost',{}).get('min') or 0.):amount=0.
    return amount,limit

def scale_choice_once(chosen,multiplier,bound):
    if '_consensus_original_amount' in chosen:return False
    chosen['_consensus_original_amount']=chosen['amount']
    chosen['amount'],chosen['_consensus_quantity_cap']=bound(chosen['amount']*multiplier)
    chosen['_consensus_requested_multiplier']=multiplier
    # Record effective risk while preserving the underlying directional factor.
    chosen['_consensus_original_risk_factor']=chosen['risk_multiplier']
    chosen['risk_multiplier']*=chosen['amount']/chosen['_consensus_original_amount']
    return True
