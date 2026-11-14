"""Preserve a planned lot through both native stake-to-quantity expressions."""
import math


def representable_stake(quantity, rate, leverage, minimum, maximum, round_down):
    values=(quantity,rate,leverage,minimum,maximum)
    if not all(math.isfinite(float(x)) for x in values) or min(quantity,rate,leverage)<=0:
        return 0.,0.
    if maximum<=0 or minimum>maximum:
        return 0.,0.
    # Preserve the strategy's existing wallet/risk admission. Only repair a
    # boundary roundtrip, not an unrelated material wallet-budget mismatch.
    if quantity*rate/leverage>maximum+max(1e-12,abs(maximum)*1e-12):
        return 0.,0.
    target=float(round_down(quantity))
    for _ in range(8):
        if target<=0:return 0.,0.
        stake=min(target*rate/leverage*(1+1e-12),maximum)
        if stake<minimum:return 0.,0.
        a=float(round_down(stake/rate*leverage))
        b=float(round_down(stake*leverage/rate))
        if a==target and b==target:
            return stake,target
        # Never authorize extra margin or an additional lot. If the exact cap
        # cannot represent the intended quantity, use the next smaller lot.
        smaller=float(round_down(math.nextafter(target,0.)))
        target=min(smaller,a,b)
    raise ValueError('Quantity/stake roundtrip did not converge')


def resize_choice(choice, quantity):
    old=float(choice['amount'])
    if not 0<quantity<=old:raise ValueError('A quantity repair may only reduce risk')
    if quantity==old:return choice
    choice['amount']=quantity
    for field in ('actual_stop_risk','risk_multiplier'):
        if field in choice:choice[field]*=quantity/old
    return choice


def fit_choice(choice, current_time, rate, leverage, minimum, maximum, round_down):
    original=float(choice['amount'])
    stake,quantity=representable_stake(original,rate,leverage,float(minimum or 0.),float(maximum),round_down)
    if stake<=0:return 0.
    if quantity!=original:
        resize_choice(choice,quantity)
        choice['_quantity_roundtrip']=dict(original_quantity=original,quantity=quantity,
            rate=rate,leverage=leverage,signal_hour=int(current_time.timestamp())//3600)
    return stake


def confirmation_choice(chosen, planned, current_time, rate):
    """A refreshed live choice must pass its original ranking and eligibility.

Only carry the lot repair forward when the refreshed choice is the same
pair/side/price/leverage/stop plan and same pre-repair quantity in this hour.
Changed signals or plans still fail the parent's quantity confirmation.
"""
    if not chosen or not planned:return chosen
    record=planned.get('_quantity_roundtrip')
    if not record:return chosen
    if (record['signal_hour']==int(current_time.timestamp())//3600
            and rate==record['rate'] and chosen.get('rate')==rate
            and chosen.get('leverage')==record['leverage']
            and chosen.get('pair')==planned.get('pair')
            and chosen.get('side')==planned.get('side')
            and chosen.get('plan')==planned.get('plan')
            and chosen['amount']==record['original_quantity']):
        resize_choice(chosen,record['quantity'])
        chosen['_quantity_roundtrip']=dict(record)
    return chosen
