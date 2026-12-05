"""Choose requested leverage only if the original stop clears native liquidation buffer."""
def safe_leverage(requested, maximum, stop, side, clearance, boundary):
    attempts = []
    for value in sorted({min(requested, maximum), min(5., maximum)}, reverse=True):
        if value < 5.:
            continue
        price = boundary(value)
        okay = price is not None and side*(stop-price) > clearance
        attempts.append(dict(leverage=value, buffered_liquidation=price, passed=okay))
        if okay:
            return value, attempts
    return None, attempts
