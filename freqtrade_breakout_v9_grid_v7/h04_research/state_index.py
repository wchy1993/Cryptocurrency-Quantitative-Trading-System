"""Index Freqtrade's in-memory custom-data rows. Values still use native codecs."""
from collections import defaultdict
from contextlib import contextmanager

from freqtrade.persistence.custom_data import CustomDataWrapper


@contextmanager
def indexed_trade_state():
    original = CustomDataWrapper.get_custom_data
    previous, seen = None, 0
    by_trade, by_key = defaultdict(list), defaultdict(list)

    def lookup(*, trade_id, key=None):
        nonlocal previous, seen
        if CustomDataWrapper.use_db:
            return original(trade_id=trade_id, key=key)
        rows = CustomDataWrapper.custom_data
        if rows is not previous or len(rows) < seen:
            previous, seen = rows, 0
            by_trade.clear()
            by_key.clear()
        while seen < len(rows):
            row = rows[seen]
            by_trade[row.ft_trade_id].append(row)
            by_key[row.ft_trade_id, row.cd_key.casefold()].append(row)
            seen += 1
        hits = by_trade.get(trade_id, ()) if key is None else by_key.get((trade_id, key.casefold()), ())
        return [CustomDataWrapper._convert_custom_data(row) for row in hits]

    CustomDataWrapper.get_custom_data = staticmethod(lookup)
    try:
        yield
    finally:
        CustomDataWrapper.get_custom_data = staticmethod(original)
