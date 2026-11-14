"""A wall-clock boundary alone does not confirm the final REST candle."""
from freqtrade.enums import CandleType


def completed_hint(response,now_ms):
    pair,timeframe,kind,rows,hint=response
    duration={'1h':3_600_000,'15m':900_000}.get(timeframe)
    if kind!=CandleType.FUTURES or duration is None or not rows:return response
    # A cached response can still change close/volume after its nominal end.
    # Require the successor candle as confirmation, as native Binance handling
    # does. Even an elapsed final row remains provisional and must be dropped.
    return pair,timeframe,kind,rows,True
