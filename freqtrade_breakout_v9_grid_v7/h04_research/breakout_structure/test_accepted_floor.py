"""Exercise the selected callbacks with closed-minute prices, exchange precision and added size."""
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from funded import PROJECT
from h04_accepted_floor import AcceptedFloorMixin


class Original:
    def custom_stoploss(self, *args, **kwargs):
        return self.original_ratio

    def custom_exit(self, *args, **kwargs):
        return self.original_reason


class Strategy(AcceptedFloorMixin, Original):
    original_ratio = .12
    original_reason = None


class Position:
    enter_tag = 'bo_rebuild_continuation_long'
    is_short = False
    open_rate = 100.
    fee_open = fee_close = .0013
    leverage = 2.

    def __init__(self):
        self.data = {'rebuild_plan': {'anchor':100.,'unit':5.,'opened':60}}

    def get_custom_data(self, key, default=None):
        return self.data.get(key,default)

    def set_custom_data(self, key, value):
        self.data[key]=value


def scenario():
    bot = Strategy()
    tape = np.zeros((6,5))
    tape[:,3] = [105.,106.,105.,99.,110.,110.]
    bot._cs08 = SimpleNamespace(_minutes=SimpleNamespace(arrays=lambda pair:(np.arange(60,361,60),tape)),
                                _round_stop=lambda pair,price,is_short:np.floor(price*100)/100)
    return bot,Position()


def clock(seconds):
    return datetime.fromtimestamp(seconds,tz=timezone.utc)


def test_closed_bars_fee_floor_and_market_gap():
    bot, trade = scenario()
    assert bot.custom_stoploss('X',trade,clock(239),106.,0,False) == bot.original_ratio
    assert 'h04_accepted_floor' not in trade.data
    ratio=bot.custom_stoploss('X',trade,clock(240),106.,0,False)
    expected=np.floor(((100*(1+.0013)+.15*5)/(1-.0013))*100)/100
    assert trade.get_custom_data('h04_accepted_floor') == expected
    assert ratio == pytest.approx(2*(1-expected/106))
    assert bot.custom_exit('X',trade,clock(300),99.,0) == 'h04_accepted_floor_crossed'
    bot.original_reason='structural_stop_crossed'
    assert bot.custom_exit('X',trade,clock(300),99.,0) == bot.original_reason


def test_never_widens_stop_or_touches_impulses_and_shorts():
    bot, trade = scenario()
    bot.original_ratio=.01
    assert bot.custom_stoploss('X',trade,clock(240),106.,0,False) == .01
    old=trade.data['h04_accepted_floor']
    trade.open_rate=102.
    raised=bot._accepted_stop('X',trade,clock(300))
    assert raised > old
    trade.open_rate=98.
    assert bot._accepted_stop('X',trade,clock(360)) == raised
    for tag,short in [('bo_v9_s4',False),('bo_rebuild_continuation_short',True)]:
        trade.enter_tag,trade.is_short=tag,short
        assert bot._accepted_stop('X',trade,clock(360)) is None

