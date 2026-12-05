"""Regression checks for the frozen V2 short within the shared four-strategy wallet."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from ccxt import TICK_SIZE
from freqtrade.persistence import LocalTrade, Trade

from replay_four import HERE
from H04ShortV2Portfolio import H04ShortV2Portfolio, ShortSlot
from WeaknessRetestShort import WeaknessRetestShort


NOW = pd.Timestamp('2025-05-01', tz='UTC')
PAIR = 'ETH/USDT:USDT'


def new_owner():
    owner = object.__new__(H04ShortV2Portfolio)
    child = WeaknessRetestShort({'runmode':'backtest','fee':.0008})
    owner.wallets = SimpleNamespace(get_total_stake_amount=lambda:3000.)
    child.wallets = owner.wallets
    owner.rotation = SimpleNamespace(strategy=child, candidates={}, plans={}, selected={})
    return owner


@pytest.mark.parametrize('code,price',[('Q',97.6),('W',95.5)])
def test_only_short_uses_the_child_target(code,price):
    owner = new_owner()
    owner.minimal_roi = {0:1000.}
    owner.use_custom_roi = False
    tag = 'cs1|0.03|100|1.2|2000|'+code
    trade = LocalTrade(pair=PAIR, open_rate=100., amount=2., stake_amount=20., is_short=True, open_date=NOW,
                       leverage=10., price_precision=.01, precision_mode_price=TICK_SIZE, enter_tag=tag,
                       fee_open=.0008, fee_close=.0008)
    trade.recalc_open_trade_value()
    step, roi = owner.min_roi_reached_entry(trade,12,NOW)
    assert step == 12 and roi == pytest.approx(trade.calc_profit_ratio(price))
    assert owner._component(tag) == 'rotation'
    for other in ('bo_v9_s4_long','grid_box_long','recovery_long'):
        trade.enter_tag = other
        assert owner.min_roi_reached_entry(trade,12,NOW) == (0,1000.)


def test_recovery_watchlist_reads_only_last_closed_hour():
    owner = new_owner()
    slot = object.__new__(ShortSlot)
    stamp = int(NOW.timestamp())
    slot.book = {'times':np.array([stamp-3600,stamp,stamp+3600])}
    slot.assets = {PAIR:0}
    slot.signals = {'entry_short':np.array([[False],[True],[False]])}
    owner.rotation = slot
    assert not owner._rotation_watch(PAIR,NOW+pd.Timedelta(minutes=59))
    assert owner._rotation_watch(PAIR,NOW+pd.Timedelta(hours=1))
    assert not owner._rotation_watch(PAIR,NOW+pd.Timedelta(hours=2))


def test_native_budget_respects_shared_capacity_and_short_slot(monkeypatch):
    owner = new_owner()
    child = owner.rotation
    tag = 'cs1|0.03|100|1.2|2000|W'
    child.candidates[int(NOW.timestamp())] = {PAIR:tag}
    owner._capacity = lambda *args,**kwargs:75.
    owner._headroom_remaining = lambda pair:9.
    owner.dp = SimpleNamespace(_exchange=SimpleNamespace(amount_to_contract_precision=lambda pair,q:np.floor(q*10)/10))
    opened = []
    monkeypatch.setattr(Trade,'get_trades_proxy',staticmethod(lambda **kwargs:opened))
    args = (PAIR,NOW,100.,750.,1.,1000.,10.,tag,'short')
    result = owner.custom_stake_amount(*args)
    assert result == pytest.approx(75.)
    assert owner._rotation_choice(NOW,PAIR,100.)['amount'] == 7.5
    assert owner._rotation_choice(NOW+pd.Timedelta(hours=1),PAIR,100.) is None
    opened.append(SimpleNamespace(enter_tag=tag,pair='OTHER/USDT:USDT'))
    assert owner.custom_stake_amount(*args)==0.
    opened[0]=SimpleNamespace(enter_tag='recovery_long',pair=PAIR)
    assert owner.custom_stake_amount(*args)==0.
