import asyncio
import pytest
from freqtrade.exceptions import TemporaryError
from h04_priority_four.public_budget import PublicCandleBudget


def test_public_budget_uses_rolling_window_and_does_not_sleep():
    clock=[100.]
    budget=PublicCandleBudget(clock=lambda:clock[0],allowance=3)
    budget.reserve(2)
    clock[0]=159.99
    with pytest.raises(TemporaryError):budget.reserve(2)
    clock[0]=160.
    budget.reserve(3)
    with pytest.raises(TemporaryError):budget.reserve(1)


def test_concurrent_public_requests_are_bounded_and_failure_releases_slot():
    async def run():
        budget=PublicCandleBudget(allowance=600,concurrency=3)
        active=0;peak=0
        async def request():
            nonlocal active,peak
            active+=1;peak=max(peak,active)
            await asyncio.sleep(.001)
            active-=1
            return 'closed candles'
        values=await asyncio.gather(*(budget.fetch(request,1) for _ in range(30)))
        assert values==['closed candles']*30 and peak==3
        async def failure():raise RuntimeError('read failed')
        with pytest.raises(RuntimeError):await budget.fetch(failure,1)
        assert await budget.fetch(request,1)=='closed candles'
        assert sum(w for _,w in budget.reads)==160
    asyncio.run(run())
