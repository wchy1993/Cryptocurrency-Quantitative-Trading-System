"""Bound public-candle bursts by rolling weight and in-flight request count."""
import asyncio
from collections import deque
import time

from freqtrade.exceptions import TemporaryError
from freqtrade.exchange.common import API_RETRY_COUNT


class PublicCandleBudget:
    # Binance publishes 2400 request weight/minute. Bound this adapter to1000,
    # including all native retries; synchronous order transport is untouched.
    def __init__(self, clock=time.monotonic, allowance=1000, concurrency=10):
        self.clock=clock
        self.allowance=allowance
        self.reads=deque()
        self.inflight=asyncio.Semaphore(concurrency)

    def reserve(self, weight):
        now=self.clock()
        while self.reads and self.reads[0][0]<=now-60:
            self.reads.popleft()
        if sum(value for _,value in self.reads)+weight>self.allowance:
            # Do not stall management of open positions while waiting for quota.
            raise TemporaryError('H04 public candle budget exhausted; retry on next refresh')
        self.reads.append((now,weight))

    async def fetch(self, operation, weight):
        async with self.inflight:
            # The wrapped native read can internally retry four times. Reserve
            # all five attempts upfront, even though successful reads need one.
            self.reserve(weight*(API_RETRY_COUNT+1))
            return await operation()
