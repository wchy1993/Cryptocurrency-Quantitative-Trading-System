"""New-long allocation only; separate causal minute-equity high-water mark.

The primary strategies' governor state is never changed by this observer.
Unfinished candles and future intraminute extremes are not observed.
"""
import json
import math


def drawdown_scale(equity, peak):
    if not all(math.isfinite(float(x)) for x in [equity,peak]) or min(equity,peak)<=0:
        return 0.
    ratio=float(equity)/float(peak)
    if ratio<=.80:return 0.
    if ratio>=.90:return 1.
    return (ratio-.80)/.10


class LongPortfolioRiskMixin:
    def _long_risk_enabled(self):
        config=getattr(self,'config',{})
        return (config.get('study_mode')=='three'
                and config.get('long_portfolio_policy','constant')=='drawdown')

    def _long_observe_equity(self,current_time):
        if not self._long_risk_enabled():
            return None
        stamp=int(current_time.timestamp())
        prior=getattr(self,'_long_risk_observation',None)
        assert prior is None or stamp>=prior['time'],'Risk observer clock moved backward'
        if prior is not None and prior['time']==stamp:
            return prior
        # No requested pair/rate: every open position is marked from the same
        # latest COMPLETED precision candle, through the frozen parent helper.
        equity,_,_,_=self._account(current_time)
        peak=max(float(getattr(self,'_long_risk_peak',3000.)),float(equity))
        self._long_risk_peak=peak
        observation=dict(time=stamp,equity=float(equity),peak=peak,
            drawdown=max(0.,1-float(equity)/peak),scale=drawdown_scale(equity,peak),
            price_knowledge='latest_completed_minute_per_open_pair')
        self._long_risk_observation=observation
        if prior is None or peak>prior['peak']+1e-8:
            with (self.study_output/'long_risk_peaks.jsonl').open('a') as f:
                f.write(json.dumps(observation,allow_nan=False)+'\n')
        return observation

    def _long_entry_risk_scale(self,current_time):
        observation=self._long_observe_equity(current_time)
        if observation is None:
            return 1.
        with (self.study_output/'long_risk_entry_checks.jsonl').open('a') as f:
            f.write(json.dumps(observation,allow_nan=False)+'\n')
        return observation['scale']

    def bot_loop_start(self,current_time,**kwargs):
        result=super().bot_loop_start(current_time=current_time,**kwargs)
        self._long_observe_equity(current_time)
        return result

    def custom_exit(self,pair,trade,current_time,current_rate,current_profit,**kwargs):
        # The engine calls this for every active position at minute detail. It
        # observes peaks while a primary trade is open even if no new long is.
        self._long_observe_equity(current_time)
        return super().custom_exit(pair,trade,current_time,current_rate,current_profit,**kwargs)
