"""Research candidates for portfolio coordination and completed-minute BO floors."""
import json
import math
import re
import pandas as pd
from freqtrade.strategy import Trade, stoploss_from_absolute
from .FourthRotationRespectResearchFreqtrade import FourthRotationRespectResearchFreqtrade
from .optimization_math import retention_floor, eligible_completed_minute, retention_parameters


class FourthOptimizedResearchFreqtrade(FourthRotationRespectResearchFreqtrade):
    OPT_KEY='research_portfolio_bo_retention_v1'

    def bot_start(self,**kwargs):
        self.optimization=dict(self.config['research_optimization'])
        quality_scale=float(self.optimization.get('bo_low_score_short_scale',1.))
        if not math.isfinite(quality_scale) or not 0<=quality_scale<=1:
            raise ValueError('Low-score short allocation must only reduce risk')
        self._opt_rejected=set()
        super().bot_start(**kwargs)

    def custom_stake_amount(self,pair,current_time,current_rate,proposed_stake,min_stake,
                            max_stake,leverage,entry_tag,side,**kwargs):
        inherited=super().custom_stake_amount(pair,current_time,current_rate,proposed_stake,
            min_stake,max_stake,leverage,entry_tag,side,**kwargs)
        scale=float(self.optimization.get('bo_low_score_short_scale',1.))
        score=re.match(r'^bo_v9_s(\d+)_',entry_tag or '')
        if scale==1 or side!='short' or score is None or not 0<int(score.group(1))<=2:
            return inherited
        original=float(inherited or 0.)
        if not math.isfinite(original) or original<=0:return 0.
        scaled=min(original*scale,float(max_stake))
        if scaled<float(min_stake or 0.):scaled=0.
        self._opt_log('bo_quality_stake_scale',pair=pair,time=current_time,entry_tag=entry_tag,
            side=side,original=original,scaled=scaled,scale=scale,min_stake=float(min_stake or 0.),max_stake=max_stake)
        return scaled

    def _opt_log(self,kind,**kwargs):
        with (self.study_output/'optimization_events.jsonl').open('a') as out:
            out.write(json.dumps(dict(event=kind,**kwargs),default=str,allow_nan=False)+'\n')

    def _recent_portfolio_returns(self,current_time):
        if not self.optimization.get('isolate_recovery_history',False):
            return super()._recent_portfolio_returns(current_time)
        closed=[]
        for trade in Trade.get_trades_proxy(is_open=False):
            if self.is_recovery(trade.enter_tag):continue
            close_time=self._trade_close_time(trade)
            value=self._v18_shadow_close_return(trade)
            if close_time is not None and close_time<=current_time and value is not None:
                closed.append((close_time,trade.id,value))
        closed.sort(key=lambda item:(item[0],item[1]))
        selected=closed[-self.PORTFOLIO_RECENT_WINDOW:]
        signature=(int(current_time.timestamp()),tuple(x[1] for x in selected))
        if getattr(self,'_opt_history_last',None)!=signature and hasattr(self,'study_output'):
            self._opt_history_last=signature
            self._opt_log('governor_retained_history',time=current_time,
                selected=[dict(closed_at=x[0],trade_id=x[1],value=x[2]) for x in selected])
        return tuple(x[2] for x in selected)

    def _box_ready(self,pair,current_time):
        if not super()._box_ready(pair,current_time):return False
        minimum=float(self.optimization.get('minimum_long_governor',0.))
        if minimum<=0:return True
        equity,_,_,_=self._account(current_time)
        self._peak_equity=max(self._peak_equity,equity)
        scale=self._portfolio_risk_scale(equity,current_time)*self._long_entry_risk_scale(current_time)
        if scale+1e-12>=minimum:return True
        key=(pair,int(current_time.timestamp()))
        if key not in self._opt_rejected:
            self._opt_rejected.add(key)
            self._opt_log('long_low_risk_admission',pair=pair,time=current_time,
                          scale=scale,minimum=minimum,equity=equity)
        return False

    def _opt_stop(self,pair,trade,current_time):
        if self._component(trade.enter_tag)!='breakout':return None
        profile=retention_parameters(self.optimization,trade.is_short)
        if profile is None or profile['activation_r']<=0:return None
        candle=self._latest_completed_precision_candle(pair,current_time)
        if candle is None:return None
        stamp=int(pd.Timestamp(candle['date']).timestamp())
        if not eligible_completed_minute(stamp,int(trade.open_date_utc.timestamp()),
                                          int(current_time.timestamp())):return None
        state=trade.get_custom_data(self.OPT_KEY,None)
        if state is None:state=dict(last_minute=0,peak_close=float(trade.open_rate),floor=None)
        if stamp<=state['last_minute']:return state['floor']
        side=-1 if trade.is_short else 1
        close=float(candle['close'])
        if not math.isfinite(close) or close<=0:raise ValueError('Invalid completed minute close')
        peak=min(state['peak_close'],close) if trade.is_short else max(state['peak_close'],close)
        floor=retention_floor(entry=float(trade.open_rate),
            unit_risk=float(trade.get_custom_data('initial_unit_risk',0.)),side=side,
            fee=.5*(float(getattr(trade,'fee_open',self.SIDE_COST))+float(getattr(trade,'fee_close',self.SIDE_COST))),
            peak_close=peak,**profile)
        previous=state['floor']
        if previous is not None:
            floor=previous if floor is None else min(previous,floor) if trade.is_short else max(previous,floor)
        if floor!=previous:
            self._opt_log('bo_retention_floor',trade_id=trade.id,pair=pair,time=current_time,
                          source_minute=stamp,source_available=stamp+60,peak_close=peak,
                          floor=floor,previous=previous,initial_unit_risk=trade.get_custom_data('initial_unit_risk',0.))
        trade.set_custom_data(self.OPT_KEY,dict(last_minute=stamp,peak_close=peak,floor=floor))
        return floor

    def custom_stoploss(self,pair,trade,current_time,current_rate,current_profit,after_fill,**kwargs):
        inherited=super().custom_stoploss(pair,trade,current_time,current_rate,current_profit,after_fill,**kwargs)
        floor=self._opt_stop(pair,trade,current_time)
        existing=float(getattr(trade,'stop_loss',0.) or 0.)
        if floor is not None and existing>0:
            floor=min(floor,existing) if trade.is_short else max(floor,existing)
        if floor is None or ((current_rate>=floor) if trade.is_short else (current_rate<=floor)):
            return inherited
        protected=abs(float(stoploss_from_absolute(floor,current_rate,
                                                   is_short=trade.is_short,leverage=trade.leverage)))
        if protected<=0:return inherited
        return protected if inherited is None else min(abs(float(inherited)),protected)

    def custom_exit(self,pair,trade,current_time,current_rate,current_profit,**kwargs):
        inherited=super().custom_exit(pair,trade,current_time,current_rate,current_profit,**kwargs)
        floor=self._opt_stop(pair,trade,current_time)
        if inherited is not None or floor is None:return inherited
        # A crossed floor exits at the current native quote, never at an old price.
        if (current_rate>=floor) if trade.is_short else (current_rate<=floor):
            return 'bo_completed_minute_retention_crossed'
        return None
