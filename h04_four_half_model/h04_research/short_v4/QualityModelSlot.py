"""Route two frozen short policies to one native Freqtrade slot."""
from contextlib import contextmanager
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'short_v2_portfolio'))
from H04ShortV2Portfolio import H04ShortV2Portfolio, ShortSlot, is_v2
from WeaknessRetestShort import WeaknessRetestShort


class LiquidRejection(WeaknessRetestShort):
    def populate_indicators(self, dataframe, metadata):
        out=super().populate_indicators(dataframe,metadata)
        turnover=(out.close*out.volume).rolling(24,min_periods=24).sum()
        eligible=turnover.rolling(168,min_periods=168).median().ge(20_000_000)
        out['short_offer'] &= eligible
        out.loc[~out.short_offer,'entry_plan']=None
        return out


class QualityModelSlot:
    def bot_start(self,**kwargs):
        super().bot_start(**kwargs)
        config=dict(self.config)
        if config.get('turnover_schedule'):
            config.update(short_rank_file=config['turnover_schedule'],short_pool_size=config['turnover_top_n'])
        self.model_slot=ShortSlot(self)
        # The native pre-order liquidation check reads the owner's current
        # rotation plan after sizing returns. Both branches write that same
        # exact pair/lot plan before the protective-stop check.
        self.model_slot.plans=self.rotation.plans
        old=self.model_slot.strategy
        model=LiquidRejection(config)
        model.dp,model.wallets=old.dp,old.wallets
        self.model_slot.strategy=model
        rotation=self.rotation
        original=rotation.populate_entry_trend

        def union(frame,metadata):
            quality=original(frame,metadata)
            extra=self.model_slot.populate_entry_trend(frame[['date']].copy(),metadata)
            pair=metadata['pair']
            stamps=pd.DatetimeIndex(frame.date).as_unit('s').asi8
            times=rotation.book['times']
            ix=np.searchsorted(times,stamps)
            safe=np.minimum(ix,len(times)-1)
            valid=(ix<len(times)) & (times[safe]==stamps)
            if not hasattr(self,'_quality_blocks'):
                self._quality_blocks=(rotation.signals['entry_short'].any(axis=1) &
                                      ((times//3600+1)%rotation.p.rebalance_hours==0))
            reserve=~valid | self._quality_blocks[safe]
            offer=extra.enter_short.eq(1).to_numpy()
            for stamp in stamps[offer & reserve]:
                self.model_slot.candidates.get(int(stamp)+3600,{}).pop(pair,None)
                i=self.model_slot.index.get_indexer([pd.Timestamp(int(stamp),unit='s',tz='UTC')])[0]
                if i>=0:
                    self.model_slot.signals['entry_short'][i,self.model_slot.assets[pair]]=False
            mask=offer & ~reserve
            quality.loc[mask,'enter_short']=1
            quality.loc[mask,'enter_tag']=extra.loc[mask,'enter_tag'].to_numpy()
            return quality
        rotation.populate_entry_trend=union

    @contextmanager
    def _model_context(self):
        # Freqtrade runs these order callbacks synchronously. Scope the routing
        # through the same portfolio guards that handle a native rotation trade.
        original=self.rotation
        self.rotation=self.model_slot
        try:
            yield
        finally:
            self.rotation=original

    def _component(self,tag):
        return 'rotation' if is_v2(tag) else super()._component(tag)

    def _rotation_watch(self,pair,current_time):
        if super()._rotation_watch(pair,current_time):
            return True
        slot=self.model_slot
        i=slot._closed_index(current_time)
        return bool(i is not None and slot.signals['entry_short'][i,slot.assets[pair]])

    def leverage(self,pair,current_time,current_rate,proposed_leverage,max_leverage,entry_tag,side,**kwargs):
        if is_v2(entry_tag):
            with self._model_context():
                return H04ShortV2Portfolio.leverage(self,pair,current_time,current_rate,proposed_leverage,max_leverage,entry_tag,side,**kwargs)
        return super().leverage(pair,current_time,current_rate,proposed_leverage,max_leverage,entry_tag,side,**kwargs)

    def custom_stake_amount(self,pair,current_time,current_rate,proposed_stake,min_stake,max_stake,leverage,entry_tag,side,**kwargs):
        args=(pair,current_time,current_rate,proposed_stake,min_stake,max_stake,leverage,entry_tag,side)
        if is_v2(entry_tag):
            with self._model_context():
                return H04ShortV2Portfolio.custom_stake_amount(self,*args,**kwargs)
        return super().custom_stake_amount(*args,**kwargs)

    def _rotation_choice(self,current_time,requested_pair,current_rate):
        if self.rotation is self.model_slot:
            return H04ShortV2Portfolio._rotation_choice(self,current_time,requested_pair,current_rate)
        return super()._rotation_choice(current_time,requested_pair,current_rate)

    def confirm_trade_entry(self,pair,order_type,amount,rate,time_in_force,current_time,entry_tag,side,**kwargs):
        args=(pair,order_type,amount,rate,time_in_force,current_time,entry_tag,side)
        if is_v2(entry_tag):
            if not self.model_slot.strategy.confirm_trade_entry(*args,**kwargs):
                return False
            with self._model_context():
                return super().confirm_trade_entry(*args,**kwargs)
        return super().confirm_trade_entry(*args,**kwargs)

    def order_filled(self,pair,trade,order,current_time,**kwargs):
        if is_v2(trade.enter_tag):
            with self._model_context():
                return super().order_filled(pair,trade,order,current_time,**kwargs)
        return super().order_filled(pair,trade,order,current_time,**kwargs)

    def custom_stoploss(self,pair,trade,current_time,current_rate,current_profit,after_fill,**kwargs):
        args=(pair,trade,current_time,current_rate,current_profit,after_fill)
        if is_v2(trade.enter_tag):
            with self._model_context():
                return super().custom_stoploss(*args,**kwargs)
        return super().custom_stoploss(*args,**kwargs)

    def custom_exit(self,pair,trade,current_time,current_rate,current_profit,**kwargs):
        args=(pair,trade,current_time,current_rate,current_profit)
        if is_v2(trade.enter_tag):
            with self._model_context():
                return super().custom_exit(*args,**kwargs)
        return super().custom_exit(*args,**kwargs)

    def min_roi_reached_entry(self,trade,trade_dur,current_time):
        if is_v2(trade.enter_tag):
            return self.model_slot.strategy.min_roi_reached_entry(trade,trade_dur,current_time)
        return super().min_roi_reached_entry(trade,trade_dur,current_time)
