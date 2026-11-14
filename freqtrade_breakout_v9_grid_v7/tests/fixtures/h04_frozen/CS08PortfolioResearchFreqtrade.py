"""Research-only composition; preserved C-S08 is an isolated callback delegate.

Auxiliary signals, risk and exits use the frozen current GUI parent. The
comparison changes the BO component, and optionally removes V2. No risk freed
by removal is redistributed. Actual orders share one native wallet.
"""
import json
import math
from pathlib import Path
import pandas as pd
from freqtrade.persistence import Trade
from hybrid_short_runner import qualify as qualify_original_short
from FixedPoolRecoveryFreqtrade import FixedPoolRecoveryFreqtrade
from BreakoutRebuildResearchFreqtrade import BreakoutRebuildResearchFreqtrade


def is_cs08(tag):return str(tag or '').startswith('bo_rebuild_')

class CS08PortfolioResearchFreqtrade(FixedPoolRecoveryFreqtrade):
    STRATEGY_VERSION='cs08_portfolio_ablation_20261112'
    max_open_trades=4

    def _component(self,tag):
        if is_cs08(tag):
            # Admission/management of an original impulse keeps its original
            # component history. The outer portfolio still counts both families
            # as ONE Breakout slot, and closes a continuation before replacement.
            return None if getattr(self,'_legacy_callback',False) else 'breakout'
        return FixedPoolRecoveryFreqtrade._component(tag)

    def _parent_call(self,name,*args,legacy=False,**kwargs):
        before=self._legacy_callback
        self._legacy_callback=legacy and self.original_impulse_core
        try:return getattr(super(),name)(*args,**kwargs)
        finally:self._legacy_callback=before

    def __init__(self,config):
        self.comparison_mode=config['comparison_mode']
        self.original_impulse_core=bool(config.get('rebuild_profile',{}).get('hybrid_original_scope'))
        self.original_impulse_scope=config.get('rebuild_profile',{}).get('hybrid_original_scope')
        assert self.original_impulse_scope in {None,'long','short','both'}
        self._legacy_callback=False
        self._sizing_routes={}
        assert self.comparison_mode in {'current_four','current_solo','cs08_three','cs08_four','cs08_solo_parity'}
        self._cs08=None
        super().__init__(config)
        if self.comparison_mode not in {'current_four','current_solo'}:
            self._cs08=BreakoutRebuildResearchFreqtrade(dict(config))
        self._cs08_inputs={}

    def bot_start(self,**kwargs):
        if self.comparison_mode in {'current_solo','cs08_solo_parity'}:
            self.config['refinement_scope']='solo'
        super().bot_start(**kwargs)
        if self._cs08 is not None:
            self._cs08.dp=self.dp
            self._cs08.wallets=self.wallets
            self._cs08.bot_start(**kwargs)
        (self.study_output/'COMPOSITION_IDENTITY.json').write_text(json.dumps(dict(
            mode=self.comparison_mode,cs08_enabled=self._cs08 is not None,
            v2_enabled=self.comparison_mode in {'current_four','cs08_four'},
            no_deployment=True,shared_native_wallet=True,maximum_positions=self.max_open_trades,
            selective_original_scope=self.original_impulse_scope,original_priority_before_retained_c=True),indent=2)+'\n')

    def populate_indicators(self,dataframe,metadata):
        parent=super().populate_indicators(dataframe,metadata)
        if self._cs08 is not None:
            self._cs08_inputs[metadata['pair']]=self._cs08.populate_indicators(dataframe,metadata)
        return parent

    def _box_features(self,pair):
        frame=super()._box_features(pair)
        if self.comparison_mode in {'cs08_three','cs08_solo_parity'}:
            frame=frame.copy();frame[['fb_long','fb_short']]=False
        return frame

    def populate_entry_trend(self,dataframe,metadata):
        if self._cs08 is None:return super().populate_entry_trend(dataframe,metadata)
        pair=metadata['pair']
        cs=self._cs08.populate_entry_trend(self._cs08_inputs.pop(pair),metadata)
        if self.comparison_mode=='cs08_solo_parity' and not self.original_impulse_core:return cs
        raw=dataframe.copy()
        # Build unchanged auxiliary entries with the replaced legacy BO absent.
        # C-S08 then wins same-coin/hour collisions, as BO did in the GUI parent.
        if not self.original_impulse_core:raw[['bo_entry','bo_entry_long','bo_entry_short']]=0
        else:
            # Preserve C's final admissibility, cooldown, finite features and
            # maturity. No rejected raw-original signal is reintroduced.
            long_route = cs.family.eq(1) if self.original_impulse_scope in {'long','both'} else cs.family.eq(999)
            short_route = cs.family.eq(-1) if self.original_impulse_scope in {'short','both'} else cs.family.eq(999)
            raw['bo_entry_long'] = (raw.bo_entry_long.eq(1).to_numpy() & long_route.to_numpy()).astype(int)
            raw['bo_entry_short'] = (raw.bo_entry_short.eq(1).to_numpy() & short_route.to_numpy()).astype(int)
            raw['bo_entry'] = raw.bo_entry_long | raw.bo_entry_short
            proof=cs[['date','family','age','member','entry_score']].copy()
            proof['route_long']=raw.bo_entry_long.to_numpy()
            proof['route_short']=raw.bo_entry_short.to_numpy()
            folder=self.study_output/'hybrid_admission';folder.mkdir(exist_ok=True)
            proof.to_feather(folder/(pair.replace('/','_').replace(':','_')+'.feather'))
        frame=super().populate_entry_trend(raw,metadata)
        assert pd.DatetimeIndex(frame.date).as_unit('ns').equals(pd.DatetimeIndex(cs.date).as_unit('ns'))
        if self.original_impulse_core:
            proof['original_tag']=frame.enter_tag.to_numpy()
            proof.to_feather(folder/(pair.replace('/','_').replace(':','_')+'.feather'))
        mask=cs.enter_long.eq(1)|cs.enter_short.eq(1)
        if self.original_impulse_core:
            legacy=frame.enter_tag.fillna('').str.startswith('bo_v9_')
            for stamp in pd.DatetimeIndex(frame.loc[legacy,'date']).as_unit('s').asi8+3600:
                self._cs08._events[int(stamp)]=[e for e in self._cs08._events.get(int(stamp),[]) if e['pair']!=pair]
            mask &= ~legacy
            if self.comparison_mode=='cs08_solo_parity':
                frame.loc[~legacy,['enter_long','enter_short']]=0
                frame.loc[~legacy,'enter_tag']=None
        for col in ['enter_long','enter_short','enter_tag']:
            frame.loc[mask.to_numpy(),col]=cs.loc[mask,col].to_numpy()
        for stamp in pd.DatetimeIndex(cs.loc[mask,'date']).as_unit('s').asi8+3600:
            for collection in [self.box_candidates,self.recovery_candidates,self.rotation.candidates]:
                collection.get(int(stamp),{}).pop(pair,None)
        # Preserve immutable economic features of every auxiliary module;
        # only the final entry merge and its candidate queues are replaced.
        stem=pair.replace('/','_').replace(':','_')
        frame[['date','enter_long','enter_short','enter_tag']].reset_index(drop=True).to_feather(
            self.study_output/'signals'/f'{stem}.feather')
        return frame

    def priority_target(self,current_time):
        if self._cs08 is None:return super().priority_target(current_time)
        if self.original_impulse_core:
            target=self._parent_call('priority_target',current_time,legacy=True)
            if target is not None:
                held=[t for t in Trade.get_trades_proxy(is_open=True) if self._component(t.enter_tag)=='breakout']
                if all(self.rebuild_can_yield(t,target,current_time) for t in held):return target
        target=self._cs08.priority_target(current_time)
        if target is None:return None
        opened=[t for t in Trade.get_trades_proxy(is_open=True) if self._component(t.enter_tag)=='breakout']
        if any(not self.rebuild_can_yield(t,target,current_time) for t in opened):return None
        return target

    def rebuild_can_yield(self,trade,target,now):
        if self._component(trade.enter_tag)!='breakout':return True
        if not is_cs08(trade.enter_tag):return False
        adapted=target
        if str(target['tag']).startswith('bo_v9_'):
            adapted=dict(target,tag='bo_rebuild_impulse_'+target['side'])
        return self._cs08 is not None and self._cs08.rebuild_can_yield(trade,adapted,now)

    def _ranked_candidates(self,component,current_time):
        if self._legacy_callback:return super()._ranked_candidates(component,current_time)
        if component=='breakout' and self._cs08 is not None:
            target=self.priority_target(current_time)
            return [] if target is None else [(target['rank'] if 'rank' in target else -target['score'],target['pair'])]
        return super()._ranked_candidates(component,current_time)

    def _latest_signal_row(self,pair,component,current_time):
        if self._legacy_callback:return super()._latest_signal_row(pair,component,current_time)
        if self.original_impulse_core and not is_cs08(self._sizing_routes.get(pair)):
            return super()._latest_signal_row(pair,component,current_time)
        if component=='breakout' and self._cs08 is not None:return self._cs08._row(pair,current_time)
        return super()._latest_signal_row(pair,component,current_time)

    def _market_stop_plan(self,pair,rate,atr_value,is_short):
        if self._legacy_callback:return super()._market_stop_plan(pair,rate,atr_value,is_short)
        if self.original_impulse_core and not is_cs08(self._sizing_routes.get(pair)):
            return super()._market_stop_plan(pair,rate,atr_value,is_short)
        if self._cs08 is not None:return self._cs08._market_stop_plan(pair,rate,atr_value,is_short)
        return super()._market_stop_plan(pair,rate,atr_value,is_short)

    def leverage(self,pair,current_time,current_rate,proposed_leverage,max_leverage,entry_tag,side,**kwargs):
        self._sizing_routes[pair]=entry_tag
        if is_cs08(entry_tag):return self._cs08.leverage(pair,current_time,current_rate,proposed_leverage,max_leverage,entry_tag,side,**kwargs)
        return self._parent_call('leverage',pair,current_time,current_rate,proposed_leverage,max_leverage,entry_tag,side,legacy=str(entry_tag).startswith('bo_v9_'),**kwargs)

    def custom_stake_amount(self,pair,current_time,current_rate,proposed_stake,min_stake,max_stake,leverage,entry_tag,side,**kwargs):
        self._sizing_routes[pair]=entry_tag
        if is_cs08(entry_tag):
            if any(self._component(t.enter_tag)=='breakout' for t in Trade.get_trades_proxy(is_open=True)):return 0.
            return self._cs08.custom_stake_amount(pair,current_time,current_rate,proposed_stake,min_stake,max_stake,leverage,entry_tag,side,**kwargs)
        if self.original_impulse_core and str(entry_tag).startswith('bo_v9_') and any(self._component(t.enter_tag)=='breakout' for t in Trade.get_trades_proxy(is_open=True)):return 0.
        return self._parent_call('custom_stake_amount',pair,current_time,current_rate,proposed_stake,min_stake,max_stake,leverage,entry_tag,side,legacy=str(entry_tag).startswith('bo_v9_'),**kwargs)

    def confirm_trade_entry(self,pair,order_type,amount,rate,time_in_force,current_time,entry_tag,side,**kwargs):
        if is_cs08(entry_tag):
            opened=Trade.get_trades_proxy(is_open=True)
            if any(self._component(t.enter_tag)=='breakout' or t.pair==pair for t in opened):return False
            return self._cs08.confirm_trade_entry(pair,order_type,amount,rate,time_in_force,current_time,entry_tag,side,**kwargs)
        if self.original_impulse_core and str(entry_tag).startswith('bo_v9_') and any(self._component(t.enter_tag)=='breakout' or t.pair==pair for t in Trade.get_trades_proxy(is_open=True)):return False
        return self._parent_call('confirm_trade_entry',pair,order_type,amount,rate,time_in_force,current_time,entry_tag,side,legacy=str(entry_tag).startswith('bo_v9_'),**kwargs)

    def _probe_evidence_risk(self,trade,entries):
        if not is_cs08(trade.enter_tag):return super()._probe_evidence_risk(trade,entries)
        # Original portfolio probe evidence sees bo_* trades. C additions do
        # not carry the original research_entry_probe state, so the inherited
        # fallback otherwise counts only the first leg and inflates their R.
        plan=trade.get_custom_data('rebuild_plan',None)
        assert plan and plan['unit']>0
        quantity=math.fsum(float(order.safe_amount) for order in entries)
        risk=quantity*float(plan['unit'])
        assert math.isclose(risk,float(trade.get_custom_data('rebuild_filled_risk')),rel_tol=1e-10)
        seen=getattr(self,'_hybrid_probe_seen',set())
        if trade.id not in seen:
            seen.add(trade.id);self._hybrid_probe_seen=seen
            with (self.study_output/'hybrid_probe_risk.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(trade_id=trade.id,pair=trade.pair,quantity=quantity,
                    initial_unit=float(plan['unit']),risk=risk,entry_fills=len(entries)))+'\n')
        return risk

    def order_filled(self,pair,trade,order,current_time,**kwargs):
        if is_cs08(trade.enter_tag):return self._cs08.order_filled(pair,trade,order,current_time,**kwargs)
        return self._parent_call('order_filled',pair,trade,order,current_time,legacy=str(trade.enter_tag).startswith('bo_v9_'),**kwargs)

    def custom_stoploss(self,pair,trade,current_time,current_rate,current_profit,after_fill,**kwargs):
        if is_cs08(trade.enter_tag):return self._cs08.custom_stoploss(pair,trade,current_time,current_rate,current_profit,after_fill,**kwargs)
        return self._parent_call('custom_stoploss',pair,trade,current_time,current_rate,current_profit,after_fill,legacy=str(trade.enter_tag).startswith('bo_v9_'),**kwargs)

    def custom_exit(self,pair,trade,current_time,current_rate,current_profit,**kwargs):
        if is_cs08(trade.enter_tag):return self._cs08.custom_exit(pair,trade,current_time,current_rate,current_profit,**kwargs)
        inherited=self._parent_call('custom_exit',pair,trade,current_time,current_rate,current_profit,legacy=str(trade.enter_tag).startswith('bo_v9_'),**kwargs)
        if inherited:return inherited
        if self.config['rebuild_profile'].get('hybrid_short_runner') and trade.is_short and str(trade.enter_tag).startswith('bo_v9_'):
            opened=self._trade_open_time(trade).timestamp()
            age=current_time.timestamp()-opened
            if age<72000:return None
            state=trade.get_custom_data('hybrid_short_runner_decision',None)
            if state is None:
                row=self._cs08._row(pair,current_time)
                view=self._probe_exit_view(trade)
                anchor=float(view.open_rate);unit=float(trade.get_custom_data('initial_unit_risk',0.))
                score=int(trade.get_custom_data('bo_score',0));fee=float(self.config['fee'])
                eligible,evidence=qualify_original_short(score,anchor,unit,fee,current_rate,row)
                available=int(pd.Timestamp(row.date).timestamp())+3600 if row is not None else None
                assert available is None or available<=current_time.timestamp()
                state=dict(eligible=eligible,opened=opened,score=score,anchor=anchor,unit=unit,fee=fee,
                    current=float(current_rate),source_available=available,evidence=evidence,
                    time=current_time.isoformat(),trade_id=trade.id,pair=pair)
                trade.set_custom_data('hybrid_short_runner_decision',state)
                with (self.study_output/'hybrid_short_runner_decisions.jsonl').open('a') as stream:
                    stream.write(json.dumps(state,allow_nan=False)+'\n')
            if not state['eligible']:return 'hybrid_short_expired_20h'
            if age>=129600:return 'hybrid_short_max_36h'
        return None

    def adjust_trade_position(self,trade,*args,**kwargs):
        if is_cs08(trade.enter_tag):return self._cs08.adjust_trade_position(trade,*args,**kwargs)
        return self._parent_call('adjust_trade_position',trade,*args,legacy=str(trade.enter_tag).startswith('bo_v9_'),**kwargs)

    def confirm_trade_exit(self,pair,trade,*args,**kwargs):
        if is_cs08(trade.enter_tag):return self._cs08.confirm_trade_exit(pair,trade,*args,**kwargs)
        return self._parent_call('confirm_trade_exit',pair,trade,*args,legacy=str(trade.enter_tag).startswith('bo_v9_'),**kwargs)
