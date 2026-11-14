"""Closed, persisted OHLCV and a shared causal signal pipeline for replay/live."""
from pathlib import Path
import hashlib
import json
import os
import numpy as np
import pandas as pd
from . import features as math
from .legacy import LegacyImpulse, _ema, _atr, _efficiency_ratio

OHLCV=['date','open','high','low','close','volume']

def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('w') as f:
        json.dump(value,f,ensure_ascii=False,allow_nan=False,default=str)
        f.flush();os.fsync(f.fileno())
    os.replace(temp,path)
    fd=os.open(str(path.parent),os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)

def normalize(raw,seconds,asof):
    f=raw[OHLCV].copy()
    f['date']=pd.to_datetime(f.date,utc=True).dt.as_unit('ns')
    f=f.loc[f.date+pd.Timedelta(seconds=seconds)<=pd.Timestamp(asof)]
    f=f.drop_duplicates('date',keep='last').sort_values('date').reset_index(drop=True)
    values=f[OHLCV[1:]].to_numpy(dtype=float)
    if (not np.isfinite(values).all() or (values[:,:4]<=0).any() or (values[:,4]<0).any()
        or ((f.high<f[['open','low','close']].max(axis=1))|(f.low>f[['open','high','close']].min(axis=1))).any()):
        raise ValueError('Invalid closed OHLCV')
    if len(f) and np.any(pd.DatetimeIndex(f.date).as_unit('s').asi8%seconds):
        raise ValueError('Misaligned candle timestamp')
    return f

def filename(pair,timeframe):
    return pair.replace('/','_').replace(':','_')+'-'+timeframe+'-futures.feather'

class ClosedHistory:
    def __init__(self,bootstrap,manifest,cache,asof):
        self.cache=Path(cache);self.cache.mkdir(parents=True,exist_ok=True)
        self.frames={}
        entries=json.loads(Path(manifest).read_text())
        for name,digest in entries.items():
            path=Path(bootstrap)/name
            if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                raise ValueError('History bootstrap digest mismatch: '+name)
            raw=pd.read_feather(path,columns=OHLCV)
            if (self.cache/name).exists():raw=pd.concat([raw,pd.read_feather(self.cache/name)],ignore_index=True)
            seconds=3600 if '-1h-' in name else 900
            self.frames[name]=normalize(raw,seconds,asof)

    def get(self,pair,timeframe):
        return self.frames[filename(pair,timeframe)]

    def merge(self,pair,timeframe,raw,asof):
        name=filename(pair,timeframe);seconds=3600 if timeframe=='1h' else 900
        fresh=normalize(raw,seconds,asof)
        old=self.frames.get(name,pd.DataFrame(columns=OHLCV))
        if fresh.empty:return old
        # A gap cannot be bridged by concatenation or forward filling. The
        # public-history preparation utility must fetch the actual missing bars.
        if len(old) and fresh.date.iloc[0]>old.date.iloc[-1]+pd.Timedelta(seconds=seconds):
            raise ValueError('Missing closed history interval: '+name)
        # History is normalized and sorted. Only this timestamp interval can
        # intersect the fresh batch; avoid hashing years of unrelated rows.
        # Every overlapping candle still receives the same revision check.
        a=old.date.searchsorted(fresh.date.iloc[0],side='left')
        b=old.date.searchsorted(fresh.date.iloc[-1],side='right')
        overlap=old.iloc[a:b].merge(fresh,on='date',suffixes=('_old','_new'))
        if len(overlap):
            left=overlap[[c+'_old' for c in OHLCV[1:]]].to_numpy(float)
            right=overlap[[c+'_new' for c in OHLCV[1:]]].to_numpy(float)
            if not np.allclose(left,right,rtol=1e-8,atol=1e-10):
                raise ValueError('Closed history revision needs reconciliation: '+name)
        # The retained prefix was validated on load/previous append. Re-sorting
        # and re-validating every historical candle delays the30s entry window.
        # Fresh rows and overlap revisions still receive the same checks.
        appended=fresh if old.empty else fresh.loc[fresh.date>old.date.iloc[-1]]
        if appended.empty:return old
        if len(old) and appended.date.iloc[0]!=old.date.iloc[-1]+pd.Timedelta(seconds=seconds):
            raise ValueError('Missing appended history interval: '+name)
        if np.any(np.diff(pd.DatetimeIndex(appended.date).as_unit('s').asi8)!=seconds):
            raise ValueError('Missing internal appended history interval: '+name)
        new=pd.concat([old,appended],ignore_index=True) if len(old) else appended.reset_index(drop=True)
        if len(new)>len(old):
            target=self.cache/name;temp=target.with_suffix('.tmp.feather')
            new.to_feather(temp);os.replace(temp,target)
        self.frames[name]=new
        return new

def legacy_membership(dates,pair,universe):
    allowed=math.membership(dates,pair,universe)
    path=Path(__file__).with_name('historical_events.json')
    events=json.loads(path.read_text())
    available=pd.DatetimeIndex(dates)+pd.Timedelta(hours=1)
    for e in events['events']:
        if e['pair']!=pair:continue
        valid=available<pd.Timestamp(e.get('entry_halt',e['halt']))
        if e['resume']:
            valid |= available>=pd.Timestamp(e['resume'])+pd.Timedelta(hours=events['relisting_warmup_hours'])
        allowed &= valid
    return allowed

def legacy_context(frames,universe):
    above={};eff={};active={};returns={}
    for pair,f in frames.items():
        c=f.set_index('date').close
        allowed=legacy_membership(f.date,pair,universe)
        above[pair]=(c>_ema(c,21)).astype(float).where(allowed)
        eff[pair]=_efficiency_ratio(c,12).abs().where(allowed)
        active[pair]=pd.Series(allowed.astype(float),index=c.index)
        returns[pair]=c/c.shift(4)-1.
    a,e,m=pd.DataFrame(above),pd.DataFrame(eff),pd.DataFrame(active).fillna(0.)
    required=np.ceil(m.sum(axis=1)/2).clip(lower=5.)
    b=a.mean(axis=1).where(a.count(axis=1)>=required)
    context=pd.DataFrame(dict(breadth=b,breadth_change_4h=b-b.shift(4),
        market_efficiency=e.mean(axis=1).where(e.count(axis=1)>=required),
        btc_return_4h=returns['BTC/USDT:USDT'],eth_return_4h=returns['ETH/USDT:USDT']))
    return context.rename_axis('date').reset_index()

def retained_signals(raw,quarters,context,tail_after=None):
    f=raw[OHLCV].copy();f['atr']=_atr(f,14);f['ema48']=_ema(f.close,48)
    f['fast_ema']=_ema(f.close,21);f['slow_ema']=_ema(f.close,55)
    f['symbol_return_4h']=f.close/f.close.shift(4)-1.
    f['symbol_efficiency_12h']=_efficiency_ratio(f.close,12)
    f['symbol_ema55_atr']=(f.close-f.slow_ema)/f.atr.clip(lower=1e-12)
    if tail_after is not None:
        # All recursive EMA/ATR values above still use the entire causal prefix.
        # Remaining legacy rules have <=5-day lookbacks, daily-reset limits,
        # and a trend-age predicate >=8. A 1024-hour tail retains exact values
        # for newly appended rows; no EMA is restarted at the window boundary.
        f=f.loc[f.date>=tail_after].reset_index(drop=True)
    f=f.merge(context,on='date',how='left',validate='one_to_one')
    calculator=LegacyImpulse()
    f=calculator._populate_breakout(f)
    q=calculator._v16_quarter_frame(quarters)
    if len(q):f=f.merge(q,on='date',how='left',validate='one_to_one')
    f=calculator._v16_mark_path_states(calculator._v16_empty_columns(f))
    valid=f.v16_mtf_ready.eq(1)&((f.v16_long_last30_return>0)|(f.v16_long_close_from_extreme<=.3))
    f['legacy_long']=f.bo_entry_long.astype(bool)&valid
    f['legacy_short']=f.bo_entry_short.astype(bool)
    return f[['date','legacy_long','legacy_short','bo_score','bo_risk_pct','bo_capture','bo_long_floor']]

def add_macro(context,btc):
    c=btc.close
    fast=c.ewm(span=480,adjust=False).mean()
    slow=c.ewm(span=1440,adjust=False,min_periods=1440).mean()
    m=pd.DataFrame(dict(date=btc.date,macro_ready=slow.notna(),macro_bear=(fast<slow)&(c<fast),
        macro_bull=(fast>slow)&(c>fast),btc_roc168_context=c.pct_change(168,fill_method=None)))
    return context.merge(m,on='date',how='left',validate='one_to_one')

def build_batch(hourly,quarters,universe,profile,asof):
    """No disk feature cache or trade outcomes; identical function in replay/live."""
    raw={p:normalize(f,3600,asof) for p,f in hourly.items()}
    raw={p:f for p,f in raw.items() if len(f)}
    quarter={p:normalize(quarters[p],900,asof) for p in raw}
    local={}
    for p,f in raw.items():
        g=math.attach_quarters(math.indicators(f),quarter[p])
        g['member']=math.membership(g.date,p,universe);local[p]=g
    context=add_macro(math.market_context(local,universe),raw['BTC/USDT:USDT']);rank=math.relative_strength(local)
    old_context=legacy_context(raw,universe)
    result={}
    for p,f in local.items():
        f=math.score(f.merge(context,on='date',how='left',validate='one_to_one'))
        f['strength_rank']=rank[p].reindex(f.date).to_numpy()
        old=retained_signals(raw[p],quarter[p],old_context)
        old['legacy_long'] &= legacy_membership(old.date,p,universe)
        old['legacy_short'] &= legacy_membership(old.date,p,universe)
        f=f.merge(old,on='date',how='left',validate='one_to_one')
        result[p]=math.signals(f,profile)
    return result

def warm_calculator(value):return value

def _local_incremental(task):
    p,f,q,after,asof,universe=task
    g=math.indicators(f)
    g=g.loc[g.date>=after].reset_index(drop=True)
    quarter=normalize(q.loc[q.date>=after],900,asof)
    g=math.attach_quarters(g,quarter);g['member']=math.membership(g.date,p,universe)
    return p,g,quarter

def _finish_incremental(task):
    p,f,raw,quarter,context,rank,old_context,universe,profile,spacing,after,*published_rows=task
    f=math.score(f.merge(context,on='date',how='left',validate='one_to_one'))
    f['strength_rank']=rank.reindex(f.date).to_numpy()
    old=retained_signals(raw,quarter,old_context,tail_after=after)
    old['legacy_long'] &= legacy_membership(old.date,p,universe)
    old['legacy_short'] &= legacy_membership(old.date,p,universe)
    f=f.merge(old,on='date',how='left',validate='one_to_one')
    result=math.signals(f,profile,spacing_state=spacing)
    # Finish ALL signal/spacing calculations before reducing IPC output.
    # Native publication requests99rows;128also retains a spare overlap.
    if published_rows and published_rows[0] is not None:
        result=result.tail(published_rows[0]).reset_index(drop=True)
    return p,result

def build_incremental(hourly,quarters,universe,profile,asof,spacing,pool=None,output_rows=None):
    """Exact recursive seeds + bounded rolling work + carried event-gap state.

    Initialization uses build_batch on the whole prefix. This function only
    emits unprocessed rows, so the six-bar spacing state is never guessed from
    a truncated window. It may catch up <=24 hours; a larger gap reinitializes.
    """
    after=pd.Timestamp(asof).floor('h')-pd.Timedelta(hours=1024)
    raw={p:f.loc[f.date+pd.Timedelta(hours=1)<=pd.Timestamp(asof)] for p,f in hourly.items()}
    raw={p:f for p,f in raw.items() if len(f) and f.date.iloc[-1]>=after}
    local={};quarter={}
    for p,f in raw.items():
        if p not in spacing or len(f)-1-spacing[p]['processed_age']>24:
            return build_batch(hourly,quarters,universe,profile,asof)
    from functools import partial
    mapper=map if pool is None else partial(pool.map,chunksize=2)
    tasks=((p,f,quarters[p].loc[quarters[p].date>=after],after,asof,universe) for p,f in raw.items())
    local_results=mapper(_local_incremental,tasks)
    # Independent full-prefix legacy context overlaps submitted jobs.
    old_context=legacy_context(raw,universe)
    old_context=old_context.loc[old_context.date>=after]
    for p,g,q in local_results:local[p]=g;quarter[p]=q
    context=add_macro(math.market_context(local,universe),raw['BTC/USDT:USDT']);rank=math.relative_strength(local)
    tasks=((p,f,raw[p],quarter[p],context,rank[p],old_context,universe,profile,spacing[p],after,output_rows)
           for p,f in local.items())
    return dict(mapper(_finish_incremental,tasks))

class ProviderMinutes:
    def __init__(self,strategy):self.strategy=strategy;self.asof=None

    def arrays(self,pair):
        raw=self.strategy.dp.get_pair_dataframe(pair=pair,timeframe='1m')
        if raw is None or raw.empty:return np.array([],dtype='int64'),np.empty((0,5))
        f=normalize(raw,60,self.asof)
        return pd.DatetimeIndex(f.date).as_unit('s').asi8,f[OHLCV[1:]].to_numpy(float)
