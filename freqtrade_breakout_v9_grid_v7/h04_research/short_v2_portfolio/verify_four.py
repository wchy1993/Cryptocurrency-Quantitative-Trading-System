"""Independently check the frozen control, signal integration, open slots and actual V2 orders."""
import json

import numpy as np
import pandas as pd

from replay_four import CONTROL, HERE, ORIGINAL, PACKAGE, PERIOD, RESEARCH, RESULTS, ROOT, STORE, digest, read_json, save_json
from compare import native_fills
from audit import sleeve as original_sleeve
from mapped_minutes import MappedMinutes, prepare_cache
from WeaknessRetestShort import PAYOFF, plan, read_plan

BEGIN = pd.Timestamp('2023-12-01', tz='UTC')
END = pd.Timestamp('2026-12-01', tz='UTC')


def group_of(tag):
    if str(tag).startswith('cs1|'):
        return 'Short V2'
    name = original_sleeve(tag)
    return 'H04' if name.startswith('H04') else name


def check_market_files():
    snapshot = read_json(RESEARCH / 'results' / 'baseline.json')
    frozen = snapshot['snapshot']
    if digest(ORIGINAL / 'frozen.json') != snapshot['frozen_sha256']:
        raise ValueError('Released audit snapshot changed')
    checks = {}
    # Between studies the downloader gained Unicode checksum support and the
    # valuator gained an optional data-directory argument. Both wallets use the
    # original market files and the original default valuation directory.
    source = dict(frozen['code'], **read_json(HERE/'study.json')['shared_helpers_at_short_revision'])
    for directory, files in [(STORE, read_json(STORE / 'shared_inputs.json')['files']),
                             (RESEARCH, source), (ORIGINAL, frozen['files'])]:
        for name, sha in files.items():
            if digest(directory / name) != sha:
                raise ValueError('Unpinned input or native source: ' + name)
        checks[directory.name] = len(files)
    if digest(STORE / 'binance_contracts.json') != read_json(STORE / 'shared_inputs.json')['contracts']:
        raise ValueError('Frozen market precision changed')
    return checks


def check_mapped_minutes():
    import pyarrow as pa
    import pyarrow.dataset as ds
    markets = read_json(PACKAGE/'frozen_backtest_reference.json')['exchange']['pair_whitelist']
    tape = MappedMinutes(prepare_cache())
    rows = 0
    for pair in markets:
        name = pair.replace('/','_').replace(':','_') + '-1m-futures.feather'
        source = ds.dataset(STORE/'data'/'futures'/name, format='ipc')
        stamps, bars = tape.arrays(pair)
        offset = 0
        columns = ['date','open','high','low','close','volume']
        for batch in source.to_batches(columns=columns, batch_size=65536, batch_readahead=1, use_threads=False):
            end = offset + batch.num_rows
            seconds = batch.column(0).cast(pa.timestamp('s',tz='UTC')).cast(pa.int64()).to_numpy()
            np.testing.assert_array_equal(stamps[offset:end], seconds)
            for j in range(5):
                np.testing.assert_array_equal(bars[offset:end,j],batch.column(j+1).to_numpy())
            offset = end
        if offset != len(stamps) or bars.shape != (offset,5):
            raise ValueError('Mapped minute tape has a different length from its market file')
        rows += offset
    return dict(pairs=len(markets), minute_rows=rows)


def load_ledger(folder):
    checks = read_json(folder / 'summary.json')
    path = folder / 'trades.parquet'
    if checks['timerange'] != PERIOD or digest(path) != checks['trades_sha256']:
        raise ValueError('Ledger fingerprint or date range mismatch')
    t = pd.read_parquet(path)
    if (t.is_open.any() or not t.fee_open.eq(.0008).all() or not t.fee_close.eq(.0008).all()
            or not t.pair.isin(read_json(PACKAGE / 'frozen_backtest_reference.json')['exchange']['pair_whitelist']).all()
            or not np.isclose(3000. + t.profit_abs.sum(), checks['final'], rtol=1e-10, atol=.02)):
        raise ValueError('Wallet, side, membership or fee mismatch')
    t['sleeve'] = t.enter_tag.map(group_of)
    return t


def check_control():
    archived, repeated = load_ledger(ORIGINAL), load_ledger(CONTROL)
    columns = ['pair','open_date','close_date','enter_tag','exit_reason','leverage','is_short','stake_amount',
               'open_rate','close_rate','stop_loss_abs','amount','profit_abs','funding_fees']
    pd.testing.assert_frame_equal(archived[columns], repeated[columns], check_exact=True)
    original_fills = native_fills(archived, END)
    repeat_fills = native_fills(repeated, END)
    if original_fills != repeat_fills:
        raise ValueError('Repeat control changed the quantities or prices of individual fills')
    pd.testing.assert_frame_equal(pd.read_parquet(ORIGINAL/'hourly_equity.parquet'),
                                  pd.read_parquet(CONTROL/'hourly_equity.parquet'), check_exact=True)
    return dict(trades=len(archived), fills=len(repeat_fills), final=3000.0 + float(archived.profit_abs.sum()),
                hourly_marks=len(pd.read_parquet(CONTROL/'hourly_equity.parquet')))


def check_configuration(candidate):
    control_cfg = read_json(CONTROL / 'config.json')
    candidate_cfg = read_json(candidate / 'config.json')
    routing = {'strategy','strategy_path','research_output','research_rotation_audit_path'}
    diff = {k for k in control_cfg.keys() | candidate_cfg.keys() if control_cfg.get(k) != candidate_cfg.get(k)}
    if diff - routing:
        raise ValueError(f'Difference in an economic input: {diff - routing}')
    return sorted(diff)


def check_signals(candidate):
    offer_by_pair = {}
    changed = {}
    total_h04 = confirmed = 0
    for pair in read_json(PACKAGE/'frozen_backtest_reference.json')['exchange']['pair_whitelist']:
        filename = pair.replace('/','_').replace(':','_')+'.feather'
        cols = ['date','family','age','member','entry_score','route_long','route_short']
        pd.testing.assert_frame_equal(pd.read_feather(ORIGINAL/'hybrid_admission'/filename, columns=cols),
                                      pd.read_feather(candidate/'hybrid_admission'/filename, columns=cols), check_exact=True)
        for folder in ('structure_signals','rebuild_signals'):
            # These are the underlying H04 publications, ahead of the cross-sleeve merge.
            pd.testing.assert_frame_equal(pd.read_feather(ORIGINAL/folder/filename),
                                          pd.read_feather(candidate/folder/filename), check_exact=True)
        a = pd.read_feather(ORIGINAL/'signals'/filename).set_index('date').fillna({'enter_tag':''})
        b = pd.read_feather(candidate/'signals'/filename).set_index('date').fillna({'enter_tag':''})
        pd.testing.assert_index_equal(a.index, b.index)
        h = a.enter_tag.str.startswith('bo_') | b.enter_tag.str.startswith('bo_')
        pd.testing.assert_frame_equal(a.loc[h], b.loc[h])
        total_h04 += int(h.sum())
        raw = pd.read_feather(candidate/'short_v2_signals'/filename).set_index('date').enter_tag
        p = b.enter_tag.str.startswith('cs1|')
        pd.testing.assert_series_equal(raw.reindex(b.index[p]), b.enter_tag[p], check_names=False)
        confirmed += int(p.sum())
        offer_by_pair[pair] = raw
        different = a.enter_tag.ne(b.enter_tag)
        old_wins = a.enter_tag.str.startswith('quality_rotation')
        if (different & ~(old_wins | p)).any() or b.enter_tag.str.startswith('quality_rotation').any():
            raise ValueError('A retained sleeve changed signal outside a short-slot collision')
        def coarse(tag):
            return group_of(tag) if tag else 'empty'
        for before, after in zip(a.enter_tag[different], b.enter_tag[different]):
            key = coarse(before) + ' -> ' + coarse(after)
            changed[key] = changed.get(key, 0) + 1
    solo = read_json(RESEARCH/'short_v2'/'results'/'cases'/'main_fixed50_rejection_model_selective.json')
    standalone = STORE/'short_v2'/solo['directory']/'trades.parquet'
    if digest(standalone) != solo['ledger_sha256']:
        raise ValueError('V2 standalone reference was modified')
    for row in pd.read_parquet(standalone).itertuples():
        if offer_by_pair[row.pair].get(row.open_date - pd.Timedelta(hours=1)) != row.enter_tag:
            raise ValueError('Signal differs from the prior standalone trade')
    return dict(h04_publications=total_h04, native_v2_publications=confirmed, standalone_trades_matched=solo['metrics']['full']['trades'],
                raw_v2_offers=sum(len(v) for v in offer_by_pair.values()), merge_changes=changed), offer_by_pair


def check_positions(trades):
    def occupancy(group):
        opened = pd.Series(1, index=group.open_date, dtype=int)
        closed = pd.Series(-1, index=group.close_date, dtype=int)
        counts = pd.concat([opened,closed]).groupby(level=0).sum().sort_index().cumsum()
        if len(counts) and (counts.min() < 0 or counts.iloc[-1] != 0):
            raise ValueError('Unsettled or negative position count')
        return int(counts.max()) if len(counts) else 0
    result = {'all': occupancy(trades)}
    result.update({s:occupancy(g) for s,g in trades.groupby('sleeve')})
    limits = {'all':4,'H04':1,'Pullback V2':2,'Recovery':1,'Short rotation':1,'Short V2':1}
    if (any(n > limits[s] for s,n in result.items())
            or any(occupancy(g)>1 for _,g in trades.groupby('pair'))):
        raise ValueError('Portfolio or pair position limit exceeded')
    return result


def check_short_trades(folder, trades, offers):
    fills = pd.read_json(folder/'short_v2_fills.jsonl', lines=True)
    fills['open_date'] = pd.to_datetime(fills.time, utc=True)
    short = trades.loc[trades.sleeve.eq('Short V2')]
    rows = short.merge(fills, on=['pair','open_date'], how='inner', validate='one_to_one', suffixes=('','_logged'))
    if len(rows) != len(short) or len(fills) != len(short) or not short.is_short.all():
        raise ValueError('Missing or duplicate executable V2 approvals')
    markets = read_json(STORE/'binance_contracts.json')
    minutes = MappedMinutes(prepare_cache())
    approved = {}
    with (folder/'actual_order_sizing.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            item = json.loads(line)
            if (item.get('reason')=='accepted' and str(item.get('entry_tag','')).startswith('cs1|')):
                key = (item['pair'],pd.Timestamp(item['time']),item['entry_tag'])
                approved.setdefault(key,[]).append(item)
    max_risk = 0.
    rounded_above_budget = 0
    targets_checked = 0
    plans = {'Q':0,'W':0}
    for t in rows.itertuples():
        if t.tag != t.enter_tag or offers[t.pair].get(t.open_date-pd.Timedelta(hours=1)) != t.tag:
            raise ValueError('V2 trade was not offered at its latest completed hour')
        if len(t.orders) != 2 or sum(o['ft_is_entry'] for o in t.orders) != 1:
            raise ValueError('Unexpected scaling in V2')
        base, code = read_plan(t.enter_tag)
        plans[code] += 1
        distance, close, atr, volume_cap = plan(base)
        entry = next(o for o in t.orders if o['ft_is_entry'])
        price = entry['safe_price']
        tick = markets[t.pair]['precision']['price']
        target = t.open_rate * (1+distance)
        native_targets = (target, target*t.open_rate/price)
        if (not any(-1e-5 <= (v-t.stop_loss_abs)/tick <= 1.00001 for v in native_targets)
                or abs(t.stop - target) > tick*1.00001 or t.stop_loss_abs <= price):
            raise AssertionError('Invalid V2 stop')
        if (not np.isclose(price,t.price) or not np.isclose(t.quantity,t.amount) or abs(price-close)>.5*atr+1e-8
                or t.amount > t.qty_headroom*(1+1e-8) or t.stake_amount > t.margin_cap*(1+1e-8)
                or price*t.amount > min(t.tradable_equity,volume_cap)*(1+1e-8)):
            raise ValueError('V2 exceeded shared headroom, capital, or the entry gap limit')
        proofs = approved.get((t.pair,t.open_date,t.enter_tag),[])
        if not any(np.isclose(p['quantity'],t.amount) and p['actual_tier']>=t.leverage
                   and p['trials'][-1]['buffered_liquidation']-p['trials'][-1]['stop']>max(price*1e-5,.05*atr)
                   for p in proofs):
            raise ValueError('V2 fill lacks its native tier and liquidation clearance')
        risk = t.amount*(t.stop_loss_abs-price+.0008*(t.stop_loss_abs+price))/t.tradable_equity
        intended = t.amount*price*(distance+.0008*(2+distance))/t.tradable_equity
        tick_allowance = 3.01*tick*t.amount/t.tradable_equity
        if intended > .0150001 or risk > intended + tick_allowance or t.leverage>10:
            raise ValueError('V2 exceeded the frozen risk budget')
        rounded_above_budget += int(risk > .0150001)
        dt = t.close_date-t.open_date
        if (dt>pd.Timedelta(hours=PAYOFF[code][1]) or
                (t.exit_reason == 'time_exit' and dt != pd.Timedelta(hours=PAYOFF[code][1]))):
            raise ValueError('V2 exceeded its timeout')
        if t.exit_reason == 'roi':
            times, bars = minutes.arrays(t.pair)
            stamp = int(t.close_date.timestamp())
            i = times.searchsorted(stamp)
            profit_target = t.open_rate*(1-PAYOFF[code][0]*distance)
            if i==len(times) or times[i]!=stamp or bars[i,2]>profit_target+1.01*tick:
                raise ValueError(f'V2 take-profit lacks a confirming minute for {t.pair} at {t.close_date}')
            targets_checked += 1
        max_risk = max(max_risk,risk)
    return dict(trades=len(short), plans=plans, take_profit_minutes_verified=targets_checked, highest_risk_pct=100*max_risk,
                fills_above_budget_after_price_rounding=rounded_above_budget,
                exit_reasons={k:int(n) for k,n in short.exit_reason.value_counts().items()})
