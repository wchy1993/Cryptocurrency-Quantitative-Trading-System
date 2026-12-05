"""Verify every daily rank, causal turnover veto and complete native trade-ledger reference."""
from zipfile import ZipFile

import numpy as np
import pandas as pd
from LiquidityTurnoverRotationResearch import stable_turnover
from turnover_inputs import ALL,END,OUT,PARENT,REFERENCE,ROOT,SIZES,digest,read_json,save_json
from replay_pool import START,completed
from archives import archive_key


def minute_quote_spots():
    membership = read_json(OUT / 'reserve_daily_membership.json')
    quotes = pd.read_parquet(ROOT / membership['quote_file'])
    examples = [('ATOM', '2024-02-29'), ('TIA', '2025-05-12'),
                ('XRP', '2026-09-18'), ('BTC', '2026-11-15')]
    verified = []
    for asset, date in examples:
        pair = asset + '/USDT:USDT'
        archive_root = ROOT.parent.parent / 'archives' if pair in REFERENCE else ROOT.parent / 'archives'
        path = archive_root / archive_key(pair, '1m-futures', date[:7])
        with ZipFile(path) as archive, archive.open(archive.namelist()[0]) as stream:
            values = pd.read_csv(stream, usecols=['open_time', 'quote_volume'])
        day = pd.Timestamp(date, tz='UTC')
        data = values.set_index(pd.to_datetime(values.open_time, unit='ms', utc=True)).quote_volume
        observations = data.loc[day:day + pd.Timedelta(days=1) - pd.Timedelta(minutes=1)]
        expected = quotes.at[day, pair]
        minutes = pd.date_range(day, periods=1440, freq='min')
        if not observations.index.equals(minutes) or not np.isclose(observations.sum(), expected, rtol=1e-11, atol=.02):
            raise ValueError(f'Minute quote volume failed to reconcile on {date} for {pair}')
        verified.append(dict(date=date, pair=pair, minute_rows=len(observations), day_quote_usdt=float(expected),
                             minute_sum_usdt=float(observations.sum()), minute_archive_sha256=digest(path)))
    return verified


def signal_inputs():
    d=read_json(OUT/'reserve_daily_membership.json')
    static=read_json(OUT/'reserve_fixed_membership.json')
    capture=read_json(OUT/'reserve_snapshot.json')
    quotes=pd.read_parquet(ROOT/d['quote_file'])
    if digest(ROOT/d['quote_file'])!=d['quote_sha256']:raise ValueError('Daily quote observations changed')
    group_dates=pd.date_range(START,END,freq='D',inclusive='left')
    checks={}
    for n in SIZES:
        universe=REFERENCE if n<=50 else ALL
        source=d['files_by_size'][str(n)]
        ranks=pd.read_parquet(ROOT/source['file'])
        if set(ranks.columns)!=set(universe) or digest(ROOT/source['file'])!=source['sha256']:
            raise ValueError('A reserve or saved ranking changed')
        frozen=[x['pair'] for x in sorted((x for x in capture['ranked_60'] if x['pair'] in universe),
                                          key=lambda x:(-x['quote_usdt'],x['pair']))[:n]]
        if set(frozen)!=set(static['pairs_by_size'][str(n)]):raise ValueError('Fixed ranking mismatch')
        for clock in group_dates:
            actual=set(ranks.columns[ranks.loc[clock].le(n)])
            values=quotes.loc[clock-pd.Timedelta(days=1),universe].dropna()
            expected={p for p,_ in sorted(values.items(),key=lambda item:(-item[1],item[0]))[:n]}
            if actual!=expected:raise ValueError(f'Unexpected membership on {clock}, top {n}')
        checks[str(n)]=dict(days=len(group_dates),pool=len(universe),static_verified=True)
    full=stable_turnover(quotes)
    for cutoff in ('2025-04-01','2026-06-01'):
        t=pd.Timestamp(cutoff,tz='UTC')
        short=stable_turnover(quotes.loc[quotes.index<t])
        pd.testing.assert_frame_equal(short,full.loc[short.index])
    return checks


def verify_outputs():
    chosen=read_json(PARENT/'results'/'selection.json')['selected']
    cols=['pair','open_date','close_date','enter_tag','exit_reason','amount','leverage','open_rate','close_rate','funding_fees','profit_abs']
    def economic(folder):
        return pd.read_parquet(folder/'trades.parquet',columns=cols).sort_values(['open_date','pair']).reset_index(drop=True)
    matches=[]
    for n in (50,60):
        for variant in ('original',chosen):
            result=read_json(OUT/'cases'/f'reserve_fixed_{n}_{variant}.json')
            left=economic(ROOT/result['directory'])
            right=economic(completed(f'p{n}',variant))
            pd.testing.assert_frame_equal(left,right,rtol=1e-9,atol=1e-7)
            matches.append(dict(size=n,variant=variant,matched=len(left)))
    hashes={}
    for group in ('reserve_fixed','reserve_daily'):
        for n in SIZES:
            for variant in ('original',chosen,'persistent_liquidity'):
                key=f'{group}_{n}_{variant}'
                result=read_json(OUT/'cases'/(key+'.json'))
                actual=digest(ROOT/result['directory']/'trades.parquet')
                if actual!=result['ledger_sha256']:raise ValueError('Ledger drift for '+key)
                hashes[key]=actual
    return matches,hashes


if __name__=='__main__':
    checks=signal_inputs()
    matches,hashes=verify_outputs()
    result=dict(all_prior_utc_rankings=checks,minute_volume_spot_checks=minute_quote_spots(),
                turnover_prefix_checks=['2025-04-01','2026-06-01'],
                full_pool_parity=matches,ledger_hashes=hashes)
    save_json(OUT/'verification.json',result)
    print('Verified 4,384 daily pool memberships, two prefixes, four full-wallet controls and 24 native ledger hashes.')
