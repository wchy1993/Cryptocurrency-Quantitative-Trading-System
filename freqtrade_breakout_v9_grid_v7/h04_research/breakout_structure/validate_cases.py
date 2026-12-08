"""Verify the immutable ledgers, standalone slots, and final cash for all registered wallets."""
import pandas as pd

from funded import HERE, PROJECT, RESULTS, CASES, digest, read_json, save_json
from extended import PROFILES, hashes_for


def audit():
    selected=read_json(HERE/'selection.json')['profile']
    targets=[(v,'dev') for v in ['original',*PROFILES]]
    targets.extend((v,k) for k in CASES if k!='dev' for v in ['original',selected])
    records={}
    for profile,case in targets:
        key=profile+'_'+case
        r=read_json(RESULTS/(key+'.json'))
        if r['policy']!=profile or r['stage']!=case or r['extra_bps']!=CASES[case][2]:
            raise ValueError('Case identity mismatch: '+key)
        ledger=PROJECT/r['directory']/'trades.parquet'
        if r['trades_sha256']!=digest(ledger) or (profile!='original' and r['engine']['model']!=hashes_for(profile)):
            raise ValueError('Rule or native ledger has changed: '+key)
        trades=pd.read_parquet(ledger).sort_values(['open_date','close_date'],kind='stable')
        overlapping=trades.open_date.lt(trades.close_date.cummax().shift())
        full=r['full']
        if (overlapping.any() or trades.is_open.any() or not trades.enter_tag.str.startswith('bo_').all()
            or len(trades)!=full['trades'] or int(trades.profit_abs.gt(0).sum())!=full['wins']
            or full['initial_equity']!=3000. or abs(3000+trades.profit_abs.sum()-full['end_equity'])>.02):
            raise ValueError('Wallet cash, closed positions or one-slot eligibility failed: '+key)
        records[key]=dict(trades=len(trades),overlapping_positive_duration_positions=int(overlapping.sum()),
                          final_cash_difference_usdt=float(3000+trades.profit_abs.sum()-full['end_equity']))
    save_json(RESULTS/'ledger_checks.json',dict(cases=len(records),wallets=records))
    print('Verified',len(records),'native wallets')


if __name__=='__main__':
    audit()
