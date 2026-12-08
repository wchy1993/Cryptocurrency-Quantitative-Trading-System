"""Attribute changes in net win count and exits, restricted to identical entry hour/direction."""
from collections import Counter

import pandas as pd

from assess_breakout import Wallet, matched_trades
from funded import HERE, RESULTS, read_json, save_json


def compare(case):
    profile=read_json(HERE/'selection.json')['profile']
    old,new=(Wallet(v,case) for v in ('original',profile))
    matches=matched_trades(old,new)
    pairs=[(i,j) for i,(j,delay) in matches.items() if delay==0]
    counts=Counter()
    examples=[]
    for i,j in pairs:
        left,right=old.book.loc[i],new.book.loc[j]
        label='both_win' if left.profit_abs>0 and right.profit_abs>0 else 'gained_win' if right.profit_abs>0 else 'lost_win' if left.profit_abs>0 else 'neither_win'
        counts[label]+=1
        earlier=right.close_date < left.close_date
        counts['earlier_exit']+=int(earlier)
        counts['same_exit']+=int(right.close_date==left.close_date)
        if earlier and label=='gained_win':
            counts['earlier_exit_gained_win']+=1
        examples.append(dict(pair=left.pair,side='short' if left.is_short else 'long',entry_utc=left.open_date.isoformat(),
                             old_exit_utc=left.close_date.isoformat(),new_exit_utc=right.close_date.isoformat(),
                             old_exit_reason=left.exit_reason,new_exit_reason=right.exit_reason,transition=label,
                             old_net_return_on_first_notional_pct=100*left.normalized_pnl,
                             new_net_return_on_first_notional_pct=100*right.normalized_pnl))
    old_ids,new_ids=({v[k] for v in pairs} for k in (0,1))
    left_only=old.book.drop(index=old_ids)
    right_only=new.book.drop(index=new_ids)
    wins=lambda b:int(b.profit_abs.gt(0).sum())
    difference=wins(new.book)-wins(old.book)
    assert difference==counts['gained_win']-counts['lost_win']+wins(right_only)-wins(left_only)
    out=dict(same_hour_matches=len(pairs),transitions=dict(counts),original_only=len(left_only),candidate_only=len(right_only),
             unmatched_original_wins=wins(left_only),unmatched_candidate_wins=wins(right_only),all_wins_delta=difference)
    concentration={}
    for label,wallet in [('control',old),('candidate',new)]:
        by_pair=wallet.book.groupby('pair').profit_abs.sum().sort_values(ascending=False)
        top=by_pair.index[0]
        other=wallet.book.loc[wallet.book.pair.ne(top),'profit_abs']
        concentration[label]=dict(top_pair=top,top_net_usdt=float(by_pair.iloc[0]),
            share_of_wallet_net_pct=100*float(by_pair.iloc[0]/by_pair.sum()),
            other_recorded_fills_pf=float(other.clip(lower=0).sum()/-other.clip(upper=0).sum()))
    out['net_concentration']=concentration
    save_json(RESULTS/'comparison'/f'exit_attribution_{case}.json',out)
    pd.DataFrame(examples).to_csv(RESULTS/'comparison'/f'matched_trades_{case}.csv',index=False)
    print(case,out)


if __name__=='__main__':
    for case in ('full','reset'):
        compare(case)

