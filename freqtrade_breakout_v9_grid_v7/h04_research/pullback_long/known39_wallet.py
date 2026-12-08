"""Complete the descriptive 39-contract comparison for the already fixed normal-tier rule."""
from unittest.mock import patch
import pandas as pd
from replay_long import HERE, PROJECT, RESULTS, WORK, START, END, native, SharedCapacity, digest, read_json, sleeve
from locations import FRESH


if __name__=='__main__':
    rule='normal_trail'
    seal=read_json(HERE/'comparison_seal.json')
    assert rule in seal['rules'] and all(digest(PROJECT/k)==v for k,v in seal['model_sha256'].items())
    cfg,_,_,_=native.setup('evaluation','four','quality',5)
    pairs=read_json(RESULTS/'original_outside_5bp.json')['engine']['pairs']
    assert len(pairs)==len(set(pairs))==39
    cfg['exchange']['pair_whitelist']=pairs
    cfg.update(strategy='RefinedCohort',strategy_path=str(HERE),pullback_rule=rule,
               datadir=str(FRESH/'data'),h04_minute_cache=str(FRESH/'minutes'))
    a,b=pd.to_datetime([START,END],utc=True)
    key=RESULTS/'confirmation/normal_trail_known39.json'
    signature=dict(source=digest(HERE/'known39_wallet.py'),lock=digest(HERE/'comparison_seal.json'),
                   pairs=pairs,rule=rule,case='previously examined 39, descriptive')
    with patch.multiple(native,setup=lambda *args:(cfg,FRESH,a,b),receipt=lambda *args:key,CACHE=WORK,
                        signature=lambda:signature,CapacityReplay=SharedCapacity,sleeve=sleeve,
                        pinned_exchange=native.replay_pool.exchange_for):
        native.run('evaluation','four','v2',5)
