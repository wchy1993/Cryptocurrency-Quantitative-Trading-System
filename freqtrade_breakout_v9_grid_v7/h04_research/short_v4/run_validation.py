"""Run the frozen evaluation, recording when the untouched-market boundary was crossed."""
import argparse
from datetime import datetime,timezone
from risk_campaign import choose,batch
from risk_wallet import FINAL,HALF
from locations import *

def run(jobs):
    choose()
    n=read_json(FINAL)['name']
    marker=RESULTS/'validation_start.json'
    if not marker.exists():
        if any(RESULTS.rglob('evaluation_fresh*.json')):
            raise ValueError('An independent-market result exists before the dated freeze')
        save_json(marker,dict(at=datetime.now(timezone.utc).isoformat(),final_sha256=digest(FINAL),
                    data_sha256=digest(RESULTS/'fresh_data.json'),candidate=n,previous_new_pool_results=0))
    elif read_json(marker)['final_sha256']!=digest(FINAL):
        raise ValueError('Nomination changed after opening verification')
    cases=[('fixed50',n,0),('four',n,0),('fresh_c',n,5),('fresh_d',n,5),
           ('fixed50',n,5),('fixed50',n,10)]
    for p in ('daily30','daily40','outside_a','outside_b','fresh_c','fresh_d','daily50','daily60'):
        for b in (0,5):
            cases.extend((p,v,b) for v in ((n,'quality','v2') if p.startswith('fresh_') else (n,)))
    batch([('evaluation',p,v,b) for p,v,b in dict.fromkeys(cases)],jobs)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs',type=int,default=4)
    run(p.parse_args().jobs)
