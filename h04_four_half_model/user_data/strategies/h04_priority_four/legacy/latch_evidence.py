"""Pure causal adverse-state observer; staged only if the next experiment needs it."""
import math


def latched_evidence(records, now, profile, side):
    history=sorted((r for r in records if r['closed_at']<=now and math.isfinite(r['r'])
                    and (profile['evidence']=='portfolio' or r['side']==side)),
                    key=lambda r:(r['closed_at'],r['id']))
    active=False;recent=[];activation=None
    for record in history:
        recent=[r for r in recent if r['closed_at']>=record['closed_at']-90*86400]
        recent=(recent+[record])[-int(profile['window']):]
        total=math.fsum(min(10.,r['r']) for r in recent)
        streak=0
        for r in reversed(recent):
            if r['r']>.1:break
            if r['r']<-.1:streak+=1
        if len(recent)<6 or total>=2.:
            active=False;activation=None
        elif total<0 and streak>=int(profile['streak']):
            if not active:activation=record['id']
            active=True
    recent=[r for r in recent if r['closed_at']>=now-90*86400]
    if len(recent)<6:active=False;activation=None
    total=math.fsum(min(10.,r['r']) for r in recent);streak=0
    if total>=2.:active=False;activation=None
    for r in reversed(recent):
        if r['r']>.1:break
        if r['r']<-.1:streak+=1
    return dict(required=active,reason='persistent_adverse' if active else 'normal_entry',
        ids=[r['id'] for r in recent],count=len(recent),capped_r=total,streak=streak,
        latest_close=max((r['closed_at'] for r in recent),default=None),
        state_history_ids=[r['id'] for r in history],activation_trade_id=activation)
