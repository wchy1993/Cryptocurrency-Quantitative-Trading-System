"""Accept the previous state only when every risk and exit parameter agrees."""
import hashlib
import json
LEGACY_SHA256 = '089c5bac5df894cc03fbb3eec1cf2dc1e23270163c616f29b4dc809ad93ba272'
ENTRY_ONLY_KEYS = {'entry_logic','entry_close_min','entry_volume_min','quality_scope','v2_mode','strong_gate'}
V2_SHA256 = '2513d96c8c1b0e75ac8e174334729076cad5e58ace7250792bafa7522adccd5d'
R2_SHA256 = '5dfdc81b50b706742e7535c02a382990559df44cbeeaf91f7ed27acb40255348'

def compatible_state_hashes(raw, package):
    previous=(package/'legacy_parameters_v1.json').read_bytes()
    if hashlib.sha256(previous).hexdigest()!=LEGACY_SHA256:
        raise ValueError('Legacy state contract checksum mismatch')
    v2=(package/'legacy_parameters_v2.json').read_bytes()
    if hashlib.sha256(v2).hexdigest()!=V2_SHA256 or hashlib.sha256(raw).hexdigest()!=R2_SHA256:
        raise ValueError('Unapproved R2 state migration')
    current,new=json.loads(raw),json.loads(v2)
    additions={'research_breakout_probe','research_breakout_structure','research_breakout_refinement'}
    if set(current)-set(new)!=additions or any(current.get(k)!=v for k,v in new.items()):
        raise ValueError('R2 migration changes an existing position or portfolio parameter')
    old=json.loads(previous)
    ignored={'box_parameters','box_math_module'}
    if {k:v for k,v in old.items() if k not in ignored}!={k:v for k,v in new.items() if k not in ignored}:
        raise ValueError('State compatibility changes portfolio parameters')
    a,b=old['box_parameters'],new['box_parameters']
    if set(b)-set(a)!=ENTRY_ONLY_KEYS or any(b.get(k)!=v for k,v in a.items()):
        raise ValueError('State compatibility changes position or exit rules')
    if old['box_math_module']!='long_signal_math' or new['box_math_module']!='logic_v2_math':
        raise ValueError('Unknown state compatibility transition')
    return frozenset((R2_SHA256,V2_SHA256,LEGACY_SHA256))
