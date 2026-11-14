from pathlib import Path
import ast
import numpy as np
import pandas as pd
import pytest
from h04_priority_four.legacy.BreakoutV9GridV7Freqtrade import _causal_signal_cap


@pytest.mark.parametrize('limit,gap',[(1,0),(1,6),(2,12),(3,25)])
def test_optimized_cap_preserves_exact_full_history_state(limit,gap):
    root=Path(__file__).resolve().parents[2]
    path=root/'tests/fixtures/h04_frozen/BreakoutV9GridV7Freqtrade.py'
    source=path.read_text();tree=ast.parse(source)
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_causal_signal_cap')
    scope={'np':np,'pd':pd,'Series':pd.Series}
    exec(compile(ast.get_source_segment(source,function),str(path),'exec'),scope)
    dates=pd.Series(pd.date_range('2024-01-01 17:00',periods=6000,freq='h',tz='UTC'))
    rng=np.random.default_rng(6)
    for density in [0.,.05,.5,1.]:
        signal=pd.Series(rng.random(len(dates))<density)
        expected=scope['_causal_signal_cap'](signal,dates,limit,gap)
        pd.testing.assert_series_equal(_causal_signal_cap(signal,dates,limit,gap),expected)
