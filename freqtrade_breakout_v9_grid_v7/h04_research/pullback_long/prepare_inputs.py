"""Materialize the already verified, prior-day USDT-turnover ranks used by the pool stresses."""
from pathlib import Path
import shutil
import pandas as pd
from replay_long import HERE, PROJECT, WORK, digest, read_json


if __name__=='__main__':
    manifest=read_json(HERE.parent/'rotation_pools/turnover/results/reserve_daily_membership.json')
    record=manifest['files_by_size']['30']
    source=PROJECT/'research/h04_deep/rotation_pools/turnover'/record['file']
    ranks=pd.read_parquet(source)
    pairs=read_json(PROJECT/'user_data/strategies/h04_priority_four/frozen_backtest_reference.json')['exchange']['pair_whitelist']
    assert digest(source)==record['sha256'] and list(ranks.columns)==pairs and ranks.index.is_unique
    WORK.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,WORK/'published50_prior_day_turnover.parquet')
