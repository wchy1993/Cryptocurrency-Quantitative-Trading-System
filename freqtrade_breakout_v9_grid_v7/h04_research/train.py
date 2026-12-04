"""Pretrain on past market moves; fit H04 trades and select a gate before 2026."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from torch import nn

from model import HOURS, SCHEMA, SEQUENCE, STATIC, EntryGate, eligible, examples, joint_score, normalize, numpy_outputs, windows
from prepare import ROOT, STORE, TEST_FROM, VALID_FROM, digest, read_json, save_json

SEED = 404
BEGIN = pd.Timestamp('2023-12-01', tz='UTC')
ARTIFACT = Path(__file__).resolve().parent/'results'/'h04_tcn.npz'
CONTROL = STORE/'runs'/'baseline'


class TemporalModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Conv1d(len(SEQUENCE), 10, 3)
        self.second = nn.Conv1d(10, 10, 3, dilation=2)
        self.pretrain_head = nn.Linear(20, 2)
        self.hidden = nn.Linear(20 + len(STATIC), 10)
        self.dropout = nn.Dropout(.15)
        self.output = nn.Linear(10, 2)

    def encode(self, x):
        h = self.second(self.first(x.transpose(1,2)).relu()).relu()
        return torch.cat((h[:,:,-1], h.mean(dim=2)), dim=1)

    def forward(self, x, context):
        h = self.hidden(torch.cat((self.encode(x), context), dim=1)).relu()
        return self.output(self.dropout(h))


def scaler(x):
    q1, center, q3 = np.percentile(x, [25,50,75], axis=0)
    scale = (q3-q1)/1.349
    scale = np.where(scale<1e-6, x.std(axis=0), scale)
    return center.astype('float32'), np.maximum(scale, 1e-6).astype('float32')


def accepted_stops():
    stops = {}
    with (CONTROL/'actual_order_sizing.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            now = pd.Timestamp(row['time'])
            if now >= TEST_FROM:
                break
            if (row['event'] == 'resolved' and row.get('reason') == 'accepted'
                    and str(row.get('entry_tag')).startswith('bo_')):
                stops[row['pair'], now, row['entry_tag']] = row['trials'][-1]['stop']
    return stops


def market_examples(book, rng):
    # Each 8h target and its 24h input must be completely known before July 2025.
    time = pd.DatetimeIndex(book.date)
    stamps = time.as_unit('s').asi8
    allowed = ((time+pd.Timedelta(hours=1)>=BEGIN) & (time+pd.Timedelta(hours=9)<VALID_FROM)
               & book.member.to_numpy(bool) & book.age.ge(1440).to_numpy() & (stamps//3600%8==0))
    positions = np.flatnonzero(allowed)
    positions = positions[positions+8 < len(book)]
    positions = positions[stamps[positions+8]-stamps[positions] == 8*3600]
    positions = rng.choice(positions, size=min(len(positions),320), replace=False)
    side = rng.choice([-1,1], len(positions))
    x, valid = windows(book, positions, side)
    c, atr = book.close.to_numpy(), book.atr.to_numpy()
    outcome = side*(c[positions+8]-c[positions])/atr[positions]
    valid &= np.isfinite(outcome)
    return x[valid], outcome[valid]


def dataset():
    freeze = read_json(CONTROL/'frozen.json')
    if digest(CONTROL/'trades.parquet') != freeze['files']['trades.parquet']:
        raise ValueError('Training ledger changed after baseline freeze')
    trades = pd.read_parquet(CONTROL/'trades.parquet', filters=[('close_date','<',TEST_FROM)])
    trades = trades[trades.enter_tag.str.startswith('bo_')].copy()
    equity = pd.read_parquet(CONTROL/'hourly_equity.parquet', filters=[('hour_utc','<',TEST_FROM)]).equity
    stops = accepted_stops()
    records, sequences, contexts, markets, moves = [], [], [], [], []
    skipped = 0
    rng = np.random.default_rng(SEED)
    pairs = read_json(ROOT/'config.gui.json')['exchange']['pair_whitelist']
    for pair in pairs:
        stem = pair.replace('/','_').replace(':','_')
        book = pd.read_feather(STORE/'features'/f'{stem}.feather')
        book = book.loc[book.date + pd.Timedelta(hours=1) < TEST_FROM].reset_index(drop=True)
        xm, ym = market_examples(book, rng)
        markets.append(xm)
        moves.append(ym)
        closed = trades[trades.pair.eq(pair)].sort_values('open_date')
        available = pd.DatetimeIndex(book.date) + pd.Timedelta(hours=1)
        pos = available.get_indexer(closed.open_date)
        if (pos<0).any() or not eligible(book)[pos].all():
            raise ValueError(f'Native entry cannot be tied to its completed H04 candle for {pair}')
        x, s, valid = examples(book, pos)
        for j, trade in enumerate(closed.itertuples()):
            side = -1 if trade.is_short else 1
            if np.sign(book.family.iloc[pos[j]]) != side:
                raise ValueError('Native trade direction differs from H04 family')
            if not valid[j]:
                skipped += 1
                continue
            first = next(o for o in trade.orders if o['ft_is_entry'])
            stop = stops[pair,trade.open_date,trade.enter_tag]
            price = first['safe_price']
            initial_risk = first['amount']*(side*(price-stop) + trade.fee_open*price + trade.fee_close*stop)
            if initial_risk <= 0:
                raise ValueError('Non-positive frozen first-fill risk')
            reference = equity.asof(trade.open_date-pd.Timedelta(hours=1))
            if not np.isfinite(reference) or reference <= 0:
                raise ValueError('Missing pre-entry account valuation')
            records.append(dict(pair=pair, open_date=trade.open_date, close_date=trade.close_date,
                                family=int(book.family.iloc[pos[j]]), won=int(trade.profit_abs>0),
                                net_r=trade.profit_abs/initial_risk, account_fraction=trade.profit_abs/reference))
            sequences.append(x[j])
            contexts.append(s[j])
    return (pd.DataFrame(records), np.stack(sequences), np.stack(contexts),
            np.concatenate(markets), np.concatenate(moves), skipped)


def learn(network, x, y, epochs, context=None):
    pretraining = context is None
    opt = torch.optim.AdamW(network.parameters(), lr=.002 if pretraining else .001, weight_decay=.015)
    tensor_x = torch.from_numpy(x)
    tensor_y = torch.tensor(y, dtype=torch.float32)
    tensor_s = None if pretraining else torch.from_numpy(context)
    network.train()
    for _ in range(epochs):
        for ids in torch.randperm(len(y)).split(128 if pretraining else 32):
            out = (network.pretrain_head(network.encode(tensor_x[ids])) if pretraining
                   else network(tensor_x[ids], tensor_s[ids]))
            value = tensor_y[ids]
            loss = (nn.functional.binary_cross_entropy_with_logits(out[:,0], (value>0).float())
                    + .4*nn.functional.smooth_l1_loss(out[:,1], torch.asinh(value.clamp(-4,16))))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 2.)
            opt.step()
    network.eval()


def choose(validation, scores):
    # Only the six calibration months select the operating point. Kept/removed
    # baseline outcomes are a proxy; the separate minute replay resolves interactions.
    candidates = []
    win = validation.won.mean()
    for scope in ('all','continuation'):
        pool = (np.ones(len(validation),dtype=bool) if scope=='all'
                else validation.family.abs().eq(2).to_numpy())
        if pool.sum()<12:
            continue
        for fraction in (.05,.10,.15,.20):
            threshold = float(np.quantile(scores[pool],fraction))
            removed = pool & (scores < threshold)
            if not removed.any() or removed.mean()>.22:
                continue
            kept = validation.loc[~removed]
            gain = -float(validation.loc[removed,'account_fraction'].sum())*100
            delta = float(kept.won.mean()-win)*100
            halves = (validation.open_date < pd.Timestamp('2025-10-01',tz='UTC')).to_numpy()
            split = [-float(validation.loc[removed & part,'account_fraction'].sum())*100 for part in (halves,~halves)]
            candidates.append(dict(scope=scope, quantile=fraction, threshold=threshold, vetoes=int(removed.sum()),
                                   win_delta_pp=delta, proxy_gain_pct=gain, half_proxy_gain_pct=split))
    if not candidates:
        raise ValueError('Too few validation outcomes to select an operating point')
    def quality(c):
        # Favor simultaneous improvement, then consistency in both halves.
        both = c['win_delta_pp']>0 and c['proxy_gain_pct']>0
        merit = c['win_delta_pp'] + .4*np.clip(c['proxy_gain_pct'],-10,10)
        return both, both and min(c['half_proxy_gain_pct'])>=0, merit, -c['vetoes']
    return max(candidates,key=quality), candidates


def train():
    report_path = ARTIFACT.with_name('training.json')
    if report_path.exists():
        locked = read_json(report_path)
        if (digest(ARTIFACT) != locked['artifact_sha256'] or digest(CONTROL/'frozen.json') != locked['baseline_sha256']
                or digest(Path(__file__)) != locked['train_code_sha256']
                or digest(Path(__file__).with_name('model.py')) != locked['inference_code_sha256']):
            raise ValueError('The frozen learning run differs from this artifact, control or source')
        print('Verified existing frozen model', locked['artifact_sha256'])
        return
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    table, x, s, market, move, skipped = dataset()
    fit = table.close_date.lt(VALID_FROM).to_numpy()
    valid = (table.open_date.ge(VALID_FROM) & table.close_date.lt(TEST_FROM)).to_numpy()
    if (fit & valid).any() or min(fit.sum(),valid.sum()) < 15:
        raise ValueError('Insufficient disjoint chronological partitions')
    center, scale = scaler(x[fit].reshape(-1,x.shape[2]))
    static_center, static_scale = scaler(s[fit])
    xx = normalize(x, center, scale)
    ss = normalize(s, static_center, static_scale)
    net = TemporalModel()
    learn(net, normalize(market,center,scale), move, 8)
    learn(net, xx[fit], table.net_r[fit].to_numpy(), 36, ss[fit])
    with torch.no_grad():
        reference = net(torch.from_numpy(xx[valid]),torch.from_numpy(ss[valid])).numpy()
    weights = {k:v.detach().numpy() for k,v in net.state_dict().items() if not k.startswith('pretrain_head')}
    arrays = dict(sequence_center=center, sequence_scale=scale, static_center=static_center, static_scale=static_scale, **weights)
    portable = numpy_outputs(arrays, x[valid], s[valid])
    np.testing.assert_allclose(portable, reference, atol=3e-6, rtol=1e-5)
    scores = joint_score(portable)
    selected, candidates = choose(table[valid], scores)
    meta = dict(schema=SCHEMA, hours=HOURS, sequence=SEQUENCE, static=STATIC, seed=SEED,
                active_from=TEST_FROM.isoformat(), train_end_exclusive=VALID_FROM.isoformat(),
                threshold=selected['threshold'], scope=selected['scope'],
                baseline_sha256=digest(CONTROL/'frozen.json'))
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ARTIFACT.parent) as temp:
        saved = Path(temp)/ARTIFACT.name
        np.savez_compressed(saved, metadata=json.dumps(meta), **arrays)
        gate = EntryGate(saved)
        if not np.array_equal(joint_score(gate.outputs(x[valid],s[valid]))<gate.threshold, scores<gate.threshold):
            raise ValueError('Serialized model disagrees at the selected boundary')
        saved.replace(ARTIFACT)
    report = dict(artifact_sha256=digest(ARTIFACT), baseline_sha256=meta['baseline_sha256'],
                  train_code_sha256=digest(Path(__file__)), inference_code_sha256=digest(Path(__file__).with_name('model.py')),
                  seed=SEED, market_pretrain_windows=len(move), trained_parameters=sum(v.size for v in weights.values()),
                  train_trades=int(fit.sum()), validation_trades=int(valid.sum()),
                  purged_at_training_cut=int((~fit & ~valid).sum()), missing_feature_trades=skipped,
                  latest_training_exit=str(table.close_date[fit].max()), latest_validation_exit=str(table.close_date[valid].max()),
                  max_portable_output_error=float(np.max(abs(portable-reference))),
                  selected=selected, candidates=candidates)
    save_json(report_path, report)
    print(json.dumps({k:v for k,v in report.items() if k!='candidates'},indent=2))


if __name__ == '__main__':
    train()
