"""Reconcile the frozen supplemental wallet comparisons, keeping development failure visible."""
from unittest.mock import patch
import numpy as np
import pandas as pd
from locations import *
from edge_comparison import cases
from inputs import PoolMinutes
from report import compact
from validation import selected
import minute_risk

POOLS={'fixed50':'原固定 50','daily30':'原备选 50 内成交额前 30','daily40':'原备选 50 内成交额前 40','outside_a':'旧外部 A','outside_b':'旧外部 B','cohort_e':'新外部 E','cohort_f':'新外部 F'}
NAMES={'quality':'原质量轮动','v2':'V2','v4':'半仓补单版','edge_gate':'加过滤器版'}

def run():
    frozen=read_json(RESULTS/'edge_comparison_freeze.json')
    decision=read_json(RESULTS/'edge_decision.json')
    weights=read_json(RESULTS/'edge_weights.json')
    expected={HERE/'fit_edge.py':weights['fit_source'],HERE/'expected_short_edge.py':weights['feature_source'],
              HERE/'edge_plan.json':weights['plan'],RESULTS/'edge_members.json':frozen['members'],
              HERE/'edge_full_wallet.py':frozen['runner'],RESULTS/'edge_weights.json':frozen['weights']}
    if any(digest(file)!=sha for file,sha in expected.items()):
        raise ValueError('The model, comparison program, or basket changed since the freeze')
    primary=read_json(RESEARCH/'short_v3/results/comparison.json')['panels']
    panel={}
    for pool,name,c in cases('all'):
        r=read_json(RESULTS/'edge_comparison'/f'{pool}_{name}_{c}bp.json')
        ledger=PROJECT/r['directory']/'trades.parquet'
        if (r['engine']['comparison_freeze']!=digest(RESULTS/'edge_comparison_freeze.json') or
            r['trades_sha256']!=digest(ledger) or r['purpose']!='descriptive_after_failed_development_admission'):
            raise ValueError('An independently funded comparison became unsealed')
        if c and (r['capacity']['highest_nonzero_pct']>5.000001 or r['capacity']['zero_volume']):
            raise ValueError('A matched order exceeded observed liquidity')
        f=r['full']
        sums=pd.read_parquet(ledger,columns=['profit_abs','is_short'])
        if not sums.is_short.all() or not np.isclose(3000.+sums.profit_abs.sum(),f['end_equity'],atol=.015):
            raise ValueError('Unable to reconcile account')
        panel.setdefault(pool,{}).setdefault(name,{})[str(c)]=dict(full=f,years=r['years'],months=r['months'],
                            capacity=r['capacity'],directory=r['directory'],ledger_sha=r['trades_sha256'])
    for pool in panel:
        if pool in primary:
            costs=tuple(panel[pool]['edge_gate'])
            for name in ('quality','v2'):
                panel[pool][name]={b:compact(primary[pool][name][b]) for b in costs}
            panel[pool]['v4']={b:compact(selected(pool,int(b))) for b in costs}
    base=panel['fixed50']['edge_gate']['0']
    lookup=minute_risk.read_json
    def fixture(path):
        if path.name=='edge_fixed50_0bp.json':
            return {**base,'ledger_sha256':base['ledger_sha']}
        return lookup(path)
    with patch.object(minute_risk,'read_json',fixture):
        risk=minute_risk.calculate('edge',PoolMinutes())
    members=read_json(RESULTS/'edge_members.json')
    coverage=read_json(RESULTS/'edge_markets.json')
    gaps={p:{k:v.get('missing',0) for k,v in row['coverage'].items() if v.get('missing',0)}
          for p,row in coverage['checks'].items() if any(v.get('missing',0) for v in row['coverage'].values())}
    counts={p:sum(pd.Timestamp(members['active_from'][pair])<=utc(PLAN['primary'][0]) for pair in pairs)
            for p,pairs in members['pools'].items()}
    sources={}
    for name in ('v4','edge_gate'):
        file=PROJECT/panel['fixed50'][name]['0']['directory']/'trades.parquet'
        trades=pd.read_parquet(file,columns=['enter_tag','profit_abs'])
        sources[name]={('model' if key else 'quality'):dict(trades=len(part),wins=int(part.profit_abs.gt(0).sum()),
                        pnl=float(part.profit_abs.sum())) for key,part in trades.groupby(trades.enter_tag.str.startswith('cs1|'))}
    result=dict(purpose='supplemental_after_failed_admission',eligible_for_promotion=decision['passed'],freeze=frozen,
                panels=panel,minute_drawdown_fixed50=risk,unfilled_market_minutes=gaps,initial_eligible_counts=counts)
    result['fixed50_source_contributions']=sources
    save_json(RESULTS/'edge_comparison.json',result)
    text=['# 加过滤器版的三年对照','','这次沿用半仓补单版的信号与仓位，在下单前加入一个固定的岭回归过滤器。它在两年开发期的成交额前 30 币池没有达到预设的 V2 收益门槛，因此未获得替代资格。以下是冻结参数后的补充对照。','','## 原 50 币，3,000 USDT 独立账户','',
          '| 策略 | 期末权益（U） | 三年收益 | 胜率 | 小时最大回撤 | 交易笔数 | 最近一年收益 |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for name,label in NAMES.items():
        z=panel['fixed50'][name]['0'];f=z['full']
        text.append(f"| {label} | {f['end_equity']:,.2f} | {f['return_pct']:+.2f}% | {f['win_rate_pct']:.2f}% | {f['hourly_drawdown_pct']:.2f}% | {f['trades']} | {z['years'][-1]['return_pct']:+.2f}% |")
    text+=['',f"加过滤器版按实际分钟收盘、历史资金费重建的最大回撤为 {risk['dd_pct']:.2f}%。",
           '',f"固定 50 的基础账户中，半仓补单版共成交 {sources['v4']['quality']['trades']} 笔质量轮动单，净赚 {sources['v4']['quality']['pnl']:,.2f} U。加入过滤器后只成交 {sources['edge_gate']['quality']['trades']} 笔质量轮动单，共 {sources['edge_gate']['quality']['pnl']:+,.2f} U。此处按各自独立账户归因，仓位复利和占用也会影响差额。",'','## 成交额重排和外部币池','',
           '| 币池 | 单边总成本 | 原质量轮动收益 | V2 收益 | 加过滤器版收益 | 加过滤器版小时回撤 | 胜率 | 笔数 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for pool,label in POOLS.items():
        for b in ((0,5,10) if pool=='fixed50' else (0,5)):
            f=panel[pool]['edge_gate'][str(b)]['full']
            q,v=(panel[pool][n][str(b)]['full']['return_pct'] for n in ('quality','v2'))
            text.append(f"| {label} | {(8+b)/100:.2f}% | {q:+.2f}% | {v:+.2f}% | {f['return_pct']:+.2f}% | {f['hourly_drawdown_pct']:.2f}% | {f['win_rate_pct']:.2f}% | {f['trades']} |")
    text+=['','主回测为 2023-12-01 至 2026-12-01 UTC，排除终点。A/B 与主窗口共同有数据的部分为 2023-12-01 至 2026-08-01，共 32 个月。单边 0.08% 为基线，0.13% 和 0.18% 包含附加摩擦，并限制每分钟的实际成交量。三条基线和候选均从空仓 3,000 U 独立运行。','',
           '## 模型和外推边界','',
           '岭回归用 2020-12 至 2022-11 的 215 笔已平仓交易拟合，使用 7 个入场前特征。随后 12 个月的 146 笔仅用于检查过滤器。底层 V2 网络本身训练至 2023 年 5 月，分数阈值校准至同年 11 月，这 146 笔不能视作整个交易系统的独立时间检验。','',
           f"新 E、F 各 20 个，与此前 60 个主池及 79 个外部候选均无交集。按当时上一完整月的交易记录逐月纳入，回测起点分别达到资格 {counts['cohort_e']} 和 {counts['cohort_f']} 个，质量轮动需要至少 10 个有效合约。成员及回测方案在查看两池订单结果前锁定，所有池共享同一市场周期，当前可交易合约名单仍有幸存者偏差。",'',
           '第二轮沿用冻结规则，在 E/F 的结果出现后没有再次调参。本轮没有用 C/D 再次评选。','',
           '[模型权重](edge_weights.json) · [提前登记的补充比较](../edge_comparison_plan.json) · [冻结记录](edge_comparison_freeze.json) · [完整指标和逐月结果](edge_comparison.json)']
    if gaps:text+=['','部分合约存在币安公开数据未恢复的分钟或小时。详见完整指标中的 unfilled_market_minutes。']
    (RESULTS/'第二轮三年对照.md').write_text('\n'.join(text)+'\n',encoding='utf-8')

if __name__=='__main__':run()
