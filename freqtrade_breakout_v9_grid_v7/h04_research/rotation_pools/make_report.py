"""Write the local Chinese comparison with its headline numbers read from audited results."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
import numpy as np

from inputs import POOLS, RESEARCH, WORK, read_json, save_json
from pool_evaluation import OUT

LABELS = {'p30':'前 30 币','p40':'前 40 币','p50':'发布版 50 币','p60':'扩展 60 币','mix30':'混合 30 币'}


def draw(results,chosen):
    fonts={f.name for f in font_manager.fontManager.ttflist}
    family=next((f for f in ('Microsoft YaHei','Noto Sans CJK SC','PingFang SC') if f in fonts),None)
    if family:
        plt.rcParams.update({'font.family':[family,'DejaVu Sans'],'axes.unicode_minus':False})
    fig,axes=plt.subplots(1,2,figsize=(9,4.2),sharey=True,layout='constrained')
    rows=np.arange(len(POOLS))
    for ax,(measure,zh,eng) in zip(axes,[('mean_stress5_R','每笔净收益（R，单边再扣 5 基点）','Net R per trade, +5 bps/fill'),
                                          ('max_hourly_dd_pct','小时权益最大回撤（%）','Max hourly drawdown (%)')]):
        for name,shift,color,label in [('original',-.18,'#65758a','原版'),(chosen,.18,'#14776f','候选')]:
            ax.barh(rows+shift,[results[name][p]['test'][measure] for p in POOLS],height=.32,color=color,
                    label=label if family else name)
        ax.axvline(0,color='#45505a',linewidth=.7)
        ax.set_xlabel(zh if family else eng)
        ax.grid(axis='x',alpha=.16)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_yticks(rows,labels=[LABELS[p] if family else p for p in POOLS])
    axes[0].invert_yaxis()
    axes[0].legend(loc='best')
    fig.suptitle('验证期 · 2025-12 至 2026-11' if family else 'Validation · Dec 2025 to Nov 2026')
    fig.savefig(OUT/'heldout.png',dpi=150)
    plt.close(fig)


def main():
    summary=read_json(OUT/'comparison.json')
    selection=read_json(OUT/'selection.json')
    stress=read_json(OUT/'reference_challenge_result.json')
    prefix=read_json(OUT/'causality.json')
    manifest=read_json(WORK/'manifest.json')
    save_json(OUT/'input_hashes.json',manifest)
    results=summary['outcomes']
    chosen=summary['selected']
    alt='固定市场参照' if chosen=='anchor' else '固定市场参照并回避 BTC 与 ETH 同时反弹'
    verdict='满足预先设定的五项验证门槛' if summary['passed'] else '未满足预先设定的全部验证门槛'
    draw(results,chosen)
    base='freqtrade_breakout_v9_grid_v7/h04_research/rotation_pools/'
    ours=results[chosen]
    old=results['original']
    def f(x): return f'{x:+.2f}%'
    def r(x): return f'{x:+.3f}R'
    def link(name,file): return f'[{name}]({base}{file})'
    def fmt(x): return '是' if x else '否'
    lines=['# 空头质量轮动 · 按原名单顺序的补充对照','',
        '本页比较按发布名单顺序截取的币池。用户实际使用的成交额排序，以及每日重排后的三年回测，见[原备选币按成交额重排的主报告](空头质量轮动成交额优化.md)。','',
        f'**候选采用{alt}。在五种可交易币池上，它{verdict}。** 以下均为 3,000 USDT 起步、仅运行空头轮动的模拟账户，评估区间为 2023-12-01 至 2026-11-30 UTC。每个币池各自重新生成信号、竞争一个仓位并逐分钟回放。其他三个策略没有占用该账户。','',
        '## 基线和币池','',
        f'按发布名单的顺序截取时，原版前 30、前 40 和全部 50 个币的三年收益分别为 {f(old["p30"]["full"]["return_pct"])}、{f(old["p40"]["full"]["return_pct"])}、{f(old["p50"]["full"]["return_pct"])}。这里复现了缩池后的收益衰减。用户所述亏损账户的确切名单、资金路径和成交记录未用于这些数值。','',
        '60 币池在原 50 上加了 PORTAL、ACE、COW、BICO、TUT、ATOM、LDO、TIA、GALA、DYDX。这十个合约取自 2026 年 8 月旧研究列出的两组替换币。混合 30 币从全部 60 个合约按固定 SHA-256 顺序取前 30 个，选择时不使用收益。各池有重叠。'+link('每组完整名单','results/pools.json'),'',
        '## 最后一年','',
        '2025-12-01 至 2026-11-30。收益按该独立账户期初至期末的逐小时权益计算，回撤计入持仓浮盈亏。每笔初始止损风险定义为 1R，净盈亏含单边 0.08% 手续费和历史资金费。“压力净 R”还按成交额对每次入场和出场各扣 5 个基点，保留原成交路径。','',
        '| 可交易币池 | 原版收益 | 候选收益 | 原版 → 候选回撤 | 原版 → 候选压力净 R/笔 | 原版 → 候选笔数 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for p in POOLS:
        a,b=old[p]['test'],ours[p]['test']
        lines.append(f"| {LABELS[p]} | {f(a['return_pct'])} | {f(b['return_pct'])} | {a['max_hourly_dd_pct']:.2f}% → {b['max_hourly_dd_pct']:.2f}% | {r(a['mean_stress5_R'])} → {r(b['mean_stress5_R'])} | {a['trades']} → {b['trades']} |")
    lines+=['',f'![验证期各币池压力收益和回撤]({base}results/heldout.png)','','## 三年连续回放','',
            '| 可交易币池 | 原版收益 | 候选收益 | 原版 → 候选最大回撤 | 候选胜率 | 候选笔数 | 候选正收益半年 |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for p in POOLS:
        a,b=old[p]['full'],ours[p]['full']
        positive=sum(x['return_pct']>0 for x in ours[p]['halves'])
        lines.append(f"| {LABELS[p]} | {f(a['return_pct'])} | {f(b['return_pct'])} | {a['max_hourly_dd_pct']:.2f}% → {b['max_hourly_dd_pct']:.2f}% | {b['hit_pct']:.2f}% | {b['trades']} | {positive}/6 |")
    dev=selection['development']
    lines+=['','## 怎样选规则','',
        '原版在白名单内同时计算下行广度、风险调整动量前两名和 72 小时仓位权重。最初的优化用单独观察的发布版 50 个合约作为市场参照，给每个可交易币设置同一时刻可比的门槛。参照名单之外的币只要达到该门槛也能开仓。第二个候选在 BTC 和 ETH 都收在各自 21 小时均线之上时跳过新空单。其余进出场、费用、每次风险和一仓限制沿用原版。','',
        '开发期固定为 2023-12 至 2025-11。两个候选各在 30、40、50 币上至少成交 30 笔，然后比较三个币池中最低的压力净 R/笔。胜者在读取本次候选最后一年收益和扩展币池收益前锁定。原版 50 币的完整三年结果在前次任务里已经看过。','',
        '| 开发期版本 | 前 30 币 | 前 40 币 | 原 50 币 | 三池最低 |','| --- | ---: | ---: | ---: | ---: |']
    for v,label in [('original','原版'),('anchor','固定参照'),('anchor_rebound','固定参照并回避反弹')]:
        vals=[dev[v][p]['mean_stress5_R'] for p in ('p30','p40','p50')]
        lines.append('| '+label+' | '+' | '.join(r(x) for x in [*vals,min(vals)])+' |')
    comp=summary['holdout_comparison']; interval=summary['uncertainty']['worst_pool_delta_ci95']
    criteria=summary['criteria']
    words=['五池测试期压力收益均为正','五池测试期账户收益均为正','各池至少 15 笔','池中最差压力收益改善','各池中最深回撤持平或降低']
    lines+=['','，'.join(f'{w}（{fmt(v)}）' for w,v in zip(words,criteria.values()))+'。','',
         f"验证期五池最低压力净 R/笔从 {r(comp['original']['worst_stress5'])} 变为 {r(comp[chosen]['worst_stress5'])}。按相邻三个月成块、让所有币池共享同一组月份做 20,000 次配对重抽样，最差币池改善值的描述性 95% 区间为 [{interval[0]:+.3f}, {interval[1]:+.3f}]R。验证期只有 12 个月，且初版规则由事后固定的 50 币开发。"+link('完整逐期结果','results/comparison.json'),'',
         '## 改换市场参照和新增币种','',
         f"以 60 币为基准比较相同币种、相同时刻的可入场信号和标签。原版前 30 币有 {old['p30']['shared_asset_offer_differences_vs_p60']} 处变动，前 40 币有 {old['p40']['shared_asset_offer_differences_vs_p60']} 处。候选五个币池中，相同市场事件的信号和标签全部一致。持仓竞争和可选标的仍会改变成交和收益。物理截断两次后重算了全部 {prefix['prefixes'][0]['assets']} 个合约，复核了对应历史信号和仓位权重。"+link('截断核验','results/causality.json'),'',
         f"另做了完全更换参照市场的压力测试。交易名单固定为前 30 币，参照换成另外 30 个合约，交易名单与参照的交集为零。三年收益 {f(stress['full']['return_pct'])}，最后一年 {f(stress['test']['return_pct'])}，最后一年回撤 {stress['test']['max_hourly_dd_pct']:.2f}%，压力净收益 {r(stress['test']['mean_stress5_R'])}/笔。参照从 50 只缩到 30 只后，“前两名”的筛选也变宽。"+link('完全不同参照的结果','results/reference_challenge_result.json'),'',
         f"60 币候选在新增十币上共成交 {ours['p60']['new_contracts_full']['trades']} 笔，三年合计 {ours['p60']['new_contracts_full']['sum_R']:+.2f}R。和 50 币候选相比，60 币与之共同开仓 {ours['p60']['entries_vs_p50']['common']} 次，60 币独有 {ours['p60']['entries_vs_p50']['only_p60']} 次，50 币独有 {ours['p60']['entries_vs_p50']['only_p50']} 次。只允许持有一张空单，增加币种同时会挤掉别的机会。",'',
         '## 数据和复核','',
         f"扩展十币用了 {manifest['archives']:,} 个币安 USD-M 月度行情、标记价格与资金费归档，逐文件核对官方 SHA-256。扩展合约自上市或研究起点至期末的真实 1 分钟序列合计缺 {sum(v.get('missing_minutes_inside_lifetime',0) for v in manifest['files'].values())} 分钟。原版 50 币逐笔与冻结账户对齐。合约精度及数量限制使用快照，固定名单仍有幸存者偏差。"+link('输入文件摘要','results/input_hashes.json')+' · [币安公开数据说明](https://github.com/binance/binance-public-data)','',
         f"候选在五组独立账户中，单笔成交量超过该合约当分钟总成交量的分钟数分别为 "+'、'.join(f"{LABELS[p]} {ours[p]['volume_full']['above100']}/{ours[p]['volume_full']['minutes']}" for p in POOLS)+'。这些账户按分钟行情撮合，盘口队列和真实冲击仍无法由 K 线确认。','',
         '代码位于桌面研究副本。数据准备完成后，在项目的 freqtrade_breakout_v9_grid_v7 目录运行下列命令可重放全部对照和额外检查。','',
         '```powershell','py -3.12 -X utf8 h04_research/rotation_pools/run_study.py --jobs 2','py -3.12 -X utf8 h04_research/rotation_pools/challenge.py','py -3.12 -X utf8 h04_research/rotation_pools/verify_causality.py','py -3.12 -X utf8 h04_research/rotation_pools/make_report.py','```','',
         link('选中规则与冻结结果','results/selection.json')+' · '+link('参数和评估门槛','protocol.json')+' · '+link('信号计算代码','reference_signals.py')]
    target=RESEARCH.parent.parent/'空头质量轮动跨币池优化.md'
    target.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(target)


if __name__=='__main__':
    main()
