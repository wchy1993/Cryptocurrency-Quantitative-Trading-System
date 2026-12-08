"""Publish the verified native metrics, including all attempted development rules."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import NullFormatter
import pandas as pd

from funded import HERE, RESULTS, read_json


LABELS = dict(original='原 H04', probe='按形态分配首仓', retest='弱突破回踩确认',
              failure='破位失败退出', probe_failure='分配首仓＋失败退出', retest_failure='回踩确认＋失败退出',
              expansion='增补压缩突破', accepted_floor='确认突破后保护浮盈')
CASES = dict(full='35 个月连续复利', reset='2026 年 1–11 月重置为 3,000 U',
             strict='全 50 币行情均就绪', top30='上一日成交额前 30', cost10='单边综合成本 0.18%',
             published='发布费率、无成交量上限')
MODELS = dict(probe='结构延续多单按突破幅度、价格运行效率及收盘位置连续调整首仓。原预算内的余仓需行情继续走强才能补入。',
              retest='原延续信号中形态最弱的一组延迟一小时。原止损仍有效，只有收回突破位，且末两根 15 分钟线确认后才允许开仓。',
              failure='最初 12 小时内，持仓浮亏且收盘退回原突破位，并有连续收盘或最后半小时继续走弱的证据才退出。',
              probe_failure='结构延续信号按形态调整首仓，持仓浮亏且收盘持续跌回原突破位时提早退出。',
              retest_failure='弱延续信号额外等一小时确认后入场。持仓浮亏且收盘持续退回原突破位时提早退出。',
              expansion='原 H04 信号以外，加入有量能、方向、横截面强度和两根 15 分钟收盘确认的双向压缩突破，仅使用原预算的一半。',
              accepted_floor='结构延续多单在连续三根已收盘分钟线站上首笔成交价加一个初始风险距离后，将保护价升至当前平均成本、双边手续费和 0.15 倍初始风险距离之和。原脉冲单仍由原策略管理。')


def number(x, fmt='.2f'):
    return format(x, fmt) if x is not None else '—'


def wallet_row(label, b):
    return '| ' + ' | '.join([label, f"{b['end_equity']:,.2f}", f"{b['return_pct']:+,.2f}%",
        number(b['win_rate_pct'])+'%', number(b['profit_factor'],'.3f'), number(b['minute_dd_pct'])+'%',
        str(b['trades']),number(b['daily_sharpe']),number(b['calmar'])]) + ' |'


def curve(nominee):
    frame = pd.read_csv(RESULTS/'daily_equity_full.csv',parse_dates=['utc']).set_index('utc')
    fresh = pd.read_csv(RESULTS/'daily_equity_reset.csv',parse_dates=['utc']).set_index('utc')
    available={f.name for f in font_manager.fontManager.ttflist}
    font=next((f for f in ('Microsoft YaHei','Noto Sans CJK SC','SimHei') if f in available),None)
    if font:
        plt.rcParams.update({'font.family':font,'axes.unicode_minus':False})
    titles = ['2024 年 1 月至 2026 年 11 月连续复利','2026 年 1 月起独立重置为 3,000 USDT'] if font else ['January 2024 to November 2026','Fresh 3,000 USDT account in January 2026']
    names = ('原版 H04',LABELS[nominee]) if font else ('Original H04',nominee.replace('_',' '))
    fig,axes = plt.subplots(2,1,figsize=(10,6.8),constrained_layout=True,gridspec_kw={'height_ratios':[1.4,1.]})
    for ax,df,title in zip(axes,[frame,fresh],titles):
        for profile,name,color in [('original',names[0],'#475569'),(nominee,names[1],'#087e82')]:
            ax.plot(df.index,df[profile],label=name,color=color,linewidth=1.65)
        ax.set_title(title,loc='left',fontsize=12)
        ax.set_yscale('log')
        bottom,top = ax.get_ylim()
        ax.set_yticks([v for v in (3000,5000,10000,20000,30000,50000,100000,200000) if bottom<=v<=top])
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:,.0f}'))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(df.index[0],df.index[-1])
        ax.grid(axis='y',which='both',alpha=.18)
        ax.set_ylabel('权益 USDT（对数轴）' if font else 'USDT (log scale)')
        ax.spines[['right','top']].set_visible(False)
        ax.legend(loc='upper left',frameon=False)
    axes[0].axvline(pd.Timestamp('2026-01-01',tz='UTC'),color='#b45309',linestyle=':',lw=1)
    axes[0].text(pd.Timestamp('2026-01-05',tz='UTC'),.98,'确认期开始' if font else 'Confirmation',fontsize=9,
                 color='#92400e',va='top',transform=axes[0].get_xaxis_transform())
    fig.savefig(RESULTS/'equity.png',dpi=150)
    plt.close(fig)


def publish():
    lock = read_json(HERE/'selection.json')
    nominee = lock['profile']
    data = {case:read_json(RESULTS/'comparison'/f'{case}.json') for case in CASES if (RESULTS/'comparison'/f'{case}.json').is_file()}
    if not {'full','reset','top30','cost10','strict'} <= data.keys():
        raise ValueError('Primary, reset, opportunity pool, readiness and cost comparisons are required')
    if not (RESULTS/'comparison/big_moves_full.json').is_file():
        raise ValueError('Independent opportunity evidence is required')
    curve(nominee)
    solid = lambda a,b: all(b[k] > a[k] for k in ('return_pct','win_rate_pct','profit_factor')) and b['minute_dd_pct'] <= a['minute_dd_pct']
    primary = {case:solid(r['control']['full'],r['candidate']['full']) for case,r in data.items()}
    passed = lock['eligible'] and all(primary[k] for k in ('full','reset','strict','top30','cost10'))
    reset = data['reset']
    report = ['# H04 突破策略独立账户对照','',
        ('候选满足全部预定比较条件，可进入冻结参数的独立模拟观察。' if passed else '建议实盘保留现行 H04，候选单独模拟观察。')+
        '开发期按预先登记的顺序选出「'+LABELS[nominee]+'」。'+MODELS[nominee],'',
        '两版均从 3,000 USDT 起步。覆盖 UTC 2024-01-01 零点至 2026-11-30 结束，共 35 个月。传统脉冲和结构延续两个入口共用一个 H04 仓位，按 H04 独立账户计算复利。','',
        '## 同口径连续账户与独立重置','',
        '| 场景和策略 | 期末 USDT | 累计净收益率 | 净胜率 | PF | 分钟最大回撤 | 平仓 | 日夏普 | 卡玛 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for case,r in data.items():
        for role,model in [('control','original'),('candidate',nominee)]:
            report.append(wallet_row(CASES[case]+' · '+LABELS[model],r[role]['full']))
    a,b=(data['full'][role]['full'] for role in ('control','candidate'))
    if 'published' in data:
        cap=[data['published'][role]['capacity'] for role in ('control','candidate')]
        report += ['',f"沿用发布回测的无成交量上限设置，原版有 {cap[0]['above100']} 个币种成交分钟、候选有 {cap[1]['above100']} 个币种成交分钟的模拟订单量超过该币整分钟市场总量。峰值分别为该分钟成交量的 {cap[0]['highest_nonzero_pct']/100:.1f} 倍和 {cap[1]['highest_nonzero_pct']/100:.1f} 倍。实盘判断使用上表有 5% 参与上限的口径。"]
    att=read_json(RESULTS/'comparison/exit_attribution_full.json')
    tr=att['transitions']
    old_c,new_c=(att['net_concentration'][role] for role in ('control','candidate'))
    report += ['',f"原版净盈利贡献最大的合约为 {old_c['top_pair']}，占全期净利润 {old_c['share_of_wallet_net_pct']:.1f}%。候选的 {new_c['top_pair']} 占 {new_c['share_of_wallet_net_pct']:.1f}%。仅从固定成交账本移除各自贡献最大的合约后，剩余交易 PF 分别为 {old_c['other_recorded_fills_pf']:.2f} 和 {new_c['other_recorded_fills_pf']:.2f}。该拆分没有重新分配空出的仓位或资金。"]
    report += ['',f"完整账户中，原版盈利单合计 {a['gross_wins']:,.2f} U、亏损单合计 {a['gross_losses']:,.2f} U。候选分别为 {b['gross_wins']:,.2f} U 和 {b['gross_losses']:,.2f} U。两版同币、同向且同小时开仓的 {att['same_hour_matches']} 笔中，{tr.get('gained_win',0)} 笔由非盈利转为盈利，{tr.get('lost_win',0)} 笔由盈利转为非盈利。风险保护也会提前结束原本能走得更远的盈利单。 [同期开仓逐笔对照](results/comparison/matched_trades_full.csv)"]
    report += ['','累计收益含复利。PF 为每笔扣除成本、资金费后的盈利金额总和除以亏损金额总和的绝对值。回撤按分钟收盘盯市，日夏普使用 UTC 日收益、零无风险利率及 365 日年化。卡玛采用同一段年化复利除以分钟最大回撤。','',
        '![两次回放的日终权益](results/equity.png)','','## 分年度与确认期分段','',
        '| 区间和策略 | 期末 USDT | 区间净收益率 | 净胜率 | PF | 区间分钟回撤 | 平仓 | 日夏普 | 卡玛 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for case,periods in [('full','years'),('reset','quarters')]:
        for a,b in zip(data[case]['control'][periods],data[case]['candidate'][periods],strict=True):
            label=a['start']+' 至 '+str((pd.Timestamp(a['end_exclusive'])-pd.Timedelta(days=1)).date())
            report.extend([wallet_row(label+' · 原版',a),wallet_row(label+' · 候选',b)])
    report += ['','年度表来自同一连续账户。季度表来自 2026 年重新入金的独立账户，最后一段只有 10 月和 11 月。年、季度边界按当时持仓盯市。分段胜率和 PF 按平仓时刻归属。','','## 抓住了多少机会','',
        '| 区间 | 配对的原版前 10% 大赢家 | 配对后仍盈利 | 原头部净收益保留比例 | 同小时配对／晚一小时配对 | 新增／原版未覆盖 |',
        '|---|---:|---:|---:|---:|---:|']
    for case in ('full','reset','strict','top30'):
        c=data[case]['capture']
        report.append(f"| {CASES[case]} | {c['top_matched']}/{c['top']} | {c['top_matched_profitable']}/{c['top']} | {c['top_normalized_pnl_retention_pct']:.1f}% | {c['exact']}/{c['plus_one_hour']} | {c['candidate_unmatched']}/{c['baseline_unmatched']} |")
    report += ['','配对采用同币、同向，同开仓小时优先，其次允许晚一小时。一对一匹配。前 10% 按原版每笔净盈利除以第一笔真实成交名义金额排序，避免后期账户变大主导排序。这里的“新增”涵盖换交易时点和换标的。','',
        '| 独立市场行情事件 | 符合条件的事件 | 原版持仓覆盖 | 候选持仓覆盖 | 新抓／错过原版 |','|---|---:|---:|---:|---:|']
    for case in ('full','reset'):
        moves=read_json(RESULTS/'comparison'/f'big_moves_{case}.json')
        for side,title in [('long','向上'),('short','向下')]:
            v=moves['summary'][side]
            report.append(f"| {CASES[case]} · {title} | {v['events']} | {v['control']} | {v['candidate']} | {v['added']}/{v['missed']} |")
    report += ['','独立事件用上一交易区间的 24 小时通道定义。成熟且可交易的币在已收盘小时线上刚突破通道，同币同向至少间隔 24 小时。仅事后统计接下来 24 小时内分钟收盘继续走出两个信号 ATR 的事件。持有同币同向头寸跨越第一次达到目标的整分钟才计覆盖。每次可同时出现多个币的机会，H04 一次只有一个仓位。此标签只用于评价。','',
        '## 筛选与不确定性','','2024、2025 两年用于规则开发和排序。前六个候选在启动候选回放前登记。随后根据开发期 67 笔曾达到 +1R 的延续单中有 22 笔最终亏损，增设一次浮盈保护检验。排名冻结后只让一个候选进入 2026 年确认。开发期每个版本均披露如下。','',
        '| 开发期版本 | 累计净收益率 | 净胜率 | PF | 分钟最大回撤 | 平仓 | 头部机会 | 所有门槛 |','|---|---:|---:|---:|---:|---:|---:|---|']
    for k,y in [('original',{'audit':lock['development_baseline']}),*lock['development'].items()]:
        v=y['audit']['full']; opportunity=y.get('opportunity',{})
        report.append(f"| {LABELS[k]} | {v['return_pct']:+,.2f}% | {v['win_rate_pct']:.2f}% | {v['profit_factor']:.3f} | {v['minute_dd_pct']:.2f}% | {v['trades']} | "+(f"{opportunity['top_matched']}/{opportunity['top']}" if opportunity else '参照')+' | '+('参照' if k=='original' else '满足' if y['eligible'] else '未同时满足')+' |')
    ci = reset['paired_month_blocks']
    regime_section = ['','### 入场时的市场环境','',
        '以进场前最后一根已收盘 BTC 小时线的 24 小时有向效率系数分组。达到 +0.35 为上行，低于或等于 −0.35 为下行，其余为震荡。此分类仅用于检查策略在不同环境中的结果。','',
        '| 35 个月市场环境 | 原版笔数 | 候选笔数 | 原版胜率 | 候选胜率 | 原版 PF | 候选 PF |',
        '|---|---:|---:|---:|---:|---:|---:|']
    regimes = data['full']['btc_24h_signed_er_regimes']
    for key,label in [('up','上行'),('range','震荡'),('down','下行')]:
        a,b = (regimes[s].get(key,{}) for s in ('control','candidate'))
        regime_section.append(f"| {label} | {a.get('trades',0)} | {b.get('trades',0)} | {number(a.get('win_rate_pct'))}% | {number(b.get('win_rate_pct'))}% | {number(a.get('profit_factor'),'.3f')} | {number(b.get('profit_factor'),'.3f')} |")
    report += regime_section
    report += ['','开发门槛要求累计净收益、胜率、PF 同升，分钟回撤不增加，交易笔数至少保留 85%，头部机会至少保留 80%。如全数未达标，排名第一仅供诊断。','',
        f"2026 年独立账户以连续 3 个月为块成对抽取 6,000 次。候选减原版的胜率差 95% 区间为 {ci['win_rate_delta_pp'][0]:+.2f} 至 {ci['win_rate_delta_pp'][2]:+.2f} 个百分点，PF 差为 {ci['profit_factor_delta'][0]:+.2f} 至 {ci['profit_factor_delta'][2]:+.2f}。仅有 11 个月且相邻月份相关，历史开发也曾使用过这段市场。这里无法证明未来优势。",'',
        '## 执行边界与复核材料','',
        f"- 主基线逐笔重建了原版 {data['full']['control']['fill_check']['actual_fills']} 次和候选 {data['full']['candidate']['fill_check']['actual_fills']} 次真实历史 K 线上的模拟成交。超出对应分钟高低区间的笔数分别为 {data['full']['control']['fill_check']['outside_minute_high_low']} 和 {data['full']['candidate']['fill_check']['outside_minute_high_low']}。容量限制下最长退出等待分别为 {data['full']['control']['max_delay']} 和 {data['full']['candidate']['max_delay']} 分钟。",
        '- 基线单边 8 个基点手续费，加 5 个基点模拟滑点，两边均收取。压力回放提高至 10 个基点滑点。成本以成交金额扣除，盘口排队、不同币种瞬时价差和市价冲击仍有差异。',
        '- 下单根据已完成的分钟成交量约束额度。实际撮合对同币同一分钟全部订单共用 5% 成交量上限。超量入场可以落空，超量出场延期，可成交时使用届时价格。发布费率场景另列，原历史撮合未启用这个成交量上限。',
        '- 小时和 15 分钟形态在收盘后可用。资金费按历史记录及相应标记价计入，归档中有 1、4、8 小时等间隔。OI 未作为输入。分钟净值按真实成交重建并逐笔对账。交易履历中的资金费以引擎的实际归属时点结算，现金流与分钟边界差值保留在审计里。',
        '- 主基准使用发布时冻结的 50 币历史名单与当周有效成员。全池就绪对照要求全部 50 币同小时有完整的四根 15 分钟线，首次满足的开仓时刻为 2025-05-30 12:00 UTC。前 30 币使用 UTC 上一日 USDT 成交额在原 50 个备选中排序。固定备选集仍可能存在幸存者偏差。',
        '- 六币 234 项形态前缀及 96 小时实盘输入窗口核对通过，另有 16 个破位退出和 5 个浮盈保护时序用例。上游冻结特征的五处截断复算记录在原研究目录。成交深度、全池实时数据就绪延迟和真实订单回报仍需前瞻模拟验证。 [截断记录](../ranking/results/prefix.json) · [新增审计](results/input_checks.json) · [交易所历史资金费接口](https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Get-Funding-Rate-History)','',
        '[筛选锁定记录](selection.json) · [原版逐笔](results/trades_original_full.csv) · [候选逐笔](results/trades_'+nominee+'_full.csv) · [日终权益](results/daily_equity_full.csv) · [逐月与资金费审计](results/comparison/full.json) · [300 份历史文件与分钟缓存复核](results/market_data_checks.json) · [结构判断](../../user_data/strategies/h04_breakout_structure.py) · [浮盈保护](../../user_data/strategies/h04_accepted_floor.py)','',
        '## 前瞻模拟','',
        '原版和浮盈保护版各用一个 3,000 USDT 模拟账户，各自拥有交易库和风控状态。沿用发布的 50 币同步、H04 单槽限制、盘口报价和单边 0.08% 手续费。历史主基线另计 5 个基点固定冲击成本。模拟成交和真实撮合仍有差异。两版共享原入场实现，候选覆盖结构延续多单的保护回调。 [模拟入口](paper_accounts.py) · [两版策略](paper/H04BreakoutPaper.py)','',
        '在项目目录执行 `py -3.12 h04_research/breakout_structure/paper_accounts.py check` 核对两个临时账户。需要开始前瞻模拟时，可在两个终端分别执行同一命令，将 `check` 换为 `control` 和 `candidate`。另有 `snapshot` 可读取交易所当前公开行情，逐币比较同一收盘小时的入场结果，并禁止提交订单。','',
        '## 复现','','本次回放使用 Python 3.12.10、Freqtrade 2026.6 和 pandas 3.0.5。在包含已核验的 `research/h04_deep` 历史归档的项目目录运行下列命令。','', '```powershell',
        'py -3.12 h04_research/breakout_structure/verify_market.py',
        'py -3.12 h04_research/breakout_structure/verify_rules.py',
        'py -3.12 h04_research/breakout_structure/suite.py original/dev '+' '.join(k+'/dev' for k in lock['development'])+' --jobs 2',
        'py -3.12 h04_research/breakout_structure/assess_breakout.py select',
        'py -3.12 h04_research/breakout_structure/suite.py '+' '.join(v+'/'+k for k in data for v in ['original',nominee])+' --jobs 2',
        'py -3.12 h04_research/breakout_structure/assess_breakout.py compare '+' '.join(data),
        'py -3.12 h04_research/breakout_structure/market_moves.py full reset',
        'py -3.12 h04_research/breakout_structure/exit_attribution.py',
        'py -3.12 h04_research/breakout_structure/validate_cases.py',
        'py -3.12 h04_research/breakout_structure/publish.py','```','']
    public_check = RESULTS/'public_snapshot.json'
    if public_check.is_file():
        snapshot = read_json(public_check)
        a,b = snapshot['roles']
        within = all(r['inside_entry_window'] for r in snapshot['roles'])
        timing = '观察发生在开仓时限内。' if within else '观察发生在 30 秒开仓时限之后，实时报单时延和成交质量仍待前瞻观察。'
        line = (f"公开行情核对使用 UTC {a['decision_hour_utc']} 的同一决策小时。两个模拟账户各完成 {a['pairs']} 个合约的计算，"
                f"逐币特征摘要和入场列表一致，共 {len(a['signals'])} 个信号。该次检查订单数为 {snapshot['orders']}。"+timing+" [公开行情记录](results/public_snapshot.json)")
        pos = report.index('## 复现')
        report[pos:pos] = [line,'']
    (HERE/'README.md').write_text('\n'.join(report),encoding='utf-8')
    print('Report:',HERE/'README.md','all robustness conditions:',passed)


if __name__ == '__main__':
    publish()

