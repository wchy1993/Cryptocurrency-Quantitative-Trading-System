"""Render the audited V2 comparison and the equity curves for the desktop report."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter
import pandas as pd

from paths import CHOICE,MODEL,PROJECT,RESULTS,read_json

VERSIONS={'quality':'质量轮动','v1':'上一版 V1','v2':'冲高回落 V2'}
NAMES={'fixed30':'固定前 30','daily30':'每日前 30','fixed40':'固定前 40','daily40':'每日前 40',
       'fixed50':'原 50 币','fixed60':'扩展 60 币','outside_a':'外部 A','outside_b':'外部 B'}
CORE=('daily30','daily40','fixed50')
SUPPLEMENT=('fixed30','fixed40','fixed60')
REPORT=PROJECT.parent/'独立做空策略第二版验证.md'


def pct(v,sign=True):
    return f'{v:+.2f}%' if sign else f'{v:.2f}%'


def table(headers,rows):
    def row(items):
        return '| '+' | '.join(str(x) for x in items)+' |'
    return '\n'.join([row(headers),row(['---']+['---:']*(len(headers)-1)),*(row(r) for r in rows)])


def draw(books):
    available={f.name for f in font_manager.fontManager.ttflist}
    font=next((f for f in ('Microsoft YaHei','Noto Sans CJK SC','SimHei') if f in available),'DejaVu Sans')
    with plt.rc_context({'font.family':font,'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.labelcolor':'#32475b','xtick.color':'#526273','ytick.color':'#526273'}):
        fig,axes=plt.subplots(2,2,figsize=(11.8,7.7),sharey='row')
        fig.subplots_adjust(left=.085,right=.977,top=.84,bottom=.12,wspace=.12,hspace=.5)
        colors={'quality':'#7951a1','v1':'#697a89','v2':'#00766f'}
        styles={'quality':'-','v1':'--','v2':'-'}
        for ax,(stage,p,title) in zip(axes.flat,[('main','daily30','原备选池 · 每日成交额前 30'),('main','fixed50','原备选池 · 全部 50 币'),
                                         ('external','outside_a','未参与训练的 20 个合约 · A 组'),('external','outside_b','未参与训练的另 20 个合约 · B 组')]):
            members=books[stage][p]
            for key in VERSIONS:
                b=members[key]
                nav=pd.read_parquet(PROJECT/b['ledger']/'hourly_equity.parquet')['equity'].asfreq('D')
                if abs(nav.iloc[-1]-b['full']['end_equity'])>.03:
                    raise ValueError('Chart endpoint differs from native account')
                ax.plot(nav.index,100*(nav/3000-1),label=VERSIONS[key],color=colors[key],
                        linestyle=styles[key],lw=1.9 if key=='v2' else 1.15,zorder=4 if key=='v2' else 2)
            ax.axhline(0,color='#a1a9b1',lw=.75)
            ax.axvline(pd.Timestamp('2025-12-01',tz='UTC'),color='#8e724a',lw=.95,ls=':')
            ax.set_title(title,loc='left',fontsize=12.5,pad=10,color='#213444')
            ax.set_axisbelow(True)
            ax.grid(axis='y',alpha=.2)
            ax.margins(x=0)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:.0f}%'))
            ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1,7)))
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
            ax.tick_params(axis='x',labelsize=8)
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.suptitle('三个独立做空策略的累计净收益',x=.085,y=.97,ha='left',fontweight='bold',fontsize=20,color='#213444')
        fig.legend(handles,labels,ncol=3,loc='upper right',bbox_to_anchor=(.974,.978),frameon=False,fontsize=11)
        fig.text(.085,.888,'起始权益均为 3,000 USDT。虚线标记 2025 年 12 月 1 日，即参数选择期结束的日期。',color='#526273')
        fig.text(.085,.036,'按 UTC 每日零点取值，已计入手续费和资金费。下排单独使用相同的纵轴范围，两组外部资料均止于 2026 年 7 月底。',color='#526273',fontsize=9)
        fig.savefig(RESULTS/'equity.png',dpi=155,facecolor='white')
        plt.close(fig)


def render():
    summary=read_json(RESULTS/'comparison.json')
    books=summary['books']
    attribution=read_json(RESULTS/'attribution.json')
    audit=read_json(RESULTS/'verification.json')
    data=read_json(RESULTS/'external'/'verification.json')
    fit=read_json(RESULTS/'training.json')
    repro=read_json(RESULTS/'training_reproduction.json')
    ablation=read_json(RESULTS/'ablation.json')
    selected=read_json(RESULTS/'selection.json')['development2'][0]['pools']
    registry=read_json(RESULTS/'external_members.json')
    plan=read_json(CHOICE)
    threshold=read_json(MODEL)['thresholds'][plan['scope']][plan['profile']]
    main=books['main']
    detail=attribution['main']['fixed50']['v2']
    baseline=attribution['main']['fixed50']['v1']
    core=main['fixed50']['v2']['full']
    draw(books)
    folder=RESULTS.relative_to(REPORT.parent).as_posix()
    strat=(PROJECT/'user_data'/'strategies'/'WeaknessRetestShort.py').relative_to(REPORT.parent).as_posix()
    paper=(PROJECT/'config.weakness-v2.paper.json').relative_to(REPORT.parent).as_posix()
    out=['# 第二版独立做空策略的验证结果']
    def paragraph(text):
        out.append(text)
    def section(title):
        out.append('## '+title)
    def triple(g,k,field,sign=True):
        return ' / '.join(pct(g[v][k][field],sign) for v in VERSIONS)
    def per_pool(stage,pools):
        return [(NAMES[p],VERSIONS[v],x['trades'],pct(x['return_pct']),pct(x['win_pct'],False) if x['win_pct'] is not None else '—',
                 pct(x['dd_pct'],False),pct(x['stressed_pct'])) for p in pools for v in VERSIONS
                for x in [books[stage][p][v]['full']]]
    v1pass='通过' if summary['passes_v1'] else '未通过'
    qpass='通过' if summary['passes_quality'] else '未通过'
    paragraph(f'验证日期为 2026 年 12 月 5 日。**新版{v1pass}了相对上一版 V1 的改进门槛，{qpass}替换质量轮动的门槛。** '
              f'原 50 币三年净收益为 {pct(core["return_pct"])}，最大回撤 {pct(core["dd_pct"],False)}，共 {core["trades"]} 笔。'
              '原币池的历史改善与换一批币后的表现有明显差异。')
    outside=books['external']
    paragraph('三个主币池的三年收益和最近一年收益均高于质量轮动。每日前 40 币和原 50 币上，新版最近一年的回撤更深。'
              '两组外部合约 32 个月的新版净收益为 '+ '、'.join(pct(outside[p]['v2']['full']['return_pct']) for p in ('outside_a','outside_b'))+'，'
              '同期质量轮动为 '+ '、'.join(pct(outside[p]['quality']['full']['return_pct']) for p in ('outside_a','outside_b'))+'。'
              '因此 V2 保留为原备选池的模拟交易候选，质量轮动继续作为基线。')
    section('原备选池的三年结果')
    paragraph('2023-12-01 至 2026-11-30，每个币池的三套策略都从 3,000 USDT 独立起算。每日前 30、前 40 只按原 50 个候选合约上一完整 UTC 日的实际 USDT 成交额重排。最大回撤以小时权益计，胜率按每笔扣费后净盈亏计。')
    header=('选币方式','策略','笔数','净收益','胜率','最大回撤','每边再扣 0.05%')
    paragraph(table(header,per_pool('main',CORE)))
    paragraph(f'![三套策略在原币池和两组外部合约的累计收益]({folder}/equity.png)')
    section('最后一年与换池敏感性')
    paragraph('2025-12-01 至 2026-11-30 延续原账户，用期初权益计算收益。这一年没有用于新版选参，但原币池这一时期的旧策略结果在此前研究中已经看过。下表每格依次为质量轮动、上一版 V1、新版 V2。')
    paragraph(table(('原币池','最后一年净收益','最后一年胜率','最后一年最大回撤','V2 笔数','V2 每边再扣 0.05% / 0.10%'),
                    [(NAMES[p],triple(main[p],'test','return_pct'),triple(main[p],'test','win_pct',False),
                      triple(main[p],'test','dd_pct',False),main[p]['v2']['test']['trades'],
                      pct(main[p]['v2']['test']['stressed_pct'])+' / '+pct(main[p]['v2']['test']['stress10_pct'])) for p in CORE]))
    paragraph('每日重排以 2026 年发布的候选表为起点，候选币本身带有事后筛选影响。固定前 30 和固定前 40 还使用了 2026-12-05 日本时间 14 时的榜单回看历史。扩展 60 沿用此前研究的十个补充合约。取全部 50 或 60 时，同池固定和逐日版本各自使用全部可交易合约。')
    paragraph(table(('补充币池','三年净收益，质量 / V1 / V2','三年回撤，质量 / V1 / V2','V2 最近一年净收益'),
                    [(NAMES[p],triple(main[p],'full','return_pct'),triple(main[p],'full','dd_pct',False),pct(main[p]['v2']['test']['return_pct'])) for p in SUPPLEMENT]))
    section('两组训练和选参均未使用的合约')
    paragraph(f'从原 60 币之外，使用 2023 年 6 月已有记录、至少 28 天有效且日成交额代理值中位数达到 500 万 USDT 的合约。按预先登记的哈希顺序从 {registry["eligible"]} 个合格合约选 40 个，交替分成 A、B 两个独立的固定 20 币池。BTC 只提供市场参考，回放中禁止对它下单。币种与训练、选参币池分离，日历与原池部分重叠，且候选表依赖当前仍可查到的合约，存在存活偏差。')
    paragraph('**32 个月的换币测试。** 从 2023-12-01 至 2026-07-31，各 3,000 USDT。前 24 个月与原池的规则选择共用市场时期。')
    paragraph(table(header,per_pool('external',('outside_a','outside_b'))))
    paragraph('**锁定规则后的八个月。** 2025-12-01 至 2026-07-31，三种策略在 A、B 均另开 3,000 USDT 账户。它与上表末八个月共用行情，持仓与期初权益重新开始。')
    paragraph(table(header,per_pool('forward',('outside_a','outside_b'))))
    ci=summary['paired_calendar_block_difference_ci95']
    paragraph('将同一币池两条权益曲线的月收益按连续三个月成组配对重抽 20,000 次，得到累计收益差的描述性 95% 区间。单位为百分点，正数代表 V2 领先。币池间共享行情，短期区间尤其不精确。')
    def interval(stage,p,k):
        a,b=ci[stage][p][k]
        return f'[{a:+.1f}, {b:+.1f}]'
    paragraph(table(('币池与区间','V2 减 V1','V2 减质量轮动'),
                    [(NAMES[p]+' · '+('最近 12 个月' if s=='main' else '32 个月'),interval(s,p,'v1'),interval(s,p,'quality'))
                     for s,p in [('main',v) for v in CORE]+[('external','outside_a'),('external','outside_b')]]))
    section('哪些交易带来了收益')
    paragraph(f'V1 在原 50 币的 {main["fixed50"]["v1"]["full"]["trades"]} 笔中有 {baseline["exit_counts"].get("stop_loss",0)} 笔以固定止损离场。V2 在这个池做了 {core["trades"]} 笔，胜率从 {pct(main["fixed50"]["v1"]["full"]["win_pct"],False)} 升到 {pct(core["win_pct"],False)}。下面按实际成交归因，每个币的净贡献含费用和资金费。去掉最赚五笔仅从已实现盈亏中扣除这五笔，不重新模拟仓位。')
    diagrows=[]
    for stage,p in [('main',v) for v in CORE]+[('external','outside_a'),('external','outside_b')]:
        a=attribution[stage][p]['v2']
        diagrows.append((NAMES[p],f'{a["profitable_contracts"]} / {a["contracts"]}',f'{a["profitable_months"]} / {a["months"]}',
                         f'{a["median_entry_usdt"]:,.0f}',f'{a["net_without_best_five_usdt"]:+,.0f}'))
    paragraph(table(('V2 账户','净盈利币数 / 成交币数','正收益月 / 总月数','单笔开仓名义额中位数，USDT','剔除最赚五笔，USDT'),diagrows))
    best=list(detail['by_contract_usdt'].items())[:3]
    paragraph('原 50 币贡献最大的三个合约为 '+'、'.join(f'{p.split("/")[0]}（{v:+,.0f} USDT）' for p,v in best)+'。'
              f'训练中出现过的币在该账户贡献 {detail["contributed_by_training_contracts"]:+,.0f} USDT，其余币贡献 {detail["contributed_by_other_contracts"]:+,.0f} USDT。')
    section('具体改动及训练记录')
    paragraph('上一版在放量跌破周低时追空。V2 等待冲高回落。最近六小时的高点须触及或超过此前 72 小时高点，距前低至少 5% 且至少四倍 ATR。随后小时收阴，首次跌破前三小时低点，收于当根振幅底部 55%，成交量至少达到过去 24 小时中位数。收盘后计算 20 个特征，再由模型决定是否开仓以及采用哪种止盈。')
    paragraph(f'模型在 {len(fit["pairs"])} 个原候选合约的 {fit["training_rows"]:,} 个机会、{fit["unique_training_times"]:,} 个不同时点上训练。训练期为 2020 年 12 月至 2023 年 5 月，2023 年 6 至 11 月的 {fit["calibration_rows"]:,} 个机会用于校准。两次切分均留出 72 小时，特征的中位数与缩放参数只取训练期。模型由三组不同固定种子的 20→16→8→2 网络组成，每组 {fit["parameters_per_net"]} 个可训练参数，训练 {fit["epochs"]} 轮。基于预先生成的逐分钟标签在 CPU 重新拟合耗时 {repro["seconds_fit_only"]:.2f} 秒，权重文件的哈希一致。这个时间只含权重拟合。')
    paragraph(f'两个输出分别预测 0.8 倍止损距离止盈 / 最长 36 小时、1.5 倍止损距离止盈 / 最长 48 小时的扣费后每单位风险收益。选得分较高者，且其预测值须达到校准期第 85 百分位（{threshold:.4f}R）。同一标尺用于所有币。校准集均方误差为 {fit["calibration_mse"]:.4f}，直接使用训练均值为 {fit["calibration_constant_mse"]:.4f}。按模型分数从低至高分四组，实际均值依次为 '+ '、'.join(f'{q["mean_net_R"]:+.3f}R' for q in fit['calibration_quartiles'])+'，最高分组弱于次高组。')
    paragraph('第一开发年在原 50 币用 12 个预设组合，按较弱半年的成本压力收益筛出四个。第二开发年在每日 30、40、50 币上按最差币池的压力收益减回撤选出 V2。锁定权重与规则后才打开外部账户。原池的前三年总表含这两年开发期。')
    paragraph('开发年 2 另做同信号对照。规则版每个冲高回落信号都可入场，固定 0.8 倍止损距离止盈。模型版同时改变信号过滤和出场目标，因此下表只能归因于两项改动的合计效果。')
    paragraph(table(('2024-12 至 2025-11','纯规则笔数 / V2 笔数','纯规则净收益 / V2 净收益','纯规则压力收益 / V2 压力收益'),
                [(NAMES.get(p,'原 50 币'),f'{a["trades"]} / {selected[p]["trades"]}',
                  pct(a['return_pct'])+' / '+pct(selected[p]['return_pct']),
                  pct(a['stressed_pct'])+' / '+pct(selected[p]['stressed_pct'])) for p,a in ablation['pools'].items()]))
    section('执行口径与复核')
    paragraph('沿用上一版的重建回测。Freqtrade 在 1 小时收盘后产生信号，真实 1 分钟 K 线决定成交顺序，同一时间最多一个空头。每边收 0.08%，使用历史资金费。小时权益按合约价计价，资金费记在平仓时点。压力测试在原成交数量与路径上给每个成交方向额外扣费。分钟 K 线不能还原盘口排队，实际成交可能偏离回放。')
    capacityrows=[]
    for stage,p in [('main',v) for v in CORE]+[('external','outside_a'),('external','outside_b')]:
        c=books[stage][p]['v2']['capacity']
        h=audit[stage]['pools'][p]
        capacityrows.append((NAMES[p],f'{h["max_risk_pct"]:.3f}%',f'{h["quick"]} / {h["wide"]}',
                             f'{c["above10"]} / {c["above100"]} / {c["zero_volume"]}',f'{c["highest_nonzero_pct"]:.1f}%'))
    paragraph('入场止损为 2.5 倍 24 小时 ATR，限制在价格的 1.2% 至 6%。单笔初始风险含双边费用，上限为可交易权益的 1.5%，名义额最多一倍权益，另受成交量上限约束。回放实际的逐笔风险和成交额占该分钟成交量的比例见下表。')
    paragraph(table(('V2 账户','最大初始风险 / 账户权益','短目标 / 长目标笔数','占比 >10% / >100% / 零成交量的分钟数','最高非零成交量占比'),capacityrows))
    def exclude_oversize(stage,p,version):
        b=books[stage][p][version]
        x=b['full']
        return x['return_pct']-100*b['capacity']['affected_trade_net_usdt']/x['start_equity']
    paragraph('外部币池中，部分模拟成交的数量超过该分钟的市场总成交量，成交价格与可得数量有较大不确定性。'
              '在 32 个月的实际账本中，将含这种成交的整笔交易净盈亏扣除，保持后续交易数量固定，'
              'A、B 两组的 V2 收益为 '+ '、'.join(pct(exclude_oversize('external',p,'v2')) for p in ('outside_a','outside_b'))+'，'
              '质量轮动为 '+'、'.join(pct(exclude_oversize('external',p,'quality')) for p in ('outside_a','outside_b'))+'。'
              '这个敏感性估计仍未计入其他订单的冲击。')
    prefix=sum(a['prefix_tests'] for a in audit.values())
    paragraph(f'对三个验证区间共做 {prefix} 次截断历史的因果性比对，另逐笔核对原分钟成交、止损、止盈方案、持仓时间、成员资格与现金结算。两组外部合约共核对 {data["audited_minutes"]:,} 条真实分钟记录。旧轮动的指标初始化还需 BTC 资金费，已用官方归档完整补齐并校验 3,471 次结算。'
              '固定名单存在存活偏差，两个外部池共享宏观行情，各池账户也有重叠持仓，不能将它们当作独立重复试验。'
              ' 历史成交使用快照中的合约精度和交易限制。 [币安公开数据说明](https://github.com/binance/binance-public-data#futures) · [Freqtrade 回测说明](https://www.freqtrade.io/en/stable/backtesting/)')
    paragraph(f'研究版本存于桌面独立目录，纸交易配置默认为原 50 币、3,000 USDT、单空仓和独立数据库。设置 `short_pool_size` 为 30 或 40 可在原候选内按前一日成交额重排。'
              f' [策略实现]({strat}) · [纸交易配置]({paper}) · [完整指标]({folder}/comparison.json) · [逐币盈亏]({folder}/attribution.json) · [验证前的锁定记录]({folder}/validation_lock.json)')
    REPORT.write_text('\n\n'.join(out)+'\n',encoding='utf-8')
    return REPORT


if __name__=='__main__':
    print(render())
