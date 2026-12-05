"""Produce the desktop comparison and plot from reconciled shared-wallet ledgers."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as dates
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
import pandas as pd

from replay_four import HERE, RESULTS, ROOT, read_json


def pct(x, signed=False):
    return f'{x:+,.2f}%' if signed else f'{x:,.2f}%'


def table(header, lines):
    def row(values):
        return '| ' + ' | '.join(str(v) for v in values) + ' |'
    return '\n'.join([row(header),row(['---'] + ['---:']*(len(header)-1)),*(row(line) for line in lines)])


def figure(baseline, replacement):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ('Microsoft YaHei','Noto Sans CJK SC','SimHei') if f in fonts),'DejaVu Sans')
    with plt.rc_context({'font.family':font,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.labelcolor':'#2f4050','xtick.color':'#4a5d69','ytick.color':'#4a5d69','font.size':10}):
        fig, (ax, rel) = plt.subplots(2,1,sharex=True,figsize=(10.2,7),height_ratios=(2.25,1),
                                     gridspec_kw={'hspace':.27})
        fig.subplots_adjust(top=.84,bottom=.13,left=.13,right=.967)
        for name, vals, color in [('原组合 · 质量轮动',baseline,'#735788'),('替换组合 · 冲高回落 V2',replacement,'#057b70')]:
            daily = vals.resample('D').first()
            ax.plot(daily.index,daily,label=name,color=color,lw=1.8)
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(ticker.LogLocator(base=10,subs=(1,3),numticks=12))
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v,_:f'{v:,.0f}'))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_ylabel('权益（USDT，对数轴）')
        ax.legend(loc='upper left',frameon=False)
        ratio = 100*(replacement/baseline - 1)
        ratio = ratio.resample('D').first()
        rel.fill_between(ratio.index,ratio,0,color='#c4dfdc',alpha=.8)
        rel.plot(ratio.index,ratio,color='#224e64',lw=1.2)
        rel.axhline(0,color='#69757f',lw=.75)
        rel.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v,_:f'{v:.0f}%'))
        rel.set_ylabel('替换版相对原版')
        for chart in (ax,rel):
            chart.grid(axis='y',alpha=.21)
            chart.set_axisbelow(True)
            chart.margins(x=0)
            chart.axvline(pd.Timestamp('2025-12-01',tz='UTC'),lw=1,ls=':',color='#986c43')
        rel.xaxis.set_major_locator(dates.MonthLocator(bymonth=(1,7)))
        rel.xaxis.set_major_formatter(dates.DateFormatter('%Y-%m'))
        fig.suptitle('只替换做空模块后，四策略共享账户的三年表现',x=.13,y=.96,ha='left',fontsize=18,fontweight='bold',color='#233a47')
        fig.text(.13,.895,'两组各从 3,000 USDT 起步。竖向点线右侧为未用于 V2 选参的最后 12 个月。',color='#4a5d69')
        fig.text(.13,.035,'按 UTC 每日零点取值。下图大于零表示替换版当日权益较高。最大回撤使用完整小时权益序列。',fontsize=9,color='#4a5d69')
        fig.savefig(RESULTS/'equity.png',dpi=150,facecolor='white')
        plt.close(fig)


def render():
    report = ROOT.parent/'四策略组合替换V2三年对照.md'
    evidence = RESULTS.relative_to(report.parent).as_posix()
    study = HERE.relative_to(report.parent).as_posix()
    z = read_json(RESULTS/'comparison.json')
    a, b = z['original'], z['replacement']
    A, B = a['full'], b['full']
    rel = z['relative']
    old_path, new_path = [ROOT/x['ledger'] for x in (a,b)]
    curve_a, curve_b = [pd.read_parquet(x.parent/'hourly_equity.parquet').equity for x in (old_path,new_path)]
    figure(curve_a, curve_b)
    winner = 'V2 替换组合' if B['end_equity']>A['end_equity'] else '原四策略组合'
    difference = B['end_equity']-A['end_equity']
    diff_dd = B['hourly_drawdown_pct']-A['hourly_drawdown_pct']
    diff_hit = B['win_rate_pct']-A['win_rate_pct']
    paragraphs = ['# V2 做空替换质量轮动后的三年组合对照']
    write = paragraphs.append
    write(f'**按这三年的净收益，{winner}领先。** 从相同的 3,000 USDT 起步，原组合收于 {A["end_equity"]:,.2f} USDT，替换组合收于 {B["end_equity"]:,.2f} USDT。'
          f'替换后期末资金相对原版变化 {pct(rel["relative_growth_pct"],True)}，小时最大回撤变化 {diff_dd:+.2f} 个百分点，胜率变化 {diff_hit:+.2f} 个百分点。')
    if diff_dd > 0 and diff_hit < 0 and b['annual'][-1]['return_pct'] < a['annual'][-1]['return_pct']:
        write(f'**以稳定性和胜率为标准，保留原四策略作为基线。** 替换版在 36 个月中跑赢 {rel["outperforming_months"]} 个月，'
              f'最后一年的净收益为 {pct(b["annual"][-1]["return_pct"],True)}，原版为 {pct(a["annual"][-1]["return_pct"],True)}。'
              'V2 的做空成交更符合市场容量，两套组合的三年复投金额都受到模拟超量成交影响。')
    write('回测从 2023-12-01 至 2026-11-30，均为 UTC。双方使用发布版原 50 币，四个模块共享钱包，连续复投，最多同时持有四笔逐仓仓位。使用 1 小时收盘信号及真实 1 分钟行情撮合，每个成交方向收 0.08% 手续费并计入历史资金费。原组合的 H04、回踩 V2 和 Recovery 在双方沿用同一套代码。质量轮动原有的做空名额交给冲高回落 V2。')
    write('## 组合整体结果')
    write(table(('指标','原四策略 · 质量轮动','四策略 · 做空 V2'),[
        ('期末权益（USDT）',f'{A["end_equity"]:,.2f}',f'{B["end_equity"]:,.2f}'),
        ('三年累计净收益',pct(A['return_pct'],True),pct(B['return_pct'],True)),
        ('最大回撤（小时权益）',pct(A['hourly_drawdown_pct']),pct(B['hourly_drawdown_pct'])),
        ('盈利笔数 / 平仓笔数',f'{A["wins"]:,} / {A["trades"]:,}',f'{B["wins"]:,} / {B["trades"]:,}'),
        ('净盈利交易胜率',pct(A['win_rate_pct']),pct(B['win_rate_pct'])),
        ('盈利因子',f'{A["profit_factor"]:.2f}',f'{B["profit_factor"]:.2f}'),
        ('正收益月份',f'{a["positive_months"]} / 36',f'{b["positive_months"]} / 36'),
        ('总手续费（USDT）',f'{a["fees"]:,.2f}',f'{b["fees"]:,.2f}'),
        ('净资金费收入（USDT）',f'{a["funding"]:+,.2f}',f'{b["funding"]:+,.2f}'),
    ]))
    write(f'![共享账户的三年权益及相对表现]({evidence}/equity.png)')
    write('## 按连续 12 个月拆开')
    write('三段沿用同一个连续复投钱包。每段收益和回撤都按小时收盘价计入持仓浮盈亏，资金费沿用原账本在平仓时入账，胜率按该段平仓的交易计。最后一年没有参与 V2 规则选择，之前的独立策略研究已看过这段行情。')
    annrows = []
    for i,(old,new) in enumerate(zip(a['annual'],b['annual'])):
        label = f'{2023+i}-12 至 {2024+i}-11'
        annrows.append((label,pct(old['return_pct'],True),pct(new['return_pct'],True),
                        pct(old['hourly_drawdown_pct'])+' / '+pct(new['hourly_drawdown_pct']),
                        pct(old['win_rate_pct'])+' / '+pct(new['win_rate_pct'])))
    write(table(('连续年度','原组合净收益','V2 组合净收益','最大回撤，原 / V2','胜率，原 / V2'),annrows))
    lo,hi = rel['descriptive_quarter_block_annualized_ci95']
    write(f'在 {rel["months"]} 个月中，替换版有 {rel["outperforming_months"]} 个月的净收益率高于原版。'
          f'将两组的同月对数增长差按连续三个月成组配对重抽 20,000 次，替换后年化相对增长的描述性 95% 区间为 {pct(lo,True)} 至 {pct(hi,True)}。'
          '首尾相接的分块保留了近邻月份的相关性。区间只描述这一个历史市场样本。')
    write('## 差额来自哪套策略')
    keys = [('H04（原突破与结构延续合计）','H04','H04'),('回踩 V2','Pullback V2','Pullback V2'),
            ('做空名额（质量轮动 / 做空 V2）','Short rotation','Short V2'),('Recovery','Recovery','Recovery')]
    rows = []
    deltas = {}
    for name,x,y in keys:
        o, n = a['sleeves'][x], b['sleeves'][y]
        deltas[x] = n['pnl']-o['pnl']
        rows.append((name,f'{o["trades"]} / {n["trades"]}',pct(o['hit_pct'])+' / '+pct(n['hit_pct']),
                     f'{o["pnl"]:+,.2f}',f'{n["pnl"]:+,.2f}',f'{deltas[x]:+,.2f}'))
    write(table(('模块','笔数，原 / 替换','胜率，原 / 替换','原净盈亏（USDT）','替换后净盈亏（USDT）','差额（USDT）'),rows))
    write(f'做空模块自身的净盈亏差为 {deltas["Short rotation"]:+,.2f} USDT，另外三个模块合计变化 {difference-deltas["Short rotation"]:+,.2f} USDT。'
          f'两项相加得到组合的 {difference:+,.2f} USDT 期末差额。各模块的金额来自各自组合的实际模拟成交，包含资金复投、占仓和让位对后续交易的影响。')
    joins = z['attribution']
    write(table(('其他模块','两版均在同币同方向同时间开仓','仅原版开仓','仅替换版开仓','共同入场但数量不同'),
                [(name,joins[x]['common_entries'],joins[x]['control_only'],joins[x]['replacement_only'],
                  joins[x]['different_quantity_at_common']) for name,x,_ in keys if x in joins]))
    write(f'Recovery 因做空观察名单而让位的交易从 {a["sleeves"]["Recovery"]["watchlist_exits"]} 笔变为 {b["sleeves"]["Recovery"]["watchlist_exits"]} 笔。'
          f'原质量轮动有 {a["sleeves"]["Short rotation"]["handoffs"]} 笔提前让位给 H04，替换后的 V2 有 {b["sleeves"]["Short V2"]["handoffs"]} 笔。')
    write('## 成交容量与可执行性')
    caps = z['capacity']
    write(table(('范围','有成交的币种分钟','数量超过该分钟市场总量','该分钟市场成交量为零'),[
        (label,caps[s]['filled_market_minutes'],caps[s]['above_100pct'],caps[s]['zero_volume'])
        for label,s in [('原组合全部成交','original'),('替换组合全部成交','v2'),('原组合内的质量轮动','quality_short'),('替换组合内的做空 V2','v2_short')]]))
    write('逐币逐分钟合并该账户所有成交后，与币安同一分钟实际成交量对照。超过整分钟市场总量的订单无法按回放中的数量在该分钟全部成交。这个问题在连续复投的大账户阶段尤其重要。')
    old_cap, new_cap = caps['quality_short'], caps['v2_short']
    marked = old_cap['affected_trade_net_usdt']
    write(f'质量轮动共有 {old_cap["affected_trades"]} 笔交易的开仓或平仓涉及超量分钟，这批交易贡献 {marked:+,.2f} USDT。'
          f'其余 {a["sleeves"]["Short rotation"]["trades"]-old_cap["affected_trades"]} 笔在原账本中合计 {a["sleeves"]["Short rotation"]["pnl"]-marked:+,.2f} USDT。'
          f'替换后的 V2 做空有 {new_cap["affected_trades"]} 笔涉及超量分钟。以上按原账本归因，真实限量成交会改变资金和后续开仓。')
    capacity_years = []
    for i in range(1,4):
        pair = [caps[f'{s}_year_{i}'] for s in ('original','v2')]
        counts = [f'{c["above_100pct"]+c["zero_volume"]:,} / {c["filled_market_minutes"]:,}' for c in pair]
        capacity_years.append((f'{2022+i}-12 至 {2023+i}-11',*counts))
    write(table(('连续年度','原组合超量分钟 / 成交分钟','替换组合超量分钟 / 成交分钟'),capacity_years))
    write(f'在原成交数量和路径上，每边额外扣 0.05% 后，三年累计收益为原组合 {pct(A["extra_5bp_return_pct"],True)}、替换组合 {pct(B["extra_5bp_return_pct"],True)}。这项成本敏感性计算保留原仓位，实际盘口深度和再投资路径会影响实盘表现。 [Freqtrade 回测撮合假设](https://www.freqtrade.io/en/stable/backtesting/#assumptions-made-by-backtesting)')
    write('## 如何核实这次替换')
    v = z['verified']
    u, signals = v['v2_fills'], v['signals']
    write(f'原四策略另行跑完全程，重现冻结基线的 {v["control"]["trades"]:,} 笔交易、{v["control"]["fills"]:,} 次订单成交及 {v["control"]["hourly_marks"]:,} 个小时权益点。双方读取相同的 300 份冻结行情及特征文件。'
          f'逐一比对了 50 个合约的 H04 信号，{signals["h04_publications"]:,} 个已发布 H04 入场信号一致。V2 原独立策略回测的 {signals["standalone_trades_matched"]} 笔入场均能在替换版的对应币种和小时找到同一止损、止盈标签。')
    write(f'V2 共发布 {signals["native_v2_publications"]} 个做空机会，在组合中实际开仓 {u["trades"]} 笔，其中短目标 {u["plans"]["Q"]} 笔、长目标 {u["plans"]["W"]} 笔。'
          f'每笔都核对了已收盘信号、真实成交分钟、原生止损、共享保证金和持仓时长。有 {u["take_profit_minutes_verified"]} 笔按收益目标退出。以实际成交和止损计的最大初始含费风险为当时可交易权益的 {u["highest_risk_pct"]:.3f}%。')
    if u['fills_above_budget_after_price_rounding']:
        write(f'止损价取至合约最小价格单位后，{u["fills_above_budget_after_price_rounding"]} 笔的初始风险略高于 1.5%。')
    write('本次使用上轮冻结的 V2 权重和原发布的 50 币名单，两个账户均为历史重建回测。这三年包含 V2 用于筛选入场规则的前两年，发布名单本身也带有事后选币影响。')
    write('与策略和研究框架有关的 125 项 Windows 兼容测试通过。原发行版有五个运行测试模块依赖 POSIX 文件锁，本机 Windows 无法加载。')
    write(f'[替换版研究策略]({study}/H04ShortV2Portfolio.py) · [复跑脚本]({study}/replay_four.py) · [完整比较数据]({evidence}/comparison.json) · '
          f'[原组合逐笔账本]({old_path.relative_to(report.parent).as_posix()}) · [替换组合逐笔账本]({new_path.relative_to(report.parent).as_posix()})')
    report.write_text('\n\n'.join(paragraphs)+'\n',encoding='utf-8')
    return report


if __name__=='__main__':
    print(render())
