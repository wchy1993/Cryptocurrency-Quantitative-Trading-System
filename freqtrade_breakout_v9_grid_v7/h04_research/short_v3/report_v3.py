"""Render the Chinese research note and the primary wallets' per-trade audit."""
from pathlib import Path
import html
import pandas as pd

from paths_v3 import HERE, OUTPUT, PROJECT, read_json


NAMES={'quality':'质量轮动','v2':'V2','v3':'V3'}
POOLS={'fixed50':'原始 50 币','daily30':'原池成交额前 30','daily40':'原池成交额前 40','outside_a':'外部 A · 20 币','outside_b':'外部 B · 20 币'}
ROOT=PROJECT.parent


def pct(n):
    return f'{n:+.2f}%'


def table(cols,rows):
    fmt=lambda row:'| '+' | '.join(str(x) for x in row)+' |'
    return '\n'.join([fmt(cols),fmt(['---']*len(cols)),*(fmt(row) for row in rows)])


def ledger_html(x):
    blocks=[]
    for version,name in NAMES.items():
        rec=x['panels']['fixed50'][version]['0']
        trades=pd.read_parquet(PROJECT/rec['directory']/'trades.parquet').sort_values(['open_date','close_date'],kind='stable')
        records=[]
        for i,t in enumerate(trades.itertuples(),1):
            entry,cover=sorted(t.orders,key=lambda order:not order['ft_is_entry'])
            fees=sum(o['amount']*o['safe_price']*(t.fee_open if o['ft_is_entry'] else t.fee_close) for o in (entry,cover))
            gross=entry['amount']*(entry['safe_price']-cover['safe_price'])
            if abs(gross-fees+t.funding_fees-t.profit_abs)>.012:
                raise ValueError('Detailed trade fees do not reconcile')
            records.append([i,t.pair.split('/')[0],t.open_date.tz_convert('Asia/Tokyo').strftime('%Y-%m-%d %H:%M'),
                    t.close_date.tz_convert('Asia/Tokyo').strftime('%Y-%m-%d %H:%M'),
                    '质量轮动' if version=='quality' else t.enter_tag.rsplit('|',1)[-1],
                    f"{entry['safe_price']:.10g}",f"{cover['safe_price']:.10g}",f"{entry['amount']:.10g}",
                    f'{fees:.2f}',f'{t.funding_fees:+.2f}',f'{t.profit_abs:+.2f}',t.exit_reason])
        headers=['序号','合约','开空（东京）','平仓（东京）','信号','开仓价','平仓价','合约数量','手续费 U','资金费 U','净盈亏 U','离场原因']
        rows=''.join('<tr>'+''.join(f'<td>{html.escape(str(c))}</td>' for c in r)+'</tr>' for r in records)
        blocks.append(f'<details {"open" if version=="v3" else ""}><summary>{name} · {len(records)} 笔 · 净收益 {pct(rec["full"]["return_pct"])}</summary><div><table><thead><tr>'+
                      ''.join(f'<th>{c}</th>' for c in headers)+'</tr></thead><tbody>'+rows+'</tbody></table></div></details>')
    page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>固定 50 币 · 逐笔做空成交</title>
<style>body{font:16px/1.5 "Microsoft YaHei",Arial,sans-serif;color:#172d35;background:#fafcfb;margin:3vw}h1{font-size:1.7rem}p{max-width:70rem}summary{font-weight:bold;cursor:pointer;padding:1rem 0}details{border-top:1px solid #b3c2c2}details div{overflow:auto;max-height:75vh}table{border-collapse:separate;border-spacing:0;font-variant-numeric:tabular-nums;font-size:.85rem;white-space:nowrap}th,td{text-align:right;padding:.45rem .6rem;border-bottom:1px solid #dbe4e3}th{background:#eaf2f0;position:sticky;top:0}td:nth-child(2),td:last-child{text-align:left}</style>
<h1>三年回测逐笔做空成交</h1><p>每个策略独立使用 3,000 USDT，固定 50 币。下表为基准撮合，开仓和平仓各收 0.08% 手续费，净盈亏包含资金费。时间均为东京时间，评估区间按 UTC 划分。force_exit 表示区间结束时按回测规则结算。</p><p>Q、W 是 V2 的两种退出方案。F、T 是 V3 新增的趋势退出方案。各策略独立编号。</p>"""
    target=OUTPUT/'fixed50_trades.html'
    target.write_text(page+''.join(blocks)+'</html>',encoding='utf-8')
    return target


def make():
    x=read_json(OUTPUT/'comparison.json')
    seal=read_json(OUTPUT/'lock.json')
    native=lambda v:x['panels']['fixed50'][v]['0']
    f=lambda v:native(v)['full']
    risk=x['minute_risk']
    ticks=x['ticks']['stats']
    signal=x['attribution']
    trend=signal['families']['trend']
    dec=x['shock']['v3']
    feed=x['public_feed']
    costs=lambda p,v,b:x['panels'][p][v][str(b)]['full']
    start=lambda v:native(v)['last']
    ledger=ledger_html(x)
    rel=lambda path:Path(path).relative_to(ROOT).as_posix()
    lines=['# V3 独立做空三年回测与实盘可行性','',
           '**这版 V3 未达到替代质量轮动的条件。** 在原始 50 币上，V2 三年净收益最高，质量轮动胜率最高、回撤最小。新增趋势分支拉低了 V3 的收益，两个外部币池也都落后于质量轮动。部署决策为保留现行配置，V3 留作研究和模拟盘对照。','',
           '## 三个独立账户','',
           '主测试覆盖 2023 年 12 月 1 日 00:00 至 2026 年 12 月 1 日 00:00 UTC，终点不含在内。每个账户从 3,000 USDT、空仓起步，只做空，同时最多一笔。沿用双方确认的重建回测，使用 Binance USDⓈ-M 永续合约、1 小时收盘信号、实际 1 分钟行情和历史资金费。质量轮动与 V2 在固定池的逐笔交易、数量、价格及净盈亏均与上次冻结记录一致。','',
           table(['策略','期末权益 U','累计净收益','最近 12 个月','交易','胜率','盈亏因子','小时最大回撤','分钟收盘最大回撤'],
                 [[name,f"{f(v)['end_equity']:,.2f}",pct(f(v)['return_pct']),pct(start(v)['return_pct']),f(v)['trades'],
                   f"{f(v)['win_rate_pct']:.2f}%",f"{f(v)['profit_factor']:.2f}",f"{f(v)['hourly_drawdown_pct']:.2f}%",f"{risk[v]['dd_pct']:.2f}%"] for v,name in NAMES.items()]),'',
           '小时回撤按持仓逐小时盯市、资金费在交易结算时入账。分钟回撤逐分钟以合约收盘估值，在持仓中纳入资金费时点，再与原生平仓账本核对。两者均可能低于分钟内实际回撤。胜率按扣费及资金费后净盈利的交易计算。','',
           table(['独立账户的连续年度','质量轮动','V2','V3'],[[period,*[pct(native(v)['years'][i]['return_pct']) for v in NAMES]] for i,period in enumerate(('2023-12 至 2024-11','2024-12 至 2025-11','2025-12 至 2026-11'))]),'',
           f"![固定 50 币的账户权益与回撤]({rel(OUTPUT/'fixed50_equity.png')})",'',
           f"[三种策略的逐笔成交，含成交价、费用及净盈亏]({rel(ledger)})",'',
           '## 新增分支带来了什么','',
           'V3 先检查 V2 已冻结的冲高回落信号，沿用三组两层神经网络的判断。新增分支只在 BTC 弱势、目标币也处于下降趋势时，考虑跌破支撑或反弹失败。它用正则化线性回归估计两组止盈与持仓期限的扣费后风险收益。两个分支竞争同一持仓名额。V3 杠杆最多 3 倍，入场名义金额另受账户可交易权益和成交量上限约束。','',
           f"保持 V3 的仓位、杠杆、流动性和退出回调，只保留 V2 信号，收益为 **{pct(signal['core_full']['return_pct'])}**，小时回撤 {signal['core_full']['hourly_drawdown_pct']:.2f}%，与原 V2 有 {signal['v2_core_common']} 笔相同币种、相同开仓时间的交易。加回趋势分支后，累计收益变动 {signal['core_vs_v3_return_points']:+.2f} 个百分点，原有的 {signal['core_entries_missing_from_v3']} 笔入场未在 V3 成交。这个拆分用于解释差异。",'',
           table(['V3 内部信号','交易','盈利笔数','胜率','合计净盈亏 U'],[[name,row['trades'],row['wins'],f"{100*row['wins']/row['trades']:.2f}%",f"{row['net']:+,.2f}"] for name,row in [('沿用 V2',signal['families']['V2']),('新增趋势',trend)]]),'',
           f"新增的 {trend['trades']} 笔全部选了 3 倍初始风险止盈、最长 96 小时的方案。V3 最赚钱的币种为 {signal['top_coin'].split('/')[0]}，贡献 {signal['top_coin_net']:,.2f} U。最大的五笔盈利合计 {signal['five_best_profit']:,.2f} U，按已成交的数量扣除这五笔后仍有 {signal['net_without_five_best']:,.2f} U 净盈利。这个扣除没有重新模拟后续仓位。",'',
           '## 交易成本与成交容量','',
           '基线按每边 0.08% 收费。两档压力测试在此基础上每边另计 0.05% 或 0.10% 执行摩擦，并为三个策略统一加入流动性约束。入场数量最高为之前五根已收盘分钟 K 线成交量中位数的 5%，任一币单分钟模拟成交也限于该分钟总量的 5%。不足量的入场整笔放弃，平仓按后续有容量分钟的开盘价重试，跳过止损的价格缺口按更不利的开盘价计。资金与仓位随成交顺序重算。','',
           table(['固定 50 币','质量轮动收益 / 回撤','V2 收益 / 回撤','V3 收益 / 回撤'],[[name,*[f"{pct(costs('fixed50',v,b)['return_pct'])} / {costs('fixed50',v,b)['hourly_drawdown_pct']:.2f}%" for v in NAMES]] for b,name in ((0,'每边 0.08% 基线'),(5,'每边 0.13% ＋ 容量限制'),(10,'每边 0.18% ＋ 容量限制'))]),'',
           '压力测试把固定执行成本计入每笔成交的费用，并显式处理低流动性与止损跳空。限额采用整笔成交或递延的假设。真实委托可以部分成交，延迟和市场冲击也会随行情变化。','',
           f"基线中最大单分钟模拟成交占比为质量轮动 {native('quality')['capacity']['highest_nonzero_pct']:.2f}%、V2 {native('v2')['capacity']['highest_nonzero_pct']:.2f}%、V3 {native('v3')['capacity']['highest_nonzero_pct']:.2f}%。这也是保留基线以便比较、另跑限量撮合的原因。V3 在每边总成本 0.13% 时有 {x['panels']['fixed50']['v3']['5']['execution_events']['unfilled_entries_expired']} 次入场因量不足撤销、{x['panels']['fixed50']['v3']['5']['execution_events']['deferred_exit_orders']} 笔退出延后，最长 {x['panels']['fixed50']['v3']['5']['delay']} 分钟。",'',
           f"从每个策略每个有交易的自然月，按币种与入场时间的固定哈希选一笔，核验其开、平两边。共 {ticks['all']['legs']} 条记录，涵盖 {x['ticks']['symbol_days']} 个币种交易日。使用 Binance 可校验的 aggTrades 和成交前 1% 单侧深度快照。模拟在信号或价格触发后延迟下单，30 秒内最多使用同方向主动成交量的 5%，可全部匹配时计算成交均价。不同策略可能抽中同一市场事件。",'',
           table(['延迟 5 秒后的抽样','可在 30 秒内匹配全量 / 抽样','可匹配记录的不利价差中位数','可匹配记录的不利价差 95 分位'],
                 [[name,f"{ticks[v]['latency']['5']['complete']}/{ticks[v]['legs']}",f"{ticks[v]['latency']['5']['p50']:+.2f} 基点",f"{ticks[v]['latency']['5']['p95']:.2f} 基点"] for v,name in NAMES.items()]),'',
           '1 基点等于 0.01%。负的不利价差表示该样本成交均价更有利。价差分位数仅覆盖可匹配全量的订单。逐笔成交与聚合档位无法重建自己的盘口排队位置、止损触发网络延迟和真实成交回报。 [Binance 公开数据](https://github.com/binance/binance-public-data) · [Freqtrade 回测的撮合假设](https://www.freqtrade.io/en/stable/backtesting/#assumptions-made-by-backtesting)','',
           '## 换币池与过拟合','',
           '动态池每日只在原来的 50 个备选币内，用上一个完整 UTC 日的报价币成交额重排。池外仍按原规则管理已有仓位。外部 A、B 各 20 个互不重叠的币，均不参与新增模型训练，按 2023 年 6 月流动性及固定哈希选出，使用共同覆盖的 2023-12 至 2026-07 共 32 个月，每个账户另从 3,000 U 起步。多个池共享相同市场周期和 BTC 基准。当前可取得合约的筛选仍带来幸存者偏差。','',
           table(['币池','质量轮动基线','V2 基线','V3 基线','质量轮动＋摩擦','V2＋摩擦','V3＋摩擦'],
                 [[label,*[pct(costs(p,v,b)['return_pct']) for b in (0,5) for v in NAMES]] for p,label in POOLS.items()]),'',
           '上表“＋摩擦”指每边共 0.13% 并应用容量约束。前 30 和前 40 币的结果仅适用于上文的重排时间、备选名单和独立账户口径。','',
           f"新增模型用 2020-12 至 2022-11 的 {seal['train_events']:,} 个历史事件拟合，涉及 {seal['train_markets']} 个币、{seal['train_timestamps']:,} 个不同时点。同小时信号共同分配权重，特征不含币名。随后用 {seal['calibration_events']:,} 个事件拟定三个分位门槛。2023 年 3 至 6 月及 7 至 11 月的两段预验证，在相同候选门槛下分别为 {pct(seal['chosen']['windows'][0]['net'])}、{pct(seal['chosen']['windows'][1]['net'])}。使用 120 小时隔离带，避免训练标签跨入下一阶段。新增模型在三年对照前已锁定，验证期的分歧在开主回测前已出现。",'',
           '原 V2 的入场方案曾用本次三年的前两年筛选。这组三年历史结果和 12 月瀑布在本轮开发前都已看过。最后一年能检验当时已定的 V2 规则。评估本版 V3 的前瞻表现仍需要冻结之后新到的行情和成交记录。','',
           table(['固定 50 币，V3 相对账户','年化相对收益','配对分块重采样 95% 区间'],
                 [[NAMES[v],pct(x['paired']['fixed50'][v]['relative_annual_pct']),f"{pct(x['paired']['fixed50'][v]['low'])} 至 {pct(x['paired']['fixed50'][v]['high'])}"] for v in ('v2','quality')]),'',
           '对 36 个配对月收益进行 20,000 次连续三个月的循环分块抽样。指标是两账户的年化相对净值增长。样本覆盖有限，两组区间均跨零，未能建立 V3 的正向优势。','',
           '## 12 月已知瀑布复盘','',
           f"沿用上一轮截止点，东京时间 2026-12-01 00:00 至 12-05 21:53。V3 新分支有 {dec['trend_events']} 个原始候选，最高分 {dec['trend_high_score']:.4f}，冻结门槛 {dec['trend_threshold']:.4f}，通过 {dec['trend_accepted']} 个。V2 与 V3 都只有同一笔 XRP 空单，东京时间 12 月 1 日 23:00 以 0.9514 开仓，12 月 3 日 14:03 以 0.9206 平仓，净赚 59.47 U。BTC 最急跌的一小时下跌 12.05%，两个账户当时都空仓。",'',
           '## 靠近实盘的验证及边界','',
           f"通过 Freqtrade 的模拟盘策略加载入口，对 72 个历史截面重算信号，删除未来行情后结果一致。截到 720 根小时线，抽查的入场方向与退出方案均一致。36 个仓位样本的分钟限额与历史撮合一致，四组退出规则的止损、止盈及到期回调均已检查。",'',
           f"东京时间 {pd.Timestamp(feed['start']).tz_convert('Asia/Tokyo'):%Y-%m-%d %H:%M} 在本机通过同一份模拟盘配置读取 Binance 公共行情，{feed['complete']}/{len(feed['records'])} 个合约取得足够的小时与分钟历史，并完成策略分析。冷启动拉取 {feed['cold_refresh_sec']:.1f} 秒，计算 {feed['analysis_sec']:.1f} 秒。这次采样位于小时中段，不能代表整点拥堵时的刷新时间。策略入场信号 30 秒过期。实际部署还需观察整点信号至模拟成交的延迟、漏单与止损回报。 [Freqtrade 交易所止损文档](https://www.freqtrade.io/en/stable/stoploss/)",'',
           '合约最小下单量与价格精度使用研究快照。真实手续费等级、逐档订单簿、部分成交、交易所故障和真实止损单的回执仍会影响结果。这版保留独立模拟盘配置，未接入组合，也未发送实盘委托。','',
           f"[V3 策略源代码]({rel(PROJECT/'user_data/strategies/RegimeShortV3.py')}) · [学习后的权重]({rel(PROJECT/'user_data/strategies/regime_short_v3.json')}) · [独立模拟盘配置]({rel(PROJECT/'config.regime-v3.paper.json')})",'',
           f"[冻结的验证条件]({rel(HERE/'protocol.json')}) · [训练记录与哈希]({rel(OUTPUT/'lock.json')}) · [汇总结果及逐项替换条件]({rel(OUTPUT/'comparison.json')}) · [逐笔市场抽查]({rel(OUTPUT/'tick_check.json')})",'',
           f"本次运行使用 Freqtrade {x['software']['freqtrade']}、CCXT {x['software']['ccxt']} 和 Python {x['software']['python']}。"]
    path=ROOT/'V3独立做空三年回测与实盘可行性.md'
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(path,ledger)


if __name__=='__main__':
    make()
