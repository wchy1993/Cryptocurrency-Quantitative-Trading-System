"""Write the dated fill list and chart with Tokyo-local times."""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
from matplotlib import font_manager, pyplot as plt
import pandas as pd
from zoneinfo import ZoneInfo

from assess import OUTPUT, assess
from paths import PROJECT

TOKYO=ZoneInfo('Asia/Tokyo')


def local(value):
    return pd.Timestamp(value).tz_convert(TOKYO).strftime('%m-%d %H:%M')


def name(pair):
    return pair.split('/')[0]


def figure(j,panel):
    windows={e['event']:e for e in j['events']}
    shock=windows['worst_60min']
    second=j['trades'][0]['pair'] if j['trades'] else 'ETH/USDT:USDT'
    font=next((n for n in ('Microsoft YaHei','Noto Sans CJK SC','SimHei') if n in {f.name for f in font_manager.fontManager.ttflist}),'DejaVu Sans')
    with plt.rc_context({'font.family':font,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False}):
        fig,axes=plt.subplots(2,1,figsize=(10.6,6.7),sharex=True)
        fig.subplots_adjust(top=.81,bottom=.12,left=.095,right=.97,hspace=.23)
        for ax,pair,color in zip(axes,['BTC/USDT:USDT',second],['#253d60','#137970']):
            ax.plot(panel.index,panel[pair],lw=1.,color=color)
            for t in j['trades']:
                ax.axvspan(pd.Timestamp(t['opened']),pd.Timestamp(t['closed'] or j['end']),alpha=.14,color='#00856c',lw=0)
            ax.axvspan(pd.Timestamp(shock['start']),pd.Timestamp(shock['end']),alpha=.25,color='#cf5145',lw=0)
            ax.set_ylabel(name(pair)+' / USDT')
            ax.grid(axis='y',alpha=.2)
            ax.margins(x=0)
        for t in j['trades']:
            if t['pair']==second:
                axes[1].scatter(pd.Timestamp(t['opened']),t['entry'],marker='v',color='#005e52',s=46,zorder=4)
                if t['closed']:
                    axes[1].scatter(pd.Timestamp(t['closed']),t['exit_or_mark'],marker='^',color='#005e52',s=46,zorder=4)
        axes[1].xaxis.set_major_locator(mdates.DayLocator(tz=TOKYO))
        axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%m-%d',tz=TOKYO))
        fig.suptitle('12 月急跌期间，做空 V2 在什么时候持仓',x=.095,y=.96,ha='left',fontsize=17,fontweight='bold',color='#223a48')
        fig.text(.095,.874,'绿色为 V2 持有空单的时段，红色为 BTC 跌幅最大的连续 60 分钟。',color='#415563')
        fig.text(.095,.027,'横轴为东京时间。价格取币安 USDT 永续合约的分钟收盘价，三角形为模拟成交价。',fontsize=9,color='#415563')
        fig.savefig(OUTPUT/'waterfall.png',dpi=145,facecolor='white')
        plt.close(fig)


def render(end):
    j,market=assess(end)
    figure(j,market)
    report=PROJECT.parent/'V2做空策略12月瀑布行情逐笔回测.md'
    out=OUTPUT.relative_to(report.parent).as_posix()
    ledger=(PROJECT/j['raw_data']/'trades.parquet').relative_to(report.parent).as_posix()
    trades=j['trades']
    nclosed=sum(bool(t['closed']) for t in trades)
    wins=sum(t['net']>0 and bool(t['closed']) for t in trades)
    periods={e['event']:e for e in j['events']}
    fast=periods['worst_60min']
    exposure='全程空仓' if not fast['positions'] else '持有'+ '、'.join(name(x['pair'])+'空单' for x in fast['positions'])
    lines=['# 做空 V2 在 2026 年 12 月急跌中的表现',
           f'东京时间 {local(j["start"])} 至 {local(j["end"])}，独立账户从 3,000 USDT 到 {j["equity"]:,.2f} USDT，收益 {j["return_pct"]:+.2f}%。回测共开仓 {len(trades)} 笔，已平 {nclosed} 笔，盈利 {wins} 笔，期末未平 {len(trades)-nclosed} 笔。',
           f'BTC 跌得最快的连续一小时是 {local(fast["start"])} 至 {local(fast["end"])}，价格下跌 {abs(fast["btc_pct"]):.2f}%。这段时间 V2 {exposure}，账户盈亏 {fast["account_pnl"]:+.2f} USDT。',
           '## 逐笔成交',
           '| 币种及方向 | 开仓（东京） | 开仓价 | 平仓（东京） | 平仓价或期末估值 | 数量 | 保证金（USDT） | 净盈亏（USDT） | 退出方式 |\n| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |']
    reasons={'roi':'止盈','stop_loss':'止损','time_exit':'持仓到期','open':'持仓中'}
    rows=[]
    for t in trades:
        rows.append(f'| {name(t["pair"])} 做空 | {local(t["opened"])} | {t["entry"]:.8g} | {local(t["closed"]) if t["closed"] else "持仓中"} | {t["exit_or_mark"]:.8g} | {t["quantity"]:g} | {t["margin"]:,.2f} | {t["net"]:+,.2f} | {reasons.get(t["outcome"],t["outcome"])} |')
    lines[-1]+='\n'+'\n'.join(rows)
    for t in trades:
        lines.append(f'{name(t["pair"])} 使用 {t["leverage"]:g} 倍杠杆，开仓名义金额 {t["entry_notional"]:,.2f} USDT，初始止损价 {t["stop"]:.8g}。价格顺着做空方向移动 {t["underlying_drop_pct"]:.2f}%，价格盈亏 {t["gross"]:+.2f} USDT，手续费 {t["entry_fee"]+t["exit_fee"]:.2f} USDT，资金费 {t["funding"]:+.2f} USDT。')
    lines+=['## 行情与持仓对照',
            f'![分钟价格、V2 持仓和 BTC 急跌时段]({out}/waterfall.png)',
            '各区间用合约分钟收盘价计算。下表的币池中位数取原名单 50 个币在同一起止时刻的涨跌幅。账户盈亏按当时实际持仓逐分钟计价。']
    headlines={'month_to_date':'整段回测','peak_to_trough':'BTC 最大峰谷跌幅','worst_60min':'BTC 最差 1 小时','worst_360min':'BTC 最差 6 小时','worst_1440min':'BTC 最差 24 小时'}
    event_table=['| 区间 | 开始（东京） | 结束（东京） | BTC | ETH | 50 币中位数 | 下跌币数 | V2 账户盈亏 |',
                 '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for e in j['events']:
        event_table.append(f'| {headlines[e["event"]]} | {local(e["start"])} | {local(e["end"])} | {e["btc_pct"]:+.2f}% | {e["eth_pct"]:+.2f}% | {e["basket_median_pct"]:+.2f}% | {e["coins_down"]} | {e["account_pnl"]:+.2f} USDT |')
    lines.append('\n'.join(event_table))
    lines+=['## 信号为什么成交或被过滤',
            f'规则要求币种近期触及前高、随后转弱。原 50 币产生了 {len(j["signals"])} 个符合形态的币种小时，其中 {sum(bool(s["plan"]) for s in j["signals"])} 个通过冻结模型门槛。账户同时只允许一笔持仓。']
    for event in j['rejected_by_slot']:
        lines.append(f'{local(event["entry"])}，{name(event["pair"])} 的做空信号通过，名额当时已由 '+ '、'.join(name(p) for p in event['held'])+' 占用。')
    recent=[s for s in j['signals'] if pd.Timestamp(s['entry'])>=pd.Timestamp(fast['start']) and not s['plan']]
    if recent:
        details='，'.join(f'{local(s["entry"])} 的 {name(s["pair"])} 为 {s["score"]:+.3f}' for s in recent)
        lines.append(f'从最急一小时开始到回测截止，以下候选低于模型入场门槛（{j["model_threshold"]:+.3f}）。{details}。分数表示模型预测的单位风险收益。')
    for t in trades:
        if t['closed'] and t['low_after_exit'] is not None:
            lines.append(f'{name(t["pair"])} 平仓后，后续最低分钟收盘价为 {t["low_after_exit"]:.8g}，较平仓价又低 {t["further_decline_pct"]:.2f}%。')
    lines+=['## 回测口径',
            f'原始 50 合约固定名单，3,000 USDT 独立账户，小时收盘产生信号，真实分钟 K 线模拟成交，双边各计 0.08% 手续费并计入历史资金费。每个合约核对了 {j["minute_candles_per_pair"]:,} 根已结束的分钟 K 线，月初前另载入 720 根小时线用于预热。截止时尚未完整收盘的小时只用来执行此前信号，分钟权益最大回撤为 {j["minute_close_drawdown_pct"]:.2f}%。',
            '日档使用币安公布的 SHA256 核验，当日使用公开接口。完整小时的成交 OHLCV 另与币安小时 K 线核对。使用上轮锁定的模型和规则。 [币安公开行情档案](https://github.com/binance/binance-public-data) · [币安 USDⓈ-M 行情接口](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/market-data)',
            f'[逐笔结果及行情窗口]({out}/result.json) · [原生逐笔账本]({ledger})']
    report.write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    return report


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('end')
    print(render(pd.Timestamp(cli.parse_args().end)))
