"""Render the evidence for the independent short in the desktop checkout."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd

from common import PROJECT, PROTOCOL, RESULTS, read_json

LABELS={'fixed30':'固定前 30','daily30':'每日前 30','fixed40':'固定前 40','daily40':'每日前 40',
        'fixed50':'原 50 币','fixed60':'扩展 60 币'}
DISPLAY=tuple(LABELS)
BASE=PROJECT.name+'/h04_research/standalone_short/'
ENTRIES={
    'failed_high':('冲高回落','价格创此前 72 小时新高后收回旧高点以下，收阴且位于本小时振幅底部 40%，从此前 24 小时低点到本小时高点的涨幅至少为之前 ATR 的四倍'),
    'pump_unwind':('急涨后破位','此前 72 小时低点至此前 12 小时高点涨幅至少 12%，随后首次收破此前六小时低点'),
    'crowded_unwind':('高资金费率后破位','最近一次已结算的资金费率至少为 +0.05%，结算距今不超过 12 小时，且首次收破此前六小时低点'),
    'bear_retest':('弱市反弹失败','BTC 收在其 168 小时均线以下，目标币 48 小时均线低于 168 小时均线，过去八小时曾反弹触及快线，且首次收破前三小时低点'),
    'down_break':('弱市跌破日低','BTC 和目标币都收在各自 168 小时均线以下，目标币首次收破此前 24 小时低点'),
    'compression':('窄幅整理后破位','此前 24 小时振幅相对价格不超过其七天滚动中位数的 80%，48 小时均线低于 168 小时均线，首次跌破此前 24 小时低点且成交量至少为此前 24 小时中位数的 1.25 倍'),
    'impulse_break':('放量跌破周低','价格首次收破此前 168 小时最低价，成交量达到此前 24 小时中位数两倍，收在本小时振幅的底部四分之一，且过去 24 小时跑输 BTC')}
EXITS={'bracket':'止盈设在 1.5 倍止损距离，最长持仓 48 小时。',
       'channel':'收盘高于此前 24 小时最高价后平仓，最长持仓 72 小时。'}


def pct(value):
    return f'{value:+.2f}%'


def compare(group,period,key):
    a=group['quality'][period][key]
    b=group['new'][period][key]
    if key=='return_pct' or key=='stressed_pct':
        return f'{pct(a)} → {pct(b)}'
    if key in ('dd_pct','win_pct'):
        return f'{a:.2f}% → {b:.2f}%'
    return f'{a} → {b}'


def chart(books,short_name):
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.is_file():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(1,3,figsize=(13.5,4.25),sharey=True)
    colors={'quality':'#716c65','new':'#087d77'}
    for ax,(era,pool,title) in zip(axes,[('main','daily30','每日成交额前 30'),
                                      ('main','fixed50','原 50 币'),('early','fixed50','早期已上市合约')]):
        both=books[era][pool]
        for name,label in [('quality','质量轮动'),('new',short_name)]:
            path=PROJECT/both[name]['ledger']/'hourly_equity.parquet'
            nav=pd.read_parquet(path).equity
            daily=nav.asfreq('D')
            ax.plot(daily.index,daily,color=colors[name],lw=1.55,label=label)
        if era=='main':
            date=pd.Timestamp(PROTOCOL['recent_test'][0],tz='UTC')
            ax.axvspan(date,daily.index[-1],color='#d1e4f0',alpha=.38,zorder=-1)
        ax.axhline(3000,lw=.8,ls=':',color='#949494')
        ax.set_title(title,fontsize=13,pad=10)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.tick_params(axis='x',labelrotation=35,labelsize=8)
        ax.tick_params(axis='y',labelsize=9)
        ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
        ax.margins(x=.005)
    axes[0].set_ylabel('账户权益（USDT）')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,1),frameon=False,ncol=2)
    fig.tight_layout(rect=(0,0,1,.9))
    path=RESULTS/'equity.png'
    fig.savefig(path,dpi=150,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def report():
    data=read_json(RESULTS/'comparison.json')
    checks=read_json(RESULTS/'verification.json')
    lock=read_json(RESULTS/'selection.json')
    early_info=read_json(RESULTS/'early_inputs.json')
    fresh=read_json(RESULTS/'december.json')['wallets']
    prior=read_json(RESULTS/'prior_year'/'comparison.json')
    dev=read_json(RESULTS/'development_1.json')
    books=data['books']
    name,rule=ENTRIES[lock['chosen']['setup']]
    chart(books,name)
    g=books['main']['fixed50']
    small=books['main']['daily30']
    title='# 独立做空策略与质量轮动'
    lines=[title,'','验证日期为 2026 年 12 月 5 日。两套策略分别从 3,000 USDT 起步，交易币安 USDT 本位永续合约。','']
    if data['passed'] and prior['beats_and_stress_positive'] and prior['has20']:
        lines.append('**新策略通过了预先固定的历史验收条件，也通过了额外留出年度的检验。**')
    elif data['passed']:
        lines.append('**新策略通过了主协议，但在额外留出的年度未通过独立对照。保留为研究策略。**')
    else:
        lines.append('**新策略未通过预先固定的替换条件，质量轮动继续保留。**')
    lines.extend(['',f"原 50 币池的三年净收益为 {compare(g,'full','return_pct')}，小时权益最大回撤为 {compare(g,'full','dd_pct')}。每日按成交额选前 30 币时，三年净收益为 {compare(small,'full','return_pct')}，小时权益最大回撤为 {compare(small,'full','dd_pct')}。下表箭头左边是质量轮动，右边是新策略。",'',
        '## 三年基线和最后一年','',
        '| 原候选内选币方式 | 三年净收益 | 三年最大回撤 | 最后一年净收益 | 最后一年最大回撤 | 最后一年胜率 | 最后一年交易笔数 |',
        '|---|---:|---:|---:|---:|---:|---:|'])
    for p in DISPLAY:
        row=books['main'][p]
        cols=[compare(row,a,b) for a,b in [('full','return_pct'),('full','dd_pct'),('test','return_pct'),
                         ('test','dd_pct'),('test','win_pct'),('test','trades')]]
        lines.append('| '+' | '.join([LABELS[p],*cols])+' |')
    lines.extend(['',
        '三年从 2023-12-01 起至 2026-11-30 止，最后一年从 2025-12-01 起。每日排名只使用原候选池内前一个完整 UTC 交易日的 USDT 成交额。固定前 30 与前 40 使用 2026-12-05 14:00 日本时间的榜单回看历史，有事后选币偏差。原 50 与扩展 60 各自的全池保留了全部可交易合约，因此固定与逐日两套结果相同。扩展 60 使用此前研究的十个补充合约，用户的额外十币名单未知。','',
        f'![三组独立账户的历史权益]({BASE}results/equity.png)','',
        '曲线显示每日 UTC 零点权益，起点均为 3,000 USDT。蓝色区域为主样本的最后一年，两年早期账户单独起算。表中最大回撤按小时权益计算。','',
        '## 交易规则与成本','',
        f'入选规则为「{name}」。每根 1 小时线收盘后，若{rule}，下一小时才有资格开空。要求至少 720 条小时历史，过去 24 小时按收盘价估算的交易额达到 500 万 USDT。所有币共用同一套规则。','',
        '实际成交后按 2.5 倍 24 小时 ATR 设置止损，距离限制在 1.2% 至 6%。'+EXITS[lock['chosen']['exit']]+'同时最多一笔空单。每笔按可交易权益 1.5% 预算初始止损和双边手续费。名义仓位再受一倍可交易权益及近期成交量约束，杠杆上限 10 倍。跳空和滑点可使实际亏损超过预算。','',
        '两版采用相同的 Freqtrade 1 小时信号、真实 1 分钟成交回放、每边 0.08% 手续费及历史资金费。额外成本检验以原成交数量和路径为准，每个成交方向再扣 0.05%，每次完整开平仓约增加 0.10%。','',
        '| 最后一年 | 每边另扣 0.05% 的净收益 | 每边另扣 0.10% 的净收益 | 新策略扣除最赚五笔后的已实现盈亏 |',
        '|---|---:|---:|---:|'])
    for p in DISPLAY:
        row=books['main'][p]
        a,b=(row[v]['test']['stress10_pct'] for v in ('quality','new'))
        rem=row['new']['test_detail']['net_excluding_best_five_usdt']
        lines.append(f"| {LABELS[p]} | {compare(row,'test','stressed_pct')} | {pct(a)} → {pct(b)} | {rem:+,.2f} USDT |")
    dx=g['new']['test_detail']
    lines.extend(['',
        f"原 50 币最后一年，每笔初始风险占开仓前账户权益的中位数为质量轮动 {g['quality']['test_detail']['median_initial_risk_pct']:.2f}%、新策略 {dx['median_initial_risk_pct']:.2f}%。按一笔计划止损损失定义 1R，两者平均每笔分别获得 {g['quality']['test']['mean_R']:+.2f}R 和 {g['new']['test']['mean_R']:+.2f}R。",'',
        f"原 50 币最后一年，新策略在 {dx['traded_pairs']} 个币上成交，其中 {dx['positive_pairs']} 个币的已实现净盈亏为正。12 个月中有 {dx['positive_months']} 个盈利月，最差连续六个月回报 {pct(dx['worst_rolling_six_months_pct'])}。最大回撤从 {dx['drawdown_peak'][:10]} 延续至 {dx['drawdown_trough'][:10]}。同一账户中，质量轮动与新策略的盈利因子分别为 {g['quality']['test_detail']['profit_factor']:.2f} 与 {dx['profit_factor']:.2f}。胜率以扣除费用和资金费后净盈利的完整开平仓笔数计算。跨越统计边界的持仓计入权益，逐笔分组只计窗口内完整开平的交易。",'',
        '## 检验过拟合','',
        '先固定了七类入场信号及两种出场，共 14 个候选。在第一个开发年只用原 50 币，按计入额外成本后表现较差的半年选出三个不同入场方式。第二个开发年分别在每日前 30、40、50 币重跑，按三个币池中最差的压力净收益选定一套。策略采用固定规则，无神经网络训练。','',
        '第一轮逐笔核查发现，直接在成交回调上修改的止损没有写回原生持仓，初步收益已作废。改用 Freqtrade 的成交后自定义止损回调后，按原协议从头重跑全部开发候选，再锁定胜出者。最近一年与早期两年已看过错误止损版本的结果。另在修正时预先留出 2020 年 12 月至 2021 年 11 月作独立复核，这一年的结果从未用于选择候选或参数。',''])
    first=next(r for r in dev['profiles'] if r['setup']==lock['chosen']['setup'] and r['exit']==lock['chosen']['exit'])
    win=lock['development'][0]['pools']
    lines.extend([f"最终入选的规则在第一个开发年共 {first['trades']} 笔，每边再扣 0.05% 后全年为 {pct(first['annual'])}，较差半年为 {pct(first['worst_half'])}。第二个开发年的压力净收益在每日前 30、40、50 币分别为 "+'、'.join(pct(win[p]['stressed_pct']) for p in ('daily30','daily40','daily50'))+'。','',
        f"另取 2021-12-01 至 2023-11-30 的两年作早期市场检验。截至该时段末，原 50 个合约中已有 {len(early_info['pairs'])} 个上市，每日有前日成交额记录的合约为 {early_info['minimum_daily_contracts']} 至 {early_info['maximum_daily_contracts']} 个。每日前 30 在不足 30 个时使用当时有记录的全部合约。",'',
        '| 早期两年 | 净收益 | 最大回撤 | 胜率 | 交易笔数 | 每边再扣 0.05% |',
        '|---|---:|---:|---:|---:|---:|'])
    for p,label in [('fixed50','当时已上市全池'),('daily30','每日前 30')]:
        row=books['early'][p]
        cols=[compare(row,'full',k) for k in ('return_pct','dd_pct','win_pct','trades','stressed_pct')]
        lines.append('| '+' | '.join([label,*cols])+' |')
    lines.extend(['','| 早期市场分段 | 已上市全池净收益 | 每日前 30 净收益 |','|---|---:|---:|'])
    for date in books['early']['fixed50']['new']['halves']:
        def half(p):
            row=books['early'][p]
            return ' → '.join(pct(row[v]['halves'][date]['return_pct']) for v in ('quality','new'))
        lines.append(f"| {date} 起六个月 | {half('fixed50')} | {half('daily30')} |")
    old,new=(prior['wallets'][v]['metrics'] for v in ('quality','new'))
    lines.extend(['',
        f"额外留出的 2020-12-01 至 2021-11-30 年度只用已上市的原候选合约，截至期末共 {prior['markets']} 个。相同的全池单空仓账户，质量轮动与新策略净收益为 {pct(old['return_pct'])} → {pct(new['return_pct'])}，最大回撤 {old['dd_pct']:.2f}% → {new['dd_pct']:.2f}%，胜率 {old['win_pct']:.2f}% → {new['win_pct']:.2f}%，完成 {old['trades']} → {new['trades']} 笔。每边再扣 0.05% 后为 {pct(old['stressed_pct'])} → {pct(new['stressed_pct'])}。"])
    old_cap=prior['wallets']['quality']['volume']
    new_cap=prior['wallets']['new']['volume']
    lines.extend(['',f"该年度质量轮动有 {old_cap['affected_trades']} 笔交易的成交量超过分钟记录或落在零成交量分钟，相关交易净盈亏 {old_cap['affected_trade_net_usdt']:+.2f} USDT。新策略有 {new_cap['affected_trades']} 笔。"])
    lines.extend(['',
        '按共同月份对各币池使用配对的三个月区块，重复抽样 20,000 次。下表是新策略相对质量轮动的净收益差值 95% 描述性区间，单位为百分点。同一日期的币池共享行情，不能把它们当成独立实验。','',
        '| 币池 | 最后一年 | 早期两年 |','|---|---:|---:|'])
    def ci(era,p):
        pair=data['paired'][era]['delta_points_ci95'].get(p)
        return f'[{pair[0]:+.1f}, {pair[1]:+.1f}]' if pair else '—'
    for p in DISPLAY[:-1]:
        lines.append(f'| {LABELS[p]} | {ci("main",p)} | {ci("early",p)} |')
    early_minutes=sum(x['1m-futures']['interior_missing_minutes'] for x in early_info['data'].values())
    n=sum(z['verified_trades'] for a in checks.values() for z in a['pools'].values())
    prefixes=sum(z['asset_prefixes'] for z in checks.values())
    short=fresh['new']['metrics']
    limits=[]
    for era,group in books.items():
        for p, versions in group.items():
            if p in ('daily50','daily60'):
                continue
            for v,z in versions.items():
                cap=z['capacity']
                if cap['zero_volume'] or cap['above100']:
                    period='三年' if era=='main' else '早期两年'
                    pool_name=LABELS[p] if p!='fixed50' or era=='main' else '当时已上市全池'
                    limits.append(f"{period}{pool_name}的{'新策略' if v=='new' else '质量轮动'}有 {cap['zero_volume']} 次和 {cap['above100']} 次")
    lines.extend(['',
        f"另外将 2026-12-01 至 12-03 作为三年以后的补充观察。原版 {fresh['quality']['metrics']['trades']} 笔、{pct(fresh['quality']['metrics']['return_pct'])}，新策略 {short['trades']} 笔、{pct(short['return_pct'])}。这三天在开发日以前，样本也很少。",'',
        f"逐笔复核覆盖新策略的 {n:,} 笔已平仓交易，包含不同回测账户在相同时刻做出的相同交易。每笔都检查信号时点、适用的前一日排名、实际生效止损、下单容量和风险预算。对三个历史区间的小时数据做了 {prefixes} 次截断核对。两版订单账本均与最终资金结算对账。小时权益使用已成交期货价格估值，资金费按原生账本在平仓时确认。",'',
        f"较早两年的交易所分钟数据有 {early_minutes:,} 个内部缺失分钟，均在 ICP 的 2022 年 9 月两段交易记录之间。9 个合约另有五天的本地和月度归档缺口，已从交易所逐日接口补齐。逐分钟回放会在指定成交小时缺少价格时终止。币池从今天的发布名单向历史回溯，仍有存活偏差。主样本原版的表现之前也已查看。",'',
        '按币与分钟合并订单数量后，依次统计零成交量分钟数和订单量超过该分钟全市场成交量的次数。'+('，'.join(limits)+'。' if limits else '所列回测账户两项均为零。'),'',
        '原 50 币三年，新策略出现 '+str(g['new']['capacity']['above10'])+' 个成交分钟占市场成交量超过 10%，单分钟最高占比 '+f"{g['new']['capacity']['highest_nonzero_pct']:.1f}%。"+'原版和新策略均依据分钟 OHLCV 及相同的原生回测成交顺序，订单簿排队、毫秒级路径及逐档冲击成本无法从这些数据还原。','',
        '## 验收与交付',''])
    names={'higher_full_50':'原 50 币三年净收益超过质量轮动','every_core_positive':'最后一年全部核心币池净收益为正',
           'every_core_stress_positive':'最后一年全部核心币池额外成本后仍为正','every_core_beats_net':'最后一年每个核心币池均跑赢质量轮动',
           'all_core_have_20':'最后一年每个核心币池至少 20 笔','worst_core_dd_not_higher':'最后一年核心币池中最差回撤不高于原版',
           'both_early_beat_cash':'两个早期币池均跑赢质量轮动','both_early_stress_positive':'两个早期币池额外成本后均盈利',
           'both_early_have_20':'两个早期币池各至少 20 笔'}
    for k,passed in data['criteria'].items():
        lines.append(f"- {'通过' if passed else '**未通过**'}　{names[k]}")
    lines.extend(['','研究分支保存了独立策略和默认模拟配置。模拟配置使用原 50 币、3,000 USDT 及独立数据库。将模拟配置中的 `short_pool_size` 设为 30 或 40 时，会在原候选中使用前一 UTC 日的实际 USDT 成交额重排。','',
        '新策略的六项测试覆盖因果信号、仓位、模拟配置、成交额排名和原生止损回调。Windows 上扩展回归有 118 项通过，三项旧 GUI 测试分别依赖 POSIX 路径、发行版运行环境及符号链接权限。另有五个旧组合测试模块依赖 POSIX 的 fcntl，未能在 Windows 收集。发布策略的 340 项依赖源核查通过。','',
        f'策略与配置见 [Freqtrade 策略]({PROJECT.name}/user_data/strategies/ConfirmedWeaknessShort.py) 和 [模拟配置]({PROJECT.name}/config.confirmed-short.paper.json)。',
        f'完整数据见 [预设协议]({BASE}protocol.json)、[开发选择]({BASE}results/selection.json)、[回测比较]({BASE}results/comparison.json)、[额外留出年度]({BASE}results/prior_year/comparison.json) 和 [逐笔核验]({BASE}results/verification.json)。',
        f"桌面副本保留了 [原 50 币新策略逐笔成交]({PROJECT.name}/{g['new']['ledger']}/trades.parquet) 和 [同池质量轮动逐笔成交]({PROJECT.name}/{g['quality']['ledger']}/trades.parquet)。",
        '行情字段与策略回调见 [币安公开数据](https://github.com/binance/binance-public-data#futures) 和 [Freqtrade 官方文档](https://www.freqtrade.io/en/stable/strategy-callbacks/)。',''])
    path=PROJECT.parent/'独立做空策略验证.md'
    path.write_text('\n'.join(lines),encoding='utf-8',newline='\n')
    print(path)


if __name__=='__main__':
    report()
