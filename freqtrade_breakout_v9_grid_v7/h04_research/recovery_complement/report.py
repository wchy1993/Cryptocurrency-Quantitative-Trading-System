"""Render comparison tables from reconciled native accounts and the fixed candidate manifests."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import dates as mdates
from matplotlib import font_manager
import numpy as np
import pandas as pd

from wallet import HERE, RESULTS, WORK, read_json


NAMES = {'old':'原 Recovery','basis':'小时标记价回归','dual':'双信号补位'}


def pc(x):
    return f'{x:+.2f}%'


def add_table(lines, columns, rows):
    lines.extend(['', '| '+' | '.join(columns)+' |', '|'+'|'.join(['---']*len(columns))+'|'])
    lines.extend('| '+' | '.join(map(str,row))+' |' for row in rows)
    lines.append('')


def chart(models):
    plt.rcParams['font.family'] = ['Microsoft YaHei' if any(f.name=='Microsoft YaHei' for f in font_manager.fontManager.ttflist) else 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(2,1,figsize=(11.5,7.7),sharex=True,layout='constrained')
    colors=['#596579','#126b80','#a35219','#46783e']
    for ax, quiet, title in zip(axes, ('','_quiet'), ('独立账户，可以在任一合格时点入场','严格补位账户，主策略重新持仓后让仓'),strict=True):
        for model, color in zip(models, colors):
            frame = pd.read_parquet(RESULTS/'wallets'/(model+'_5bp'+quiet)/'hourly_equity.parquet')
            line = frame.equity.resample('D').last()
            ax.plot(line.index,line.values,label=NAMES[model],linewidth=1.65,color=color)
        ax.axhline(3000,color='#667085',alpha=.5,linewidth=.9,linestyle='--')
        split=pd.Timestamp('2026-01-01',tz='UTC')
        ax.axvline(split,color='#777',alpha=.65,linewidth=.9,linestyle=':')
        ax.annotate('留出期开始',(split,.97),xycoords=('data','axes fraction'),xytext=(4,0),
                    textcoords='offset points',ha='left',va='top',fontsize=8,color='#525b65')
        ax.set_xlim(pd.Timestamp('2024-01-01',tz='UTC'),pd.Timestamp('2026-12-01',tz='UTC'))
        ax.grid(axis='y',color='#d6dce0',linewidth=.7,alpha=.8)
        ax.spines[['right','top']].set_visible(False)
        ax.set_ylabel('权益（USDT）')
        ax.set_title(title,loc='left',fontsize=12)
        ax.legend(loc='best',ncols=2,frameon=False,fontsize=9)
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,4,7,10]))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    fig.suptitle('第四策略的日末权益　|　2024-01 至 2026-11',fontsize=16)
    fig.savefig(RESULTS/'equity.png',dpi=155,facecolor='white')
    plt.close(fig)


def main():
    audit = read_json(RESULTS/'comparison.json')
    wallets = audit['wallets']
    models = ['old','basis']
    if 'dual_5bp' in wallets:
        models.append('dual')
    lock = read_json(HERE/'protected_selection.json')
    prot = f"protect{lock['distance']}_{int(lock['stall'])}"
    if prot+'_5bp' in wallets:
        models.append(prot)
        NAMES[prot] = '分段锁盈延续'
    for m in models:
        if not all(m+suffix in wallets for suffix in ('_0bp','_5bp','_5bp_quiet')):
            raise ValueError(f'Incomplete comparison for {m}')
    chart(models)
    base, base_quiet = wallets['old_5bp'], wallets['old_5bp_quiet']
    lines = ['# 第四策略独立账户对照','',
             '2024-01-01 00:00 至 2026-11-30 结束，UTC，共 35 个完整自然月。每个账户独立投入 3,000 USDT，最多同时持有一笔。']
    eligibility = {}
    for m in models[1:]:
        w, q = wallets[m+'_5bp'], wallets[m+'_5bp_quiet']
        eligibility[m] = dict(总净收益=w['end_equity']>base['end_equity'], 单笔净收益=w['net_per_trade']>base['net_per_trade'],
            盈亏比=w['payoff']>base['payoff'], 压力盈利=w['end_equity']>3000, 留出期盈利=w['years'][-1]['return_pct']>0,
            空闲补位=(q['end_equity']>max(3000,base_quiet['end_equity'])), 交易频率=(w['trades_per_month']>=8 and q['trades_per_month']>=4))
    (RESULTS/'replacement_checks.json').write_text(json.dumps(eligibility,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    qualified = [NAMES[k] for k,x in eligibility.items() if all(x.values())]
    lines += ['', ('通过预设收益、盈亏比、留出期、补位和频率门槛的候选为'+'、'.join(qualified)+'。实盘依赖与统计限制见下。')
                 if qualified else '本轮没有候选同时通过预设的替换门槛，第四仓继续以原 Recovery 为基线。']
    lines += ['','## 独立策略，压力成交','',
              '单边综合成本 0.13%，每笔进出均计费。成交量上限为该合约当分钟成交量的 5%，退出遇容量不足可延迟。权益已计永续资金费。盈亏比为每笔盈利的平均净 U 数除以每笔亏损绝对值的平均净 U 数。']
    def table_account(suffix):
        rows=[]
        for m in models:
            w=wallets[m+suffix]
            rows.append([NAMES[m], f"{w['end_equity']:,.2f}", pc(w['return_pct']), f"{w['min_dd']:.2f}%",
                         f"{w['trades']} / {w['trades_per_month']:.1f}",f"{w['win_rate_pct']:.2f}%",
                         f"{w['win_u']:.2f} / {w['loss_u']:.2f}", f"{w['payoff']:.3f}", f"{w['net_per_trade']:+.2f}",f"{w['profit_factor']:.2f}"])
        add_table(lines,['策略','期末 U','净收益','分钟最大回撤','笔数 / 月均','胜率','均赢 / 均亏 U','盈亏比','单笔净 U','利润因子'],rows)
    table_account('_5bp')
    lines += ['## 空闲时段的独立策略','',
              f"用单独的 H04、Pullback V2、半仓补单做空三策略账户产生 {audit['primary_trades']} 笔交易。每个整点只读取严格早于该时点的成交。三套都空仓且距离最近一次开仓至少六小时，才允许第四仓开单；符合该条件的整点占 {audit['quiet_fraction']:.2%}。三策略一旦重新持仓，第四仓在下一个可成交分钟退出。各策略都从 3,000 U 重新运行。"]
    table_account('_5bp_quiet')
    if 'dual' in models:
        add_table(lines,['双信号补位的实际来源','独立笔数','独立净 U','严格补位笔数','严格补位净 U'],[
            [label, a['trades'],f"{a['net']:+,.2f}",q['trades'],f"{q['net']:+,.2f}"]
            for key,label in (('long','原 Recovery 多头'),('short','原 Recovery 空头'),('dislocation','新增标记价回归'))
            for a,q in [(wallets['dual_5bp']['by_signal'][key],wallets['dual_5bp_quiet']['by_signal'][key])]])
    lines += ['各账户使用相同的主策略时钟。共享资金、组合优先级和同一分钟订单争用对真实四策略的影响，需要完整四策略钱包才能计量。']
    handoff=[]
    for m in models:
        w=wallets[m+'_5bp_quiet']
        handoff.append([NAMES[m], w['exit_reasons'].get('yield_to_primary',0), f"{w['exit_net_u'].get('yield_to_primary',0):+,.2f}",
                        f"{w['overlapped_open_minutes_pct']:.2f}%", w['simultaneous_primary_entries']])
    add_table(lines,['策略','为主策略让仓笔数','让仓成交净 U','持仓分钟与主策略重叠占比','同分钟新开仓次数'],handoff)
    lines += ['另跑一次仅限制开仓的账户。若第四仓开仓后主策略重新交易，允许第四仓按自己的规则持有到退出。这一口径能估算立即让仓对结果的影响，两套仓位可能同时占用资金。']
    add_table(lines,['只限制开仓','期末 U','净收益','胜率','笔数','月均笔数','持仓分钟与主策略重叠占比'],[
        [NAMES[m], f"{w['end_equity']:,.2f}",pc(w['return_pct']),f"{w['win_rate_pct']:.2f}%",w['trades'],f"{w['trades_per_month']:.1f}",
         f"{w['overlapped_open_minutes_pct']:.1f}%"] for m in models for w in [wallets[m+'_5bp_entryidle']]])
    rows=[]
    for m in models:
        for suffix, label in (('_5bp','全年机会'),('_5bp_quiet','仅空闲')):
            w=wallets[m+suffix]
            rows.append([NAMES[m],label,*[pc(y['return_pct']) for y in w['years']],f"{w['years'][-1]['trades']}",
                         f"{w['profitable_months']}/35",f"{w['mean_hold_hours']:.1f}",f"{w['net_per_held_hour']:+.3f}",
                         f"{w['exp_equity_bps']:+.2f}"])
    lines += ['','## 分年验证与持仓效率','', '表中收益按各段起始权益计算，连续复利。最后一段为固定规则的 2026 年 1–11 月。']
    add_table(lines,['策略','账户','2024','2025','2026年1–11月','留出期笔数','盈利月','平均持仓小时','每持仓小时净 U','每笔占开仓前权益的净基点'],rows)
    lines += ['## 原费率对照与稳健性','', '标准回测成本为单边 0.08%，执行沿用重建分钟撮合。两种成本的结果分别重新运行。']
    add_table(lines,['策略','标准期末 U','标准净收益','标准胜率','压力净收益','压力盈利币种 / 交易币种','扣除贡献最大的币后账面净 U'],[
        [NAMES[m],f"{wallets[m+'_0bp']['end_equity']:,.2f}",pc(wallets[m+'_0bp']['return_pct']),f"{wallets[m+'_0bp']['win_rate_pct']:.2f}%",
         pc(wallets[m+'_5bp']['return_pct']),f"{wallets[m+'_5bp']['concentration']['profitable_pairs']}/{wallets[m+'_5bp']['concentration']['traded_pairs']}",
         f"{wallets[m+'_5bp']['concentration']['ledger_profit_ex_top1']:+,.2f}"] for m in models])
    lines += ['剔除最大贡献币是已成交账本的归因；改币池后仓位会重新分配，真实路径需要另跑。']
    if 'dual' in models:
        q=wallets['dual_5bp_quiet']
        lines += ['',f"严格补位的双信号账户净赚 {q['end_equity']-3000:,.2f} U。按已成交币种归因，扣除盈利贡献最大的三个币后，余下合计 {q['concentration']['ledger_profit_ex_top3']:+,.2f} U。"]
    lines += ['','按三个月连续区块对同月收益差重采样 10,000 次。区间为相对原版的年化复利差，35 个月包含开发期，样本量较小。']
    add_table(lines,['候选','压力账户','跑赢原版的月份','相对年化差','区块重采样95%区间'],[
        [NAMES[m],label,str(audit['paired'][m+s]['months_beating'])+'/35',pc(audit['paired'][m+s]['annual_relative_pct']),
         ' 至 '.join(pc(x) for x in audit['paired'][m+s]['paired_annual_relative_95pct'])]
        for m in models[1:] for s,label in (('_5bp','全部'),('_5bp_quiet','仅空闲'))])
    lines += ['## 固定规则与淘汰记录','',
              '- 原 Recovery 为多空双向，发布参数初始止损分别为 3.5 和 4 倍 ATR，目标均为 1.5 倍 ATR。按真实净平仓流水衡量盈亏。',
              '- 全新小时标记价回归在整点观察 50 个候选，合约成交价较同期标记价折价至少 0.30% 做多，溢价至少 0.30% 做空。按偏离幅度排序，入场时须仍有 0.26% 的有利偏离。标记价提供参照，进出场均按合约实际分钟行情撮合。两倍小时 ATR 止盈和止损，最长三小时。',
              '- 双信号补位优先采用原 Recovery 信号；没有可执行的原信号时才使用小时标记价回归。两种信号共用一个持仓名额、风险预算和冷却时钟。价差仓尚未平仓时，随后出现的原信号可能错过。',
              '- 分段锁盈延续沿用原入场，在已收盘的分钟价格走出 1.5 ATR 后锁定至少 1.1 ATR，放弃原固定止盈。开发期事先限定了 1 或 2 ATR 的跟踪距离以及是否启用 12 小时停滞退出。']
    rows=[]
    olddev=read_json(RESULTS/'old_5bp_20260101.json')
    for name,key in [('原 Recovery','old'),('双信号补位','dual'),('15分钟标记价回归','quarter')]+[(f"锁盈 {r['distance']} ATR"+('、12小时停滞退出' if r['stall'] else ''),f"protect{r['distance']}_{int(r['stall'])}") for r in lock['development']]:
        b=read_json(RESULTS/(key+'_5bp_20260101.json'))
        rows.append([name,*[pc(x['return_pct']) for x in b['years']],pc(b['full']['return_pct']),b['full']['trades']])
    add_table(lines,['开发候选','2024','2025','连续两年','笔数'],rows)
    lines += ['首轮还尝试了 8 类入场信号及两种退出方式，包括扫低反转、趋势回踩与资金费率拥挤。没有一个在 2024 和 2025 两年都实现成本后正收益。小时标记价规则只在四组预先列出的阈值和持仓期中选取；15 分钟版本在开发期亏损后淘汰。']
    delay=wallets['basis_5bp_delay60']
    lines += ['', f"同样的小时标记价信号延迟到一分钟后的实际开盘价，并再次检查价差后，35 个月净收益从 {pc(wallets['basis_5bp']['return_pct'])} 变为 {pc(delay['return_pct'])}，笔数从 {wallets['basis_5bp']['trades']} 变为 {delay['trades']}。"]
    delay_models=[m for m in models if m+'_5bp_delay60' in wallets]
    add_table(lines,['一分钟额外入场延迟','压力净收益','胜率','笔数','留出期净收益'],[
        [NAMES[m],pc(w['return_pct']),f"{w['win_rate_pct']:.2f}%",w['trades'],pc(w['years'][-1]['return_pct'])]
        for m in delay_models for w in [wallets[m+'_5bp_delay60']]])
    if 'dual' in delay_models:
        dx,ox=wallets['dual_5bp_delay60'],wallets['old_5bp_delay60']
        lines += [f"双信号相对原版的累计收益差从常规压力情形的 {wallets['dual_5bp']['return_pct']-base['return_pct']:+.2f} 个百分点，变为延迟一分钟后的 {dx['return_pct']-ox['return_pct']:+.2f} 个百分点。延迟情形在 2026 年留出段的差为 {dx['years'][-1]['return_pct']-ox['years'][-1]['return_pct']:+.2f} 个百分点。"]
    early=read_json(RESULTS/'earlier_continuation.json')
    past=read_json(RESULTS/'basis_development.json')[0]['folds']
    es=early['windows']
    lines += ['',f"更早的两个年度窗口为 2021-12 至 2022-11、2022-12 至 2023-11。在当时有历史的 {early['available_contracts']} 个合约上用统一分钟近似撮合，原 Recovery 分别 {pc(es['2021-12-01']['0_0']['return_pct'])}、{pc(es['2022-12-01']['0_0']['return_pct'])}。小时标记价规则分别 {pc(past[0]['0']['ret'])}、{pc(past[1]['0']['ret'])}。早期检验采用近似下单量和独立窗口。"]
    lines += ['','## 执行边界与文件','',
              '所有 35 个月的主表使用 Freqtrade 原生永续合约账户、逐分钟 OHLCV 执行和冻结的原 50 币名单，最大回撤按每分钟收盘权益重建。分钟内仍可能出现更深回撤。固定名单有历史选择偏差；综合费率、量限和延迟只能近似真实买卖价差、队列与断线。2026 年 1–11 月只用于本次固定候选的时间留出，此市场和原组合此前已被研究。历史结果无法保证实盘盈利。',
              '', '公开 15 分钟标记价经过 Binance 原始压缩包 SHA-256 验证，并逐小时与已有标记价收盘核对。[Binance 公共行情](https://github.com/binance/binance-public-data) · [Freqtrade 撮合假设](https://www.freqtrade.io/en/stable/backtesting/#assumptions-made-by-backtesting)',
              '', '本目录的 [comparison.json](comparison.json) 保存逐月结果、分钟回撤和容量核对。[price_data.json](price_data.json) 记录冻结行情和公开标记价的哈希与撮合依赖版本。各账户的 [wallets](wallets/) 子目录包含复核用的原生交易账本、CSV 成交明细及小时权益。图中为按日抽取的压力权益。',
              '', '![压力账户权益](equity.png)']
    (RESULTS/'对照报告.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__ == '__main__':
    main()
