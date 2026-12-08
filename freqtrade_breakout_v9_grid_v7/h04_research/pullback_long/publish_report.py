"""Reconcile all three long wallets, export fills, plot comparable paths and write the report."""
from pathlib import Path
import numpy as np
import pandas as pd
from replay_long import HERE, PROJECT, RESULTS, digest, read_json, native
from locations import HOLD, PRIOR, save_json
from portfolio_minute import portfolio_minute_risk
from report_data import uncertainty

RULES=('original','normal_trail','normal_trail_runner')
NAMES=('原回踩 V2','普通档保护','普通档保护＋强档延长')
CASES={'published':'发布成本，全 50 币','stress':'压力成本，全 50 币','delay60':'压力成本，开仓晚 60 秒',
       'turnover30':'原池按昨日成交额取前 30','turnover40':'原池按昨日成交额取前 40',
       'all50ready':'实盘同步门槛，等足 50 币','forward3000':'2026 年 1–11 月重置 3,000 U',
       'outside39':'另外 39 个合约（35 个月）','early38':'2021-12 至 2023-11（38 币）',
       'new40':'另一组 40 个合约（31 个月）','prior27':'2020-12 至 2021-11（27 币）'}
EXTRA={'published':'published','stress':'stress','delay60':'delay','turnover30':'top30','turnover40':'top40',
       'all50ready':'strict','forward3000':'restart'}


def gather():
    primary=read_json(RESULTS/'verification.json')
    summary={}; trades=[]; months=[]; curves={}
    for case in CASES:
        group={}
        for rule in RULES:
            if case in ('new40','prior27'):
                p=RESULTS/'confirmation'/f'{rule}_{case}.json'
            elif rule!='normal_trail':
                p=HERE/primary[case][rule]['receipt']
            elif case=='early38':
                p=RESULTS/'normal_trail_early_5bp.json'
            elif case=='outside39':
                p=RESULTS/'confirmation/normal_trail_known39.json'
            else:
                p=RESULTS/'confirmation'/f'{rule}_{EXTRA[case]}.json'
            rec=read_json(p)
            folder=PROJECT/rec['directory']
            ledger=pd.read_parquet(folder/'trades.parquet')
            assert digest(folder/'trades.parquet')==rec['trades_sha256']
            assert ledger.enter_tag.eq('grid_box_long').all() and not ledger.is_short.any() and not ledger.is_open.any()
            assert np.isclose(3000+ledger.profit_abs.sum(),rec['full']['end_equity'],rtol=1e-9,atol=.02)
            fee=.0008 if case=='published' else .0013
            assert ledger.fee_open.eq(fee).all() and ledger.fee_close.eq(fee).all()
            if case!='published':
                assert rec['capacity']['highest_nonzero_pct']<=5.000001 and not rec['capacity']['zero_volume']
            if case in primary and rule in primary[case]:
                risk=primary[case][rule]['minute_risk']
            else:
                from locations import EARLY, FRESH
                archive={'new40':HOLD,'prior27':PRIOR,'early38':EARLY,'outside39':FRESH}.get(case)
                tape=native.MappedMinutes(archive/'minutes') if archive else native.PoolMinutes()
                risk=portfolio_minute_risk(rec,tape)
            group[rule]=dict(receipt=p.relative_to(HERE).as_posix(),full=rec['full'],years=rec['years'],
                             minute_risk=risk,maximum_participation_pct=rec['capacity']['highest_nonzero_pct'],
                             max_deferred_exit_minutes=rec['max_delay'],ledger_sha256=rec['trades_sha256'])
            columns=['pair','open_date','close_date','open_rate','close_rate','amount','leverage','fee_open','fee_close',
                     'initial_stop_loss_abs','trade_duration','exit_reason','funding_fees','profit_ratio','profit_abs']
            trades.append(ledger[columns].assign(rule=rule,scenario=case))
            months.extend(dict(rule=rule,scenario=case,**m) for m in rec['months'])
            if case in ('published','stress','all50ready','forward3000'):
                curve=pd.read_parquet(folder/'hourly_equity.parquet').iloc[:,0]
                curves[case+'__'+rule]=curve
        ref=read_json(HERE/group['original']['receipt'])
        for rule in RULES[1:]:
            if rule in group:
                group[rule]['paired_vs_original']=uncertainty(ref,read_json(HERE/group[rule]['receipt']))
        summary[case]=group
    out=RESULTS/'ledgers'
    pd.concat(trades,ignore_index=True).to_csv(out/'individual_trades.csv',index=False,float_format='%.10g')
    pd.DataFrame(months).to_csv(out/'monthly.csv',index=False,float_format='%.10g')
    curves=pd.DataFrame(curves)
    curves.to_parquet(out/'hourly_equity.parquet')
    save_json(RESULTS/'three_rule_checks.json',summary)
    return summary,curves


def draw(curves):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.ticker import StrMethodFormatter
    from matplotlib import font_manager
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.is_file():
        plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus']=False
    fig,axs=plt.subplots(2,1,figsize=(10,6.7),sharex=True)
    colors=('#303843','#03796f','#bf5b23')
    for ax,case,title in zip(axs,['stress','all50ready'],['原冻结币池中已有行情的合约可交易','全部 50 币同步后才开放交易']):
        for rule,name,color in zip(RULES,NAMES,colors):
            s=curves[case+'__'+rule].dropna().resample('D').last()
            ax.plot(s.index,s.values,color=color,lw=1.7,label=name)
        ax.set_title(title,loc='left',fontsize=12)
        ax.set_ylabel('权益（USDT）')
        ax.grid(axis='y',color='#e1e4e6',linewidth=.7)
        ax.spines[['top','right']].set_visible(False)
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        ax.axvline(pd.Timestamp('2026-01-01',tz='UTC'),color='#626b73',ls=':',lw=1.1)
        ax.text(pd.Timestamp('2026-01-06',tz='UTC'),.92,'2026 检验期',transform=ax.get_xaxis_transform(),fontsize=8,color='#555')
    axs[0].legend(loc='upper left',frameon=False,fontsize=9)
    axs[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    fig.suptitle('回踩做多独立账户权益 · 单边成本 0.13%，分钟成交量上限 5%',fontsize=15,x=.085,ha='left')
    fig.tight_layout(rect=[0,0,1,.96])
    fig.savefig(RESULTS/'equity.png',dpi=150,bbox_inches='tight')
    plt.close(fig)


def build_report(s):
    ledger=pd.read_csv(RESULTS/'ledgers/individual_trades.csv')
    strict=ledger.loc[ledger.scenario.eq('all50ready')]
    winners=strict.loc[strict.profit_abs>0].groupby('rule').profit_abs.mean()
    expectancy=strict.groupby('rule').profit_abs.mean()
    rows=['# 回踩做多策略对照','',
          '三版都使用独立 3,000 USDT 账户，从 2024-01-01 00:00 UTC 算到 2026-11-30 结束。建议实盘保留原回踩 V2，独立模拟优先观察普通档保护版。它在全池就绪和 2026 年重置账户的对照中提高了胜率，但两次的累计收益都低于原版。','',
          '## 三版做了什么','',
          '- 原回踩 V2 用前一根收盘小时线识别突破后的回踩，每次允许强、普通各一笔，共用初始风险上限 1.85%。',
          '- 普通档保护版只调整普通信号。成交后，一根完整的 1 分钟 K 线收盘盈利达到初始风险的 0.75 倍，止损上移到可覆盖双边费用及缓冲、并保住当前浮盈 25% 的较高价格。之后只能收紧。',
          '- 强档延长版沿用上述保护，同时把强信号启动追踪后的距离从 3 ATR 放宽到 4 ATR，最长持仓从 72 小时延到 96 小时。三版使用相同的开仓信号、优先级、初始止损、费率、额度和冷却。','',
          '## 同一起点的账户结果','',
          '下表每格依次为累计净收益率、净盈利交易胜率、分钟收盘权益最大回撤、平仓笔数。回撤包含持仓浮盈亏。交易在手续费和资金费结算后判定胜负。','',
          '| 执行或样本 | 原回踩 V2 | 普通档保护 | 普通档保护＋强档延长 |','|---|---:|---:|---:|']
    for case,label in CASES.items():
        cells=[]
        for name in RULES:
            obj=s[case].get(name)
            if not obj:
                cells.append('未测');continue
            f=obj['full']
            cells.append(f"{f['return_pct']:+.2f}% / {f['win_rate_pct']:.2f}% / {obj['minute_risk']['drawdown_pct']:.2f}% / {f['trades']}")
        rows.append('| '+' | '.join([label]+cells)+' |')
    rows+=['','## 分年与可执行性','',
           '连续复利，单边成本 0.13%、逐分钟限量。每格为该段净收益率及胜率。2026 一栏覆盖 1–11 月。','',
           '| 区间 | 原回踩 V2 | 普通档保护 | 普通档保护＋强档延长 |','|---|---:|---:|---:|']
    for i,year in enumerate(('2024','2025','2026 年 1–11 月')):
        row=[s['stress'][rule]['years'][i] for rule in RULES]
        rows.append('| '+' | '.join([year]+[f"{m['return_pct']:+.2f}% / {m['win_rate_pct']:.2f}%" for m in row])+' |')
    rows+=['','![压力成本下的两种权益曲线](results/equity.png)','',
           '原名单中的 HYPE 合约在本档案中最晚出现。50 币首次能一起依据已收盘 K 线做决定的时间是 2025-05-30 12:00 UTC。35 个月的 25,560 个小时中，13,188 小时满足同步门槛。严格对照在此前一直持有现金。2026 重置对照清空旧持仓和历史风控状态，让三版从同一笔新资金起跑。连续账户在 2026 年继承了不同的权益、仓位与回撤记录，收益排名和重置账户有差异。','',
           f"严格对照中，原版每笔赢家平均赚 {winners['original']:.2f} U，普通档保护版为 {winners['normal_trail']:.2f} U。计入所有输赢后，每笔平均净盈利分别为 {expectancy['original']:.2f} U 和 {expectancy['normal_trail']:.2f} U。这解释了保护版胜率更高、最终权益却略低的原因。", '',
           '发布口径按单边 0.08% 收费。压力口径把每边成本提高到 0.13%，包括额外 5 个基点的摩擦预算。入场前用最近 5 根完整分钟线的成交量中位数限制数量，成交匹配再检查该分钟真实成交量的 5%。三版均用真实分钟价格、合约精度、历史资金费、逐仓保证金和原风控。延迟场景整笔延后一分钟，以当时价格重新计算可成交数量。逐笔订单簿、盘口排队和交易所真实止损确认耗时尚无前瞻实测。','',
           '## 胜率改善的可信度','',
           '前 24 个月比较 20 个候选和原版，覆盖入场过滤、新信号、利润保护与追踪。强档延长版在两年分别提高收益和胜率，先锁定规则，再查看 2026 年及第一组 39 个池外币。普通档保护版也来自这轮已登记的规则。其第二轮确认在看到首选的严格对照以后登记，所以相同 35 个月对它只算回顾性对照。之后用另 40 个完全不同的合约（2024-01 至 2026-07）及更早的 27 币样本（2020-12 至 2021-11）检验，期间没有调整阈值。35 个月的原始名单带有事后选池影响。','']
    for rule,label in zip(RULES[1:],NAMES[1:]):
        q=s['stress'][rule]['paired_vs_original'];lo,hi=q['win_delta_pp_interval']
        rows.append(f"- {label}在压力口径中有 {q['new_better_months']} 个月收益高于原版、{q['new_worse_months']} 个月低于原版。按相同月份配对，以连续 3 个月为一块重复抽样 6,000 次，胜率差的 95% 区间为 {lo:+.2f} 至 {hi:+.2f} 个百分点。")
    rows+=['','这些区间描述固定名单和本段行情内的不确定性，未校正多次研究及事后选池。新版本在另外 40 个合约上也录得负收益，提高交易胜率未能解决币池迁移后的亏损。','',
           '## 代码与复核','',
           '两种模拟入口都调用与研究账户相同的策略规则。默认模拟钱包、SQLite 文件和持久化风控目录分别隔离。用存档行情检查四个完整小时的 50 个合约，对比原生实时入口和完整历史公式的候选、排名、止损和仓位档位，另测过期数据、未收盘分钟、风控状态重启。测试不产生交易所真实订单。','',
           '原回踩 V2 与普通档保护版的实时对照使用独立的[前瞻模拟入口与验收方案](FORWARD.md)。以下命令用于单独启动历史研究中的两个候选。','',
           '```powershell',"$env:FREQTRADE__API_SERVER__JWT_SECRET_KEY = [guid]::NewGuid().ToString('N')",
           'py -3.12 -m freqtrade trade -c config.pullback-floor.paper.json',
           '# 强档延长版使用独立的模拟配置','py -3.12 -m freqtrade trade -c config.pullback-long.paper.json','```','',
           '研究复跑使用桌面工程现有的公开行情归档与上一轮的冻结币池。先运行 `prepare_inputs.py` 和 `synchronized_wallet.py prepare`。原版使用 `replay_long.py`，强档延长版使用 `replay_refinement.py`，附加样本及普通档保护版使用 `comparison_wallet.py`。运行 `report_data.py` 和 `publish_report.py` 可重新核对账本及生成本报告。','',
           '[逐笔成交及资金费](results/ledgers/individual_trades.csv) · [逐月收益](results/ledgers/monthly.csv) · [逐小时权益](results/ledgers/hourly_equity.parquet) · [各场景账本校验](results/three_rule_checks.json) · [预留期前冻结记录](nominee.json) · [第二次确认计划](comparison_seal.json) · [Freqtrade 成交假设](https://www.freqtrade.io/en/stable/backtesting/#assumptions-made-by-backtesting)','']
    (HERE/'README.md').write_text('\n'.join(rows),encoding='utf-8')


if __name__=='__main__':
    summary,curves=gather()
    draw(curves)
    build_report(summary)
    print('Exported',sum(map(len,summary.values())),'verified wallets')
