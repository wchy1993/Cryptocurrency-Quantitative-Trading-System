"""Reconcile every nomination gate, output the full comparison and the account timeline."""
import numpy as np
import pandas as pd
from locations import *
from entry_wallet import receipt
from union_wallet import POLICY
from risk_wallet import HALF,FINAL
from validation import selected
from summarize_v3 import uncertainty
from wallet_v3 import archived
from audit import hourly_equity,period_metrics
from inputs import PoolMinutes
from portfolio_minute import portfolio_minute_risk

NAMES={'quality':'原质量轮动','v2':'V2','v3':'V3','v4':'半仓补单版'}
LABELS={'fixed50':'发布固定 50','daily30':'每日成交额前 30','daily40':'每日成交额前 40','daily50':'每日成交额前 50','daily60':'每日成交额前 60','outside_a':'旧外部 A（20）','outside_b':'旧外部 B（20）','fresh_c':'新外部 C（20）','fresh_d':'新外部 D（19）'}


def compact(record):
    full=record['full']
    return dict(full=full,last_year=record.get('last',record['years'][-1]),years=record['years'],
                positive_months=sum(x['return_pct']>0 for x in record['months']),months=record['months'],
                capacity=record['capacity'],directory=record['directory'])


def get_receipt(p,v,b):
    if v=='v4':return selected(p,b)
    rec=read_json(receipt('evaluation',p,v,b))
    if digest(PROJECT/rec['directory']/'trades.parquet')!=rec['trades_sha256']:
        raise ValueError('Fresh control ledger changed')
    return rec


def daily_extra(pool,v):
    src=archived(pool,v)
    ledger=pd.read_parquet(src/'trades.parquet')
    cfg=read_json(src/'config.json')
    a,b=map(utc,PLAN['primary'])
    curve,_=hourly_equity(ledger,a,b,3000.,Path(cfg['datadir'])/'futures')
    def periods(freq):
        bounds=pd.date_range(a,b,freq=freq)
        return [period_metrics(ledger,curve,i,j) for i,j in zip(bounds,bounds[1:])]
    old=read_json(RESEARCH/'short_v2/results/comparison.json')['books']['main'][pool][v]
    return dict(full=period_metrics(ledger,curve,a,b),years=periods('12MS'),months=periods('MS'),capacity=old['capacity'],
                directory=src.relative_to(PROJECT).as_posix())


def consistency(record):
    ledger=pd.read_parquet(PROJECT/record['directory']/'trades.parquet').sort_values('close_date')
    data=ledger.groupby('pair').profit_abs.sum().sort_values(ascending=False)
    monthly=pd.Series([x['return_pct']/100 for x in record['months']])
    rolling=(1+monthly).rolling(12).apply(np.prod,raw=True)-1
    losses=ledger.profit_abs.le(0)
    streak=losses.groupby((~losses).cumsum()).sum()
    return dict(positive_months=int(monthly.gt(0).sum()),months=len(monthly),worst_month_pct=float(100*monthly.min()),
                worst_rolling_year_pct=float(100*rolling.min()),largest_loss_streak=int(streak.max()),
                top_asset=str(data.index[0]),top_pct_of_net=float(100*data.iloc[0]/data.sum()),
                top_three_pct_of_net=float(100*data.iloc[:3].sum()/data.sum()))


def gate_table(panel,portfolio):
    def full(pool,v,b,k):return panel[pool][v][str(b)]['full'][k]
    def last(v,k):return panel['fixed50'][v]['0']['last_year'][k]
    ret,dd='return_pct','hourly_drawdown_pct'
    items={}
    for v in ('quality','v2'):
        items['original50_return_vs_'+v]=full('fixed50','v4',0,ret)>full('fixed50',v,0,ret)
        items['original50_last_return_vs_'+v]=last('v4',ret)>last(v,ret)
    items['original50_drawdown_vs_v2']=full('fixed50','v4',0,dd)<=full('fixed50','v2',0,dd)
    items['last_drawdown_vs_quality']=last('v4',dd)<=last('quality',dd)
    for b in (5,10):
        items[f'original50_{8+b}bp']=full('fixed50','v4',b,ret)>max(0,*(full('fixed50',v,b,ret) for v in ('quality','v2')))
    for p in ('daily30','daily40','outside_a','outside_b','fresh_c','fresh_d'):
        items[p+'_above_quality']=full(p,'v4',0,ret)>full(p,'quality',0,ret)
        if 'side' in p or p.startswith('fresh'):items[p+'_13bp_profitable']=full(p,'v4',5,ret)>0
    items['four_return']=portfolio['v4']['full'][ret]>=portfolio['quality']['full'][ret]
    items['four_drawdown']=portfolio['v4']['full'][dd]<=portfolio['quality']['full'][dd]
    items['four_capacity_peak']=portfolio['v4']['capacity']['highest_nonzero_pct']<=portfolio['quality']['capacity']['highest_nonzero_pct']
    return items


def chart(panel):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib import font_manager
    from matplotlib.ticker import PercentFormatter
    chinese=any(f.name=='Microsoft YaHei' for f in font_manager.fontManager.ttflist)
    if chinese:plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
    fig,(top,bottom)=plt.subplots(2,1,figsize=(10.4,6.6),sharex=True,gridspec_kw={'height_ratios':[2.2,1]})
    curves=[('quality','原质量轮动' if chinese else 'Quality rotation','#2e5d72'),('v2','V2','#b48219'),
            ('v3','V3','#81868c'),('v4','半仓模型补单' if chinese else 'Half model','#9b3430'),
            ('edge','加过滤器' if chinese else 'With entry filter','#43764f')]
    for v,label,color in curves:
        info=read_json(RESULTS/'edge_comparison/fixed50_edge_gate_0bp.json') if v=='edge' else panel['fixed50'][v]['0']
        folder=PROJECT/info['directory']
        path=folder/'hourly_equity.parquet'
        if path.exists():eq=pd.read_parquet(path).iloc[:,0]
        else:
            cfg=read_json(folder/'config.json')
            a,b=map(utc,PLAN['primary'])
            eq,_=hourly_equity(pd.read_parquet(folder/'trades.parquet'),a,b,3000.,Path(cfg['datadir'])/'futures')
        top.plot(eq.resample('D').last(),lw=1.65 if v=='v4' else 1.1,color=color,label=label)
        bottom.plot((eq/eq.cummax()-1).resample('D').min(),lw=1,color=color)
    top.set_title('固定 50 币 · 三年独立做空账户' if chinese else 'Short strategies on the original 50 contracts',loc='left',fontsize=15)
    top.set_ylabel('账户净值（USDT）' if chinese else 'Equity (USDT)')
    bottom.set_ylabel('小时净值回撤' if chinese else 'Hourly drawdown')
    bottom.yaxis.set_major_formatter(PercentFormatter(1,0))
    begin,end=map(utc,PLAN['primary'])
    bottom.set_xticks(pd.date_range(begin,end,freq='6MS'))
    bottom.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    bottom.set_xlim(begin,end)
    for ax in (top,bottom):
        ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
        ax.axvline(utc(PLAN['cut']),lw=1,color='#505050',ls=':')
    top.legend(ncol=len(curves),loc='upper left',frameon=False)
    top.text(utc(PLAN['cut']),.035,' 最近一年' if chinese else ' Last year',transform=top.get_xaxis_transform(),fontsize=8,color='#555555')
    fig.tight_layout();fig.savefig(RESULTS/'equity.png',dpi=160);plt.close(fig)


def trades_html(raw):
    t=pd.read_parquet(PROJECT/raw['directory']/'trades.parquet').sort_values('open_date')
    table=pd.DataFrame({'开仓（东京时间）':t.open_date.dt.tz_convert('Asia/Tokyo').dt.strftime('%Y-%m-%d %H:%M'),
            '平仓（东京时间）':t.close_date.dt.tz_convert('Asia/Tokyo').dt.strftime('%Y-%m-%d %H:%M'),'合约':t.pair,
            '来源':np.where(t.enter_tag.str.startswith('cs1|'),'V2 模型','质量轮动'),'开仓价':t.open_rate,'平仓价':t.close_rate,
            '数量':t.amount,'资金费 (U)':t.funding_fees.round(4),'净盈亏 (U)':t.profit_abs.round(4),'退出原因':t.exit_reason})
    body='<!doctype html><html lang="zh-Hans"><meta charset="utf-8"><title>三年独立空头逐笔</title><style>body{font:14px system-ui;margin:2rem}table{border-collapse:collapse}td,th{padding:.4rem .6rem;border-bottom:1px solid #ddd;text-align:right}thead{position:sticky;top:0;background:white}</style><h1>三年独立空头逐笔</h1><p>3,000 USDT 起始，发布固定 50 个合约，单边手续费 0.08%。按开仓时间排序，盈亏含双边手续费及资金费。</p>'+table.to_html(index=False,border=0)+'</html>'
    (RESULTS/'trades.html').write_text(body,encoding='utf-8')


def standalone_panel():
    old=read_json(RESEARCH/'short_v3/results/comparison.json')['panels']
    panel={}
    for p in LABELS:
        panel[p]={}
        for v in ('quality','v2','v3','v4'):
            if v=='v3' and p not in old:continue
            panel[p][v]={}
            for b in ((0,5,10) if p=='fixed50' else (0,5)):
                if v=='v4' or p.startswith('fresh_'):record=get_receipt(p,v,b)
                elif p in old:record=old[p][v][str(b)]
                elif b==0:record=daily_extra(p,v)
                else:record=get_receipt(p,v,b)
                panel[p][v][str(b)]=compact(record)
    return panel


def portfolio_metrics_table(books):
    columns = []
    for version in ('quality', 'v2', 'v4'):
        full = books[version]['full']
        final_year = books[version]['years'][-1]
        columns.append([
            f"{full['end_equity']:,.2f}",
            f"{full['return_pct']:+,.2f}%",
            f"{full['hourly_drawdown_pct']:.2f}%",
            f"{full['win_rate_pct']:.2f}%",
            f"{full['trades']:,}",
            f"{final_year['return_pct']:+,.2f}%",
        ])
    labels = ('期末权益（USDT）', '三年累计净收益率', '最大回撤（小时净值）', '交易胜率', '平仓笔数', '最后一年净收益率')
    rows = ['| 指标 | 原四策略（质量轮动） | 四策略（做空 V2） | 四策略（半仓补单版） |',
            '|---|---:|---:|---:|']
    for row in zip(labels, *columns, strict=True):
        rows.append('| ' + ' | '.join(row) + ' |')
    return rows


def portfolio_chart(shared, stress):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    chinese = any(f.name == 'Microsoft YaHei' for f in font_manager.fontManager.ttflist)
    if chinese:
        plt.rcParams.update({'font.family': 'Microsoft YaHei', 'axes.unicode_minus': False})
    styles = [('quality', '原质量轮动' if chinese else 'Quality rotation', '#166078', '-'),
              ('v2', '做空 V2' if chinese else 'Short V2', '#aa7411', '--'),
              ('v4', '半仓补单' if chinese else 'Half-size model entries', '#902e50', '-')]
    titles = (('单边 0.08% · 原表成交口径', '单边 0.13% · 每分钟最多参与成交量的 5%') if chinese else
              ('0.08% per side · original execution', '0.13% per side · 5% per-minute participation cap'))
    start, end = map(utc, PLAN['primary'])
    cut = utc(PLAN['cut'])
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 6.6), sharex=True, layout='constrained')
    for ax, title, books in zip(axes, titles, (shared, stress), strict=True):
        for version, name, color, style in styles:
            book = books[version]
            hourly = pd.read_parquet(PROJECT / book['directory'] / 'hourly_equity.parquet')['equity']
            if not np.isclose(hourly.at[end], book['full']['end_equity'], rtol=1e-10):
                raise ValueError('Portfolio chart and summary disagree on final equity')
            daily = hourly.asfreq('D')
            ax.plot(daily.index, daily.values, color=color, ls=style, lw=1.6, label=name)
        ax.axvline(cut, color='#5e6268', ls=':', lw=1)
        ax.text(cut, .06, ' 最近一年' if chinese else ' Last year', transform=ax.get_xaxis_transform(),
                va='bottom', fontsize=9, color='#555555')
        ax.set(yscale='log', xlim=(start, end))
        lower, upper = ax.get_ylim()
        levels = [x for x in (1000, 3000, 10000, 30000, 100000, 300000, 1000000, 3000000) if lower <= x <= upper]
        ax.set_yticks(levels, [f'{x:,}' for x in levels])
        ax.set_ylabel('权益（USDT，对数轴）' if chinese else 'Equity (USDT, log)')
        ax.set_title(title, loc='left', fontsize=12)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.2)
    axes[0].legend(loc='upper left', frameon=False, ncol=3, fontsize=9)
    axes[-1].set_xticks(pd.date_range(start, end, freq='6MS'))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    axes[-1].set_xlabel('UTC')
    fig.savefig(RESULTS / 'four_portfolios.png', dpi=160)
    plt.close(fig)


def run():
    n=read_json(FINAL)['name']
    panel=standalone_panel()
    orig=read_json(RESEARCH/'short_v2_portfolio/results/comparison.json')
    shared={}
    for v,k,c in [('quality','original','original'),('v2','replacement','v2')]:
        q=orig[k]
        shared[v]=dict(full=q['full'],years=q['annual'],directory=Path(q['ledger']).parent.as_posix(),
                       capacity=dict(highest_nonzero_pct=orig['capacity'][c]['max_pct'],above100=orig['capacity'][c]['above_100pct']))
    candidate=selected('four',0)
    shared['v4']=dict(full=candidate['full'],years=candidate['years'],directory=candidate['directory'],capacity=candidate['capacity'])
    stress={v:read_json(RESULTS/'shared'/(k+'_5bp.json')) for v,k in [('quality','quality'),('v2','v2'),('v4',n)]}
    gates=gate_table(panel,shared)
    paired={p:{v:uncertainty(panel[p]['v4']['0'],panel[p][v]['0']) for v in ('quality','v2')} for p in LABELS}
    full=selected('fixed50',0)
    main=panel['fixed50']
    if any(x['engine'][k]!=stress['quality']['engine'][k] for x in stress.values() for k in ('shared','account')):
        raise ValueError('A full portfolio used different liquidity matching or accounting code')
    accounts=[]
    for wallet in stress.values():
        cfg=read_json(PROJECT/wallet['directory']/'config.json')
        accounts.append({k:v for k,v in cfg.items() if k not in ('research_output','research_rotation_audit_path','strategy','strategy_path')})
        if (wallet['full']['initial_equity']!=3000. or wallet['extra_bps']!=5 or
                wallet['capacity']['zero_volume'] or wallet['capacity']['highest_nonzero_pct']>5.000001):
            raise ValueError('A whole-wallet stress missed its matching or capital requirement')
    if any(a!=accounts[0] for a in accounts[1:]):raise ValueError('The shared wallet configuration differs across policies')
    audit=dict(causal=read_json(RESULTS/'causal_check.json'),minute=read_json(RESULTS/'minute_risk.json'),
               orders=read_json(RESULTS/'order_check.json'),ticks=read_json(RESULTS/'tick_check.json')['stats']['v4'])
    prior_ticks=read_json(RESEARCH/'short_v3/results/tick_check.json')['stats']
    audit['baseline_tick_completions']={v:prior_ticks[v]['latency']['5']['complete'] for v in ('quality','v2')}
    stability={v:consistency(main[v]['0']) for v in NAMES}
    shock=read_json(RESULTS/'shock'/(n+'.json'))
    edge=read_json(RESULTS/'edge_decision.json')
    forward=read_json(RESULTS/'public_forward.json') if (RESULTS/'public_forward.json').exists() else {}
    forward_date=utc(read_json(HERE/'forward_plan.json')['first_snapshot_exclusive']).strftime('%Y%m%dT%H%MZ')
    paper_file=RESULTS/'forward_accounts'/(forward_date+'.json')
    paper=read_json(paper_file) if paper_file.exists() else {}
    tape = PoolMinutes()
    minute_risk = {name: {v: portfolio_minute_risk(book, tape) for v, book in books.items()}
                   for name, books in [('original', shared), ('limited', stress)]}
    result=dict(nominee=n,panels=panel,gates=gates,shared=shared,shared_stress=stress,paired=paired,audit=audit,consistency=stability,
                portfolio_minute_risk=minute_risk,all_historical_pass=all(gates.values()),prospective_live_fills=0,
                public_forward=forward,forward_wallet=paper,shock=shock,edge_followup=edge)
    result['shared_stress_comparison']=dict(
        return_difference_pp=stress['v4']['full']['return_pct']-stress['quality']['full']['return_pct'],
        drawdown_difference_pp=stress['v4']['full']['hourly_drawdown_pct']-stress['quality']['full']['hourly_drawdown_pct'])
    save_json(RESULTS/'comparison.json',result)
    chart(panel);trades_html(full)
    portfolio_chart(shared, stress)
    desc='原质量信号优先。在全币池没有原质量信号的小时，只允许过去七天内的滚动日成交额代理值中位数达到 2,000 万 USDT 的冻结 V2 模型使用空仓。两类信号共用一个空头仓位，分别沿用自己的止损和止盈。' if n in (POLICY,HALF) else '保留原质量轮动的风险和仓位管理，使用开发期选出的入场检查间隔及 5 分钟浮盈保护规则。'
    if n==HALF:desc+='模型补充单的目标名义金额是原 V2 的一半，质量轮动单使用原风险预算。'
    lines=['# 做空策略替代检验','','研究期为 2023-12-01 至 2026-12-01（UTC，不含终点）。单策略独立账户从 3,000 USDT 开始，使用真实合约 1 分钟 K 线模拟撮合，计入双边手续费及历史资金费。', '',desc,'',
           '通过历史验收。仍需要真实前向观测才能判断实盘成交。' if all(gates.values()) else '候选未通过全部替代条件。原实盘配置保留。','','## 主币池的三年结果','',
           '| 策略 | 期末权益 (U) | 净收益 | 胜率 | 小时回撤 | 最近一年收益 | 最近一年回撤 | 笔数 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for v,label in NAMES.items():
        f=main[v]['0']['full'];l=main[v]['0']['last_year']
        lines.append(f"| {label} | {f['end_equity']:,.2f} | {f['return_pct']:+.2f}% | {f['win_rate_pct']:.2f}% | {f['hourly_drawdown_pct']:.2f}% | {l['return_pct']:+.2f}% | {l['hourly_drawdown_pct']:.2f}% | {f['trades']} |")
    lines+=['','![三年净值和回撤](equity.png)','','[查看每一笔成交（东京时间）](trades.html)','','## 换池和成本','','每天使用前一个 UTC 日的实际 USDT 成交额，在原 50 个备选币内取前 30、40 或 50。60 币对照使用历史研究中明确增补 10 币后的备选名单。旧外部 A/B 到 2026-08-01，共 32 个月。新外部 C/D 与前期研究币池互斥，均满三年。','',
            '| 币池 | 质量轮动 | V2 | 候选 | 质量轮动加成本限量 | V2 加成本限量 | 候选加成本限量 |','|---|---:|---:|---:|---:|---:|---:|']
    for p,label in LABELS.items():
        values=[f"{panel[p][v][b]['full']['return_pct']:+.2f}%" if b in panel[p][v] else '—' for b in ('0','5') for v in ('quality','v2','v4')]
        lines.append('| '+' | '.join([label,*values])+' |')
    for pool in ('fresh_c','fresh_d'):
        proof=selected(pool,5)
        if 'short_contribution' in proof:
            branch=proof['short_contribution']
            lines+=['',f"{LABELS[pool]} 在成本及容量受限后，质量轮动来源 {branch['quality']['trades']} 笔合计 {branch['quality']['pnl']:+.2f} U，模型来源 {branch['model']['trades']} 笔合计 {branch['model']['pnl']:+.2f} U。"]
    lines+=['','基础单边费用为 0.08%。压力账户把单边总成本设为 0.13% 或 0.18%，开仓前以已经发生的分钟量限制下单数量，同一合约在实际成交分钟内累计不得超过该分钟成交量的 5%。未成交的入场会放弃，出场可能顺延。回放使用固定的合约规则快照。历史上的每一次最小下单量、价格精度和账户费率变更没有逐日还原。','',
            '## 完整四策略钱包','',
            '三个组合均使用发布名单中的 50 个合约。每个组合内的四个策略共用 3,000 USDT 初始资金，最多同时持有四笔仓位。每小时判断入场，用 1 分钟行情回放成交，计入历史资金费。最大回撤按持仓逐小时估值。最后一年从 2025-12-01 00:00 UTC 当时的组合净值起算。','',
            '### 原表口径 · 单边手续费 0.08%','']
    lines.extend(portfolio_metrics_table(shared))
    counts=[str(shared[v]['capacity']['above100']) for v in ('quality','v2','v4')]
    lines+=['',f'按合约逐分钟核对，质量轮动、V2 和半仓补单组合各有 {"、".join(counts)} 个合约分钟的模拟成交量超过当分钟整个市场的成交量。这些成交无法按原假设执行。','',
            '### 单边成本 0.13% · 每个合约每分钟最多参与 5% 成交量','']
    lines.extend(portfolio_metrics_table(stress))
    lines += ['', '逐分钟按合约收盘价重估所有持仓，计入每次成交的手续费。持仓期间按历史资金费率和标记价格估算每次结算额，平仓时按原生成交账本对齐尾差。','',
              '| 分钟收盘最大回撤 | 原四策略（质量轮动） | 四策略（做空 V2） | 四策略（半仓补单版） |',
              '|---|---:|---:|---:|']
    for name, label in [('original', '原表口径'), ('limited', '单边 0.13% 并限量')]:
        cells = [f"{minute_risk[name][v]['drawdown_pct']:.2f}%" for v in ('quality', 'v2', 'v4')]
        lines.append('| ' + ' | '.join([label, *cells]) + ' |')
    monthly = pd.DataFrame({v: {m['start']: m['return_pct'] for m in book['months']} for v, book in stress.items()})
    if len(monthly) != 36 or monthly.isna().any().any():
        raise ValueError('Portfolio monthly returns do not cover the same three years')
    positive = monthly.gt(0).sum()
    lines += ['', f"36 个月中，质量轮动组合有 {positive['quality']} 个盈利月，V2 有 {positive['v2']} 个，半仓补单版有 {positive['v4']} 个。逐月比较收益，半仓补单版有 {(monthly.v4 > monthly.quality).sum()} 个月超过质量轮动，有 {(monthly.v4 > monthly.v2).sum()} 个月超过 V2。",
              '', '![三个四策略组合的三年净值，以每日 UTC 零点权益和对数纵轴绘制](four_portfolios.png)']
    lines+=['','在单边 0.13% 的完整组合中，四个策略共用保证金和成交量。更换空头组件会改变其他策略后来可以使用的权益和持仓机会。下表按回测成交归因，H04 的突破和结构信号分两行列出。','',
            '| 组件 | 原组合笔数 | 原组合净盈亏（U） | V2 组合笔数 | V2 组合净盈亏（U） | 半仓补单组合笔数 | 半仓补单组合净盈亏（U） |','|---|---:|---:|---:|---:|---:|---:|']
    sleeve_names={'H04 breakout':'H04 突破','H04 structural':'H04 结构','Pullback V2':'回踩 V2','Recovery':'恢复策略','Short rotation':'做空组件'}
    for key,label in sleeve_names.items():
        q=stress['quality']['sleeves'][key];v=stress['v2']['sleeves'][key];c=stress['v4']['sleeves'][key]
        lines.append(f"| {label} | {q['trades']} | {q['pnl']:+,.2f} | {v['trades']} | {v['pnl']:+,.2f} | {c['trades']} | {c['pnl']:+,.2f} |")
    limited = stress['v4']
    ledger = pd.read_parquet(PROJECT / limited['directory'] / 'trades.parquet', columns=['pair', 'is_short', 'profit_abs'])
    largest = ledger.nlargest(2, 'profit_abs')
    leaders = [f"{t.pair.split('/')[0]}{'空单' if t.is_short else '多单'}（{t.profit_abs:+,.2f} U）" for t in largest.itertuples()]
    share = 100 * largest.profit_abs.sum() / ledger.profit_abs.sum()
    lines += ['', f"限量后，半仓补单组合中盈利最大的两笔是{'和'.join(leaders)}，合计占该组合三年净利润的 {share:.2f}%。"]
    for v,rec in stress.items():
        if not np.isclose(sum(r['pnl'] for r in rec['sleeves'].values()),rec['full']['end_equity']-3000.,atol=.02):
            raise ValueError('Shared trade attribution differs from the wallet')
    lines+=['','| 限量后的完整组合 | 未成交而放弃的入场 | 因容量顺延的出场 | 最长顺延（分钟） |','|---|---:|---:|---:|']
    for v,rec in stress.items():
        events=rec['extra_events']
        lines.append(f"| {NAMES[v]} | {events.get('unfilled_entries_expired',0)} | {events.get('deferred_exit_orders',0)} | {rec['max_delay']} |")
    lines+=['','## 持续性','','| 策略 | 盈利月 / 36 | 最差月 | 最差滚动 12 个月 | 最长连亏 | 前三大盈利币占总净利润 |','|---|---:|---:|---:|---:|---:|']
    for v,z in stability.items():
        lines.append(f"| {NAMES[v]} | {z['positive_months']} | {z['worst_month_pct']:.2f}% | {z['worst_rolling_year_pct']:.2f}% | {z['largest_loss_streak']} | {z['top_three_pct_of_net']:.1f}% |")
    counts={v:main[v]['5']['positive_months'] for v in ('quality','v2','v4')}
    lines+=['',f"固定 50 加至单边 0.13% 并限量后，原质量轮动有 {counts['quality']}/36 个盈利月，V2 有 {counts['v2']}/36 个，半仓补单版有 {counts['v4']}/36 个。"]
    lines+=['','## 不确定性与成交验证','',
            f"固定 50 对质量轮动的年化相对增幅为 {paired['fixed50']['quality']['relative_annual_pct']:+.2f}%。按配对的三个月滚动区块重抽 20,000 次，描述性 95% 区间为 {paired['fixed50']['quality']['low']:+.2f}% 至 {paired['fixed50']['quality']['high']:+.2f}%。同一市场日期和轮动持仓相互关联，且已经做过多轮研究。该区间没有校正所有择优偏差。",
            '',f"按真实分钟收盘及资金费结算重建的固定 50 最大回撤为 {audit['minute']['dd_pct']:.2f}%。抽查 {audit['ticks']['legs']} 次开仓或平仓，触发后延迟 5 秒，在后续 30 秒内最多参与同向成交量的 5%，可足额成交 {audit['ticks']['latency']['5']['complete']} 次。实际队列、网络延迟、部分成交和市场冲击仍可能改变结果。",
            '','本次比较了 18 个退出规则、9 个入场时点与排名组合，以及一个质量轮动和现有 V2 网络共用仓位的方案。开发期发现模型增加回撤后，只增测一个固定的模型减半仓位。最终评选要求两种开发币池的净收益均超过两条基线，再比较相对原质量轮动的回撤。模型权重沿用已经训练好的 V2。2025-12 之后的原池及旧外部池在以前的研究中已看过。新 C/D 仅用于一次冻结后的评估，与原池仍共享市场周期，候选合约受现有可交易名单的幸存者偏差影响。','',
            '## 验收记录','','| 条件 | 通过 |','|---|---|']
    translations={'original50_return_vs_quality':'固定 50 三年净收益超过质量轮动','original50_return_vs_v2':'固定 50 三年净收益超过 V2','original50_last_return_vs_quality':'固定 50 最近一年净收益超过质量轮动','original50_last_return_vs_v2':'固定 50 最近一年净收益超过 V2','original50_drawdown_vs_v2':'三年回撤不高于 V2','last_drawdown_vs_quality':'最近一年回撤不高于质量轮动','four_return':'四策略原口径净收益至少持平','four_drawdown':'四策略原口径回撤不高于原版','four_capacity_peak':'四策略最高分钟参与率不高于原版'}
    for key,ok in gates.items():
        label=translations.get(key,key)
        for p in LABELS:
            if key==p+'_above_quality':label=LABELS[p]+'基础收益超过质量轮动'
            if key==p+'_13bp_profitable':label=LABELS[p]+'加成本限量后盈利'
        if key.startswith('original50_') and key.endswith('bp'):label='固定 50 在单边 '+key.split('_')[1]+' 及限量下盈利并超过两基线'
        lines.append(f"| {label} | {'是' if ok else '否'} |")
    fill=audit['ticks']['latency']['5']
    lines+=['',f"逐笔成交抽样使用每个策略各自的 72 次进场或出场。延迟 5 秒后，同一方法可在 30 秒内足额成交的数量分别为原质量轮动 {prior_ticks['quality']['latency']['5']['complete']}、V2 {prior_ticks['v2']['latency']['5']['complete']}、半仓补单版 {fill['complete']}。对半仓补单版能足额成交的样本，按市场逐笔成交量估算的成交均价相对回测触发价的不利偏差第 95 百分位为 {fill['p95']:.2f} 个基点。"]
    lines+=['','## 十二月急跌','',
        f"另用与 V2、V3 相同的公开行情快照，自东京时间 2026-12-01 00:00 至 12-05 21:53，从空仓 3,000 U 开始。冻结候选成交 {len(shock['trades'])} 笔，期末 {shock['equity']:,.2f} U。",'']
    for t in shock['trades']:
        op=pd.Timestamp(t['opened']).tz_convert('Asia/Tokyo')
        en=pd.Timestamp(t['closed']).tz_convert('Asia/Tokyo') if t['closed'] else None
        lines.append(f"- {t['pair']}，{op:%m-%d %H:%M} 做空 {t['qty']:g}，成交价 {t['entry']:g}。{en:%m-%d %H:%M} 以 {t['close_or_mark']:g} 平仓，净赚 {t['net']:.2f} U。" if en is not None else f"- {t['pair']} 自 {op:%m-%d %H:%M} 持有，截止时未平仓。")
    worst=next(x for x in shock['events'] if x['event']=='worst_60min')
    lines+=['',f"BTC 最急一小时 {worst['btc_pct']:.2f}%，该小时账户变化 {worst['account_pnl']:+.2f} U，覆盖持仓数 {len(worst['positions'])}。",'','## 独立的第二轮模型','',
        f"第二轮用 2020-12 至 2022-11 的 {edge['validation']['fit']} 笔已结算交易训练一个岭回归入场过滤器，输入为成交额、波动、相对强弱等 7 项。模型完整留出随后一年的 {edge['validation']['validation']} 笔历史，训练及阈值均未使用 C/D。",
        '','| 开发池，单边 0.13% 且限量 | 二次模型净收益 | 要超过的两基线最高收益 | 回撤 | 预设回撤上限 |','|---|---:|---:|---:|---:|']
    for p,x in edge['pools'].items():
        lines.append(f"| {LABELS[p]} | {x['full']['return_pct']:+.2f}% | {x['minimum_return']:+.2f}% | {x['full']['hourly_drawdown_pct']:.2f}% | {x['maximum_drawdown']:.2f}% |")
    lines+=['','第二轮模型通过开发验收。' if edge['passed'] else '第二轮模型未通过开发验收，完整三年及新币池 E/F 按冻结参数另做补充对照。底层 V2 网络在 2023 年已训练和校准，早期的过滤器验证只对过滤器本身留出。','',
            '[第二轮三年对照和两个独立币池](第二轮三年对照.md)','',
            '[完整指标、月度收益及冻结验收](comparison.json) · [最终冻结提交](final.json) · [分钟回撤](minute_risk.json) · [成交抽样](tick_check.json)',
            '','外部资料使用币安公布的合约历史档案和 Freqtrade 官方回测说明。[币安公开行情及校验文件](https://github.com/binance/binance-public-data) · [Freqtrade 撮合假设](https://www.freqtrade.io/en/stable/backtesting/#assumptions-made-by-backtesting)']
    if forward:
        t=pd.Timestamp(forward['decision']).tz_convert('Asia/Tokyo')
        lines+=['','## 前向信号记录','',
                f"东京时间 {t:%Y-%m-%d %H:%M} 收到 {forward['pairs']} 个已收盘合约数据，从整点到算完信号用时 {forward['signals_ready_seconds']:.2f} 秒。质量信号 {len(forward['quality_offers'])} 个，模型信号 {len(forward['model_offers'])} 个。只观察公开数据，本次没有实盘或模拟成交样本。[带时间戳的记录](public_forward.json)"]
    if paper:
        lines+=['','另外从这个整点以三个独立空仓钱包开始，用随后第一个已登记的 15 分钟行情重放，各账户单边成本均为 0.13%，同时受 5% 成交量约束。结果属于冻结后的行情重放。','',
                '| 做空策略 | 成交数 | 截止时持仓 | 权益（U） |','|---|---:|---:|---:|']
        for key,label in [('quality','原质量轮动'),('v2','V2'),(n,'半仓补单版')]:
            pf=paper['accounts'][key]
            lines.append(f"| {label} | {len(pf['trades'])} | {pf['open_positions']} | {pf['equity']:,.2f} |")
        lines+=['',f'[前向钱包记录](forward_accounts/{forward_date}.json)']
    lines+=['','## 在桌面研究副本中复核','',
            '从仓库的 freqtrade_breakout_v9_grid_v7 目录执行。脚本校验策略、权重及逐笔成交文件的摘要，复用已完成的本地行情和回测。','',
            '```powershell','py -3.12 -X utf8 h04_research/short_v4/run_validation.py --jobs 2',
            'py -3.12 -X utf8 h04_research/short_v4/risk_wallet.py evaluation four half_model 0',
            'py -3.12 -X utf8 h04_research/short_v4/shared_final.py',
            'py -3.12 -X utf8 h04_research/short_v4/shared_stress.py v2',
            'py -3.12 -X utf8 h04_research/short_v4/edge_comparison.py all --jobs 2',
            'py -3.12 -X utf8 h04_research/short_v4/forward_wallet.py --end 2026-12-05T15:15:00Z',
            'py -3.12 -X utf8 h04_research/short_v4/report.py',
            'py -3.12 -X utf8 h04_research/short_v4/edge_report.py','```','',
            '前向账户可把 --end 设为更晚的、已经结束的 UTC 分钟。三个账户每次从同一冻结起点独立重放，使用只读公共行情，并按截止时间分别保存账本。']
    (RESULTS/'报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Historical gates',sum(gates.values()),'/',len(gates),flush=True)


if __name__=='__main__':run()
