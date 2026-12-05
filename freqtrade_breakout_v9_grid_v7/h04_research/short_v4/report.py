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

NAMES={'quality':'原质量轮动','v2':'V2','v3':'V3','v4':'本轮候选'}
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
    from matplotlib.ticker import PercentFormatter
    fig,(top,bottom)=plt.subplots(2,1,figsize=(10.4,6.6),sharex=True,gridspec_kw={'height_ratios':[2.2,1]})
    colors=['#2e5d72','#b48219','#81868c','#9b3430']
    for (v,label),color in zip([('quality','Quality rotation'),('v2','V2'),('v3','V3'),('v4','New short')],colors):
        info=panel['fixed50'][v]['0']
        folder=PROJECT/info['directory']
        path=folder/'hourly_equity.parquet'
        if path.exists():eq=pd.read_parquet(path).iloc[:,0]
        else:
            cfg=read_json(folder/'config.json')
            a,b=map(utc,PLAN['primary'])
            eq,_=hourly_equity(pd.read_parquet(folder/'trades.parquet'),a,b,3000.,Path(cfg['datadir'])/'futures')
        top.plot(eq.resample('D').last(),lw=1.65 if v=='v4' else 1.1,color=color,label=label)
        bottom.plot((eq/eq.cummax()-1).resample('D').min(),lw=1,color=color)
    top.set_title('Short strategies on the original 50 contracts',loc='left',fontsize=15)
    top.set_ylabel('Account equity (USDT)')
    bottom.set_ylabel('Drawdown')
    bottom.yaxis.set_major_formatter(PercentFormatter(1,0))
    for ax in (top,bottom):
        ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
        ax.axvline(utc(PLAN['cut']),lw=1,color='#505050',ls=':')
    top.legend(ncol=4,loc='upper left',frameon=False)
    fig.tight_layout();fig.savefig(RESULTS/'equity.png',dpi=160);plt.close(fig)


def trades_html(raw):
    t=pd.read_parquet(PROJECT/raw['directory']/'trades.parquet').sort_values('open_date')
    table=pd.DataFrame({'开仓（东京时间）':t.open_date.dt.tz_convert('Asia/Tokyo').dt.strftime('%Y-%m-%d %H:%M'),
            '平仓（东京时间）':t.close_date.dt.tz_convert('Asia/Tokyo').dt.strftime('%Y-%m-%d %H:%M'),'合约':t.pair,
            '来源':np.where(t.enter_tag.str.startswith('cs1|'),'V2 模型','质量轮动'),'开仓价':t.open_rate,'平仓价':t.close_rate,
            '数量':t.amount,'资金费 (U)':t.funding_fees.round(4),'净盈亏 (U)':t.profit_abs.round(4),'退出原因':t.exit_reason})
    body='<!doctype html><html lang="zh-Hans"><meta charset="utf-8"><title>三年独立空头逐笔</title><style>body{font:14px system-ui;margin:2rem}table{border-collapse:collapse}td,th{padding:.4rem .6rem;border-bottom:1px solid #ddd;text-align:right}thead{position:sticky;top:0;background:white}</style><h1>三年独立空头逐笔</h1><p>3,000 USDT 起始，发布固定 50 个合约，单边手续费 0.08%。按开仓时间排序，盈亏含双边手续费及资金费。</p>'+table.to_html(index=False,border=0)+'</html>'
    (RESULTS/'trades.html').write_text(body,encoding='utf-8')


def run():
    n=read_json(FINAL)['name']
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
    orig=read_json(RESEARCH/'short_v2_portfolio/results/comparison.json')
    shared={}
    for v,k,c in [('quality','original','original'),('v2','replacement','v2')]:
        q=orig[k]
        shared[v]=dict(full=q['full'],capacity=dict(highest_nonzero_pct=orig['capacity'][c]['max_pct'],above100=orig['capacity'][c]['above_100pct']))
    candidate=selected('four',0)
    shared['v4']=dict(full=candidate['full'],capacity=candidate['capacity'])
    stress={v:read_json(RESULTS/'shared'/(k+'_5bp.json')) for v,k in [('quality','quality'),('v4',n)]}
    gates=gate_table(panel,shared)
    paired={p:{v:uncertainty(panel[p]['v4']['0'],panel[p][v]['0']) for v in ('quality','v2')} for p in LABELS}
    full=selected('fixed50',0)
    main=panel['fixed50']
    audit=dict(causal=read_json(RESULTS/'causal_check.json'),minute=read_json(RESULTS/'minute_risk.json'),
               ticks=read_json(RESULTS/'tick_check.json')['stats']['v4'])
    stability={v:consistency(main[v]['0']) for v in NAMES}
    result=dict(nominee=n,panels=panel,gates=gates,shared=shared,shared_stress=stress,paired=paired,audit=audit,consistency=stability,
                all_historical_pass=all(gates.values()),prospective_live_fills=0)
    save_json(RESULTS/'comparison.json',result)
    chart(panel);trades_html(full)
    desc='原质量信号优先。在全币池没有原质量信号的小时，只允许过去七天内的滚动日成交额代理值中位数达到 2,000 万 USDT 的冻结 V2 模型使用空仓。两类信号共用一个空头仓位，分别沿用自己的止损和止盈。' if n in (POLICY,HALF) else '保留原质量轮动的风险和仓位管理，使用开发期选出的入场检查间隔及 5 分钟浮盈保护规则。'
    if n==HALF:desc+=' 模型补充单的目标名义金额是原 V2 的一半，质量轮动单使用原风险预算。'
    lines=['# 做空策略替代检验','','研究期为 2023-12-01 至 2026-12-01（UTC，不含终点）。单策略独立账户从 3,000 USDT 开始，逐笔按真实合约分钟线执行，含双边手续费及历史资金费。', '',desc,'',
           '通过历史验收。仍需要真实前向观测才能判断实盘成交。' if all(gates.values()) else '候选未通过全部替代条件。原实盘配置保留。','','## 主币池的三年结果','',
           '| 策略 | 期末权益 (U) | 净收益 | 胜率 | 小时回撤 | 最近一年收益 | 最近一年回撤 | 笔数 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for v,label in NAMES.items():
        f=main[v]['0']['full'];l=main[v]['0']['last_year']
        lines.append(f"| {label} | {f['end_equity']:,.2f} | {f['return_pct']:+.2f}% | {f['win_rate_pct']:.2f}% | {f['hourly_drawdown_pct']:.2f}% | {l['return_pct']:+.2f}% | {l['hourly_drawdown_pct']:.2f}% | {f['trades']} |")
    lines+=['','![三年净值和回撤](equity.png)','','[查看每一笔成交（东京时间）](trades.html)','','## 换池和成本','','动态池每日在原备选名单内，按前一个 UTC 日的实际报价币成交额重排。旧外部 A/B 到 2026-08-01，共 32 个月。新外部 C/D 与前期研究币池互斥，均满三年。','',
            '| 币池 | 质量轮动 | V2 | 候选 | 质量轮动加成本限量 | V2 加成本限量 | 候选加成本限量 |','|---|---:|---:|---:|---:|---:|---:|']
    for p,label in LABELS.items():
        values=[f"{panel[p][v][b]['full']['return_pct']:+.2f}%" if b in panel[p][v] else '—' for b in ('0','5') for v in ('quality','v2','v4')]
        lines.append('| '+' | '.join([label,*values])+' |')
    lines+=['','基础单边费用为 0.08%。压力账户把单边总成本设为 0.13% 或 0.18%，开仓前以已经发生的分钟量限制下单数量，同一合约在实际成交分钟内累计不得超过该分钟成交量的 5%。未成交的入场会放弃，出场可能顺延。','',
            '## 完整四策略钱包','','| 做空组件 | 原口径组合收益 | 原口径组合回撤 | 超过整分钟市场量的成交分钟 | 0.13% 限量后组合收益 | 0.13% 限量后回撤 |','|---|---:|---:|---:|---:|---:|']
    for v in ('quality','v2','v4'):
        z=shared[v];st=stress.get(v,{}).get('full',{})
        s=[f"{st[k]:.2f}%" if k in st else '—' for k in ('return_pct','hourly_drawdown_pct')]
        lines.append(f"| {NAMES[v]} | {z['full']['return_pct']:+,.2f}% | {z['full']['hourly_drawdown_pct']:.2f}% | {z['capacity']['above100']} | {s[0]} | {s[1]} |")
    lines+=['','## 持续性','','| 策略 | 盈利月 / 36 | 最差月 | 最差滚动 12 个月 | 最长连亏 | 前三大盈利币占总净利润 |','|---|---:|---:|---:|---:|---:|']
    for v,z in stability.items():
        lines.append(f"| {NAMES[v]} | {z['positive_months']} | {z['worst_month_pct']:.2f}% | {z['worst_rolling_year_pct']:.2f}% | {z['largest_loss_streak']} | {z['top_three_pct_of_net']:.1f}% |")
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
    lines+=['','[完整指标、月度收益及冻结验收](comparison.json) · [最终冻结提交](final.json) · [分钟回撤](minute_risk.json) · [成交抽样](tick_check.json)',
            '','外部资料使用币安公布的合约历史档案和 Freqtrade 官方回测说明。[币安公开行情及校验文件](https://github.com/binance/binance-public-data) · [Freqtrade 撮合假设](https://www.freqtrade.io/en/stable/backtesting/#assumptions-made-by-backtesting)']
    (RESULTS/'报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Historical gates',sum(gates.values()),'/',len(gates),flush=True)


if __name__=='__main__':run()
