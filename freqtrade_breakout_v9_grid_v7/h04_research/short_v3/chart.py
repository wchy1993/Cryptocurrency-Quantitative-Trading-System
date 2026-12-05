"""Plot audited fixed-50 equity and drawdown before execution stress."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as md
import matplotlib.pyplot as plt
import pandas as pd

from paths_v3 import OUTPUT, PROJECT, read_json


LABELS={'quality':'质量轮动','v2':'V2','v3':'V3'}
COLORS={'quality':'#84704a','v2':'#177273','v3':'#a34157'}


def make():
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':10})
    fig,(equity,dd)=plt.subplots(2,1,figsize=(10.5,6.4),sharex=True,gridspec_kw=dict(height_ratios=[2.1,1]))
    fig.subplots_adjust(left=.10,bottom=.15,right=.96,top=.84,hspace=.20)
    for v,label in LABELS.items():
        r=read_json(OUTPUT/'cases'/f'{v}_fixed50_0bp.json')
        nav=pd.read_parquet(PROJECT/r['directory']/'hourly_equity.parquet').equity
        curve=nav.resample('D').last()
        drop=(100*(nav/nav.cummax()-1)).resample('D').min()
        equity.plot(curve.index,curve,color=COLORS[v],label=label,lw=1.75)
        dd.plot(drop.index,drop,color=COLORS[v],lw=1.1)
    equity.axhline(3000,color='#99a8ae',ls='--',lw=.75)
    equity.set_ylabel('账户权益（USDT）')
    dd.set_ylabel('回撤（%）')
    for ax in (equity,dd):
        ax.spines[['top','right','left']].set_visible(False)
        ax.spines['bottom'].set_color('#cbd4d5')
        ax.grid(axis='y',color='#e4e8e7',lw=.8)
        ax.margins(x=.005)
    equity.legend(loc='upper left',ncol=3,frameon=False)
    dd.xaxis.set_major_locator(md.MonthLocator(bymonth=[1,7]))
    dd.xaxis.set_major_formatter(md.DateFormatter('%Y-%m'))
    fig.text(.10,.94,'三种做空策略的账户权益与回撤',size=17,weight='bold',color='#182c35')
    fig.text(.10,.889,'固定 50 币  ·  各 3,000 USDT  ·  2023 年 12 月至 2026 年 11 月',size=10,color='#42575e')
    fig.text(.10,.055,'同口径的一分钟撮合，双边各收 0.08% 手续费并计资金费。上图为日末权益，下图为每日本金净值相对历史高点的最深小时回撤。',size=8,color='#42575e')
    fig.savefig(OUTPUT/'fixed50_equity.png',dpi=175,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    make()
