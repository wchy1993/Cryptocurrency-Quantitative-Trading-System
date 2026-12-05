"""Write the Chinese comparison from fully reconciled native backtests and membership files."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
import numpy as np
import pandas as pd

from evaluate_turnover import GROUPS, PRIMARY, VARIANTS, evaluate
from turnover_inputs import HERE, OUT, PARENT, ROOT, SIZES, digest, read_json

PROJECT = PARENT.parent.parent
REPORT = PROJECT.parent / '空头质量轮动成交额优化.md'
LOCAL = HERE.relative_to(REPORT.parent).as_posix()
GATES = {'positive_returns': '每池净收益为正', 'positive_stress': '每池压力收益为正',
         'enough_trades': '每池至少 15 笔', 'better_worst_edge': '最差币池的压力收益改善',
         'no_higher_worst_drawdown': '最深回撤持平或降低'}


def pct(x):
    return f'{x:+.2f}%'


def risk(x):
    return f'{x:+.3f}R'


def link(label, path):
    return f'[{label}]({Path(path).relative_to(REPORT.parent).as_posix()})'


def plot(results):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ('Microsoft YaHei', 'Noto Sans CJK SC', 'PingFang SC') if f in fonts), None)
    if font:
        plt.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'axes.unicode_minus': False})
    fig, axes = plt.subplots(1, 2, sharey=True, layout='constrained', figsize=(10.4, 4.2))
    identical = all(np.isclose(results[g][str(n)]['anchor_rebound']['test']['mean_stress5_R'],
                               results[g][str(n)]['persistent_liquidity']['test']['mean_stress5_R'], atol=1e-12)
                    for g in GROUPS for n in SIZES)
    series = [('original', '原版', '#485669'), ('anchor_rebound', '固定参照版', '#00796d')]
    if identical:
        series[-1] = ('anchor_rebound', '两种候选（结果相同）', '#00796d')
    else:
        series.append(('persistent_liquidity', '量能过滤版', '#bb5d22'))
    offsets = np.linspace(-.18, .18, len(series))
    height = .29 if identical else .16
    rows = np.arange(len(SIZES))
    for axis, (g, title) in zip(axes, GROUPS.items()):
        for shift, (v, name, color) in zip(offsets, series):
            values = [results[g][str(n)][v]['test']['mean_stress5_R'] for n in SIZES]
            axis.barh(rows + shift, values, height=height, label=name if font else v, color=color)
        axis.set_title(title if font else g)
        axis.axvline(0, color='#262d35', linewidth=.9)
        axis.grid(axis='x', alpha=.18)
        axis.spines[['top', 'right', 'left']].set_visible(False)
        axis.set_axisbelow(True)
        axis.tick_params(axis='y', length=0)
        axis.axhline(2.5, ls='--', lw=.6, color='#829099')
    axes[0].set_yticks(rows, labels=(['前 30', '前 40', '全部 50', '扩展 60'] if font else ['30', '40', '50', '60*']))
    axes[0].invert_yaxis()
    limits = [a.get_xlim() for a in axes]
    for a in axes:
        a.set_xlim(min(x[0] for x in limits), max(x[1] for x in limits))
    fig.suptitle('最后一年每笔净收益（R）· 每次成交额外扣 5 个基点' if font else 'Last 12 months: stressed R per trade')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=3, frameon=False)
    fig.savefig(OUT / 'reserve_holdout.png', dpi=150)
    plt.close(fig)


def table(results, period):
    lines = ['| 名单方式 | 可交易币 | 原版净收益 | 固定参照版净收益 | 量能过滤版净收益 |',
             '| --- | --- | ---: | ---: | ---: |']
    for n in SIZES:
        for g, title in GROUPS.items():
            s = results[g][str(n)]
            values = ' | '.join(pct(s[v][period]['return_pct']) for v in VARIANTS)
            lines.append(f"| {title} | {n if n < 60 else '扩展 60'} | {values} |")
    return lines


def write_report(summary):
    results, screens = summary['results'], summary['screens']
    verified = read_json(OUT / 'verification.json')
    daily = read_json(OUT / 'reserve_daily_membership.json')
    rank_exports = {item['file']: item['sha256'] for item in daily['files_by_size'].values()}
    for filename, expected in rank_exports.items():
        source, published = ROOT / filename, OUT / filename
        if digest(source) != expected:
            raise ValueError(f'Daily rank export changed at {source}')
        if not published.is_file() or digest(published) != expected:
            published.write_bytes(source.read_bytes())
    fixed = read_json(OUT / 'reserve_fixed_membership.json')
    when = pd.Timestamp(fixed['retrieved']).tz_convert('Asia/Tokyo').strftime('%Y-%m-%d %H:%M:%S')
    both = [VARIANTS[v] for v in VARIANTS if v != 'original' and
            all(screens[g]['original_reserve'][v]['passed'] for g in GROUPS)]
    decision = ('、'.join(both) + '在两种取榜方式的原备选 30、40、50 币对照中通过了全部门槛。'
                if both else '两种候选都没有在两种取榜方式、三个原备选币池上全部通过验证，保留发布版基线。')
    def old(g, n, period):
        return results[g][str(n)]['original'][period]
    snapshot = old('reserve_fixed', 30, 'test')
    rotating = old('reserve_daily', 30, 'test')
    extra = read_json(PARENT / 'protocol.json')['extra_symbols']
    lines = ['# 空头质量轮动按备选币成交额重排', '', '**' + decision + '**', '',
        f"在原备选 50 个永续合约中按成交额取前 30 个，固定一次名单的原版账户最后一年收益 {pct(snapshot['return_pct'])}，逐日重排名单为 {pct(rotating['return_pct'])}。完整 50 币固定名单的同期收益为 {pct(old('reserve_fixed',50,'test')['return_pct'])}。换池会改变交易机会，也会改变同一币在原版中的相对名次、入场资格和仓位。", '',
        '回测从 2023-12-01 到 2026-11-30，按 UTC 计。每组独立使用 3,000 USDT、一个做空仓位、收盘小时信号和实际 1 分钟行情撮合，逐单核算双边各 0.08% 的手续费及历史资金费。三年连续运行，最后一年按该账户 2025-12-01 至期末的权益变化计算。回撤用逐小时持仓估值，可能低于分钟内的最大跌幅。', '',
        '## 币池怎样生成', '',
        f'- **固定榜单。** 取日本时间 {when} 的过去 24 小时 USDT 成交额，将原备选 50 个合约重新排序，截取前 30、前 40 或全部 50 个。榜单采集日已晚于回测期，只能用来观察拿这份名单回看三年的表现。用户当时取榜的时间未知。'
        + link('固定名单及排序', OUT / 'reserve_fixed_membership.json') + ' · [币安 24 小时成交额定义](https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/24hr-Ticker-Price-Change-Statistics)',
        '- **逐日重排。** 每日 00:00 UTC 用前一完整 UTC 日的 USDT 成交额选币，排名持有一天。正在持有的合约掉出榜单后继续按原规则平仓。只纳入当时已有完整行情的备选合约。原 50 币名单在 2026 年发布，回溯使用该备选集仍带有幸存者偏差。'
        + link('原 50 币逐日排名明细', OUT / daily['files_by_size']['50']['file']) + ' · '
        + link('各档名单统计', OUT / 'reserve_daily_membership.json') + ' · [币安公开历史数据说明](https://github.com/binance/binance-public-data)',
        '- **扩展 60。** 在 50 个原备选上加入旧研究记载的 ' + '、'.join(extra) + '。这十个合约是本次扩展对照的假设，用户当时新增的名单未知。' + link('扩展 60 币逐日排名明细', OUT / daily['files_by_size']['60']['file']), '',
        f"逐日 30 币平均每天换入 {daily['stats']['30']['mean_members_replaced_per_day']:.2f} 个，40 币为 {daily['stats']['40']['mean_members_replaced_per_day']:.2f} 个。40 币池有 {daily['stats']['40']['days_with_fewer_than_n']} 天凑不满 40 个，实际最少 {daily['stats']['40']['min_members']} 个。缺额保留为空。", '',
        '## 对比的两个改动', '',
        '1. **固定参照版**用原备选 50 币在当时可观察到的行情计算市场广度、做空动量排名门槛和仓位权重。只交易实际入选的币。BTC 与 ETH 同时收在各自 21 小时指数均线上方时跳过新空单。该规则用前 24 个月在原顺序 30、40、50 币中选定。'
        + link('规则选择记录', PARENT / 'results' / 'selection.json'),
        '2. **量能过滤版**在固定参照版上增加一条入场条件。上一完整日的成交额若超过此前七个完整日中位数的三倍，就跳过新空单。该倍数在读取成交额重排的收益前固定。两版都沿用原版止损、止盈、费用和同一时刻最多一笔空单的限制。'
        + link('成交额验证约定', HERE / 'reserve_protocol.json'), '',
        '两个改动都是可以逐笔复算的交易规则。本次质量轮动实验没有训练神经网络。最后一年用来比较已经固定的规则，原版 50 币的历史表现已在早先研究中查看过。', '',
        '## 三年净收益', '', *table(results, 'full'), '',
        ('在以上两种重建中，原版 30 币和 40 币的三年累计收益均为正。要逐笔对上用户当时观察到的两组亏损，还需要当时保存的白名单或取榜时点及回测区间。'
         if all(old(g, n, 'full')['return_pct'] > 0 for g in GROUPS for n in (30, 40)) else ''), '',
        f"固定完整 50 币的原版三年收益为 {pct(old('reserve_fixed', 50, 'full')['return_pct'])}，加入旧研究的十币后为 {pct(old('reserve_fixed', 60, 'full')['return_pct'])}。最后一年两者分别为 {pct(old('reserve_fixed', 50, 'test')['return_pct'])} 和 {pct(old('reserve_fixed', 60, 'test')['return_pct'])}。", '',
        '## 最后一年净收益', '', *table(results, 'test'), '',
        '## 胜率、回撤和费用压力', '',
        '下表每格依次为**原版 / 固定参照版 / 量能过滤版**。1R 是实际开仓数量对应的初始止损风险，含止损往返手续费。压力收益在实际成交路径上对每次入场、出场再扣成交额的 0.05%，按每笔初始风险等权平均。胜率与 R 统计该区间内开仓并平仓的交易。账户净收益按实际仓位和含跨期持仓的权益计算。', '',
        '| 名单方式 | 可交易币 | 最后一年胜率 | 小时最大回撤 | 压力净 R/笔 | 平仓笔数 |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for n in SIZES:
        for g, label in GROUPS.items():
            records = [results[g][str(n)][v]['test'] for v in VARIANTS]
            cells = [' / '.join(fmt(s[k]) for s in records) for k, fmt in (
                ('hit_pct', lambda x: f'{x:.1f}%'), ('max_hourly_dd_pct', lambda x: f'{x:.2f}%'),
                ('mean_stress5_R', risk), ('trades', str))]
            lines.append('| ' + ' | '.join([label, str(n) if n != 60 else '扩展 60', *cells]) + ' |')
    fixed30 = results['reserve_fixed']['30']
    daily30 = results['reserve_daily']['30']
    def cost_return(group, variant):
        return pct(group[variant]['test_cash_cost_stress']['same_fills_return_pct'])
    lines += ['', '按原有开平仓时刻和数量，对最后一年每次实际成交加收 0.05% 后，固定 30 币的账户收益变为原版 '
        + cost_return(fixed30, 'original') + '、固定参照版 ' + cost_return(fixed30, 'anchor_rebound')
        + '。逐日 30 币则为原版 ' + cost_return(daily30, 'original') + '、固定参照版 ' + cost_return(daily30, 'anchor_rebound')
        + '。这项费用压力测试使用原验证期初权益，维持原成交数量。', '',
        f'![最后一年各币池的每笔压力收益]({LOCAL}/results/reserve_holdout.png)', '',
        '## 收益为什么会随缩池改变', '',
        '下面从原版 50 币在最后一年的真实回测成交出发，检查开仓当时哪些币会落在较小币池之外，并比较两次独立回测中实际相同的开仓时刻和合约。表中 R 是原版 50 币账户那些已成交交易的净收益之和。', '',
        '| 名单方式 | 缩至 | 原 50 币中开仓时不在小池的笔数 | 这些交易合计 | 两账户共同开仓 | 只在小池开仓 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for g, title in GROUPS.items():
        for n in (30, 40):
            a = summary['baseline_50_vs_smaller_test'][g][str(n)]
            lines.append(f"| {title} | {n} | {a['base50_excluded_entries']} / {a['base50_trades']} | {a['base50_excluded_R']:+.2f}R | {a['shared_entries']} | {a['only_smaller_pool']} |")
    decomposition = summary['baseline_50_vs_smaller_test']['reserve_fixed']['30']
    excluded = decomposition['excluded_base50_net_R_by_pair']
    profitable = [f"{pair.split('/')[0]} {value:+.2f}R" for pair, value in excluded.items() if value > 0]
    examples = '固定 30 币排除的交易中，在原 50 币账户内净盈利最高的合约为 ' + '、'.join(profitable[:3]) + '。' if profitable else ''
    allowed_R = decomposition['base50_net_R'] - decomposition['base50_excluded_R']
    lines += ['', f"原 50 币账户的 {decomposition['base50_trades']} 笔合计 {decomposition['base50_net_R']:+.2f}R。按固定前 30 币剔除榜外成交后，原账本中留下的部分合计 {allowed_R:+.2f}R。此处按历史成交归因，缩池重跑的结果还会受新增成交影响。" + examples, '',
        f"固定前 30 币的原版最后一年盈利交易占 {snapshot['hit_pct']:.1f}%，平均盈利 {risk(snapshot['mean_win_R'])}，平均亏损 {risk(snapshot['mean_loss_R'])}，合计每笔 {risk(snapshot['mean_R'])}。缩池既可能去掉原本盈利的币，也会因相对排名、市场广度和一仓竞争产生新成交。", '',
        '## 稳定性门槛', '',
        '对每种取榜方式，预先要求各池最后一年净收益及单边再扣 5 个基点的每笔期望均为正，各有至少 15 笔，最差币池的压力收益高于原版，同时所有池中最深的回撤持平或下降。以下筛选只使用原备选的 30、40、50 币。扩展 60 的对应验算也记录在汇总文件。', '',
        '| 名单方式 | 版本 | 最低账户收益 | 最低压力净 R/笔 | 最深回撤 | 通过情况 |',
        '| --- | --- | ---: | ---: | ---: | --- |']
    intervals = []
    for g, title in GROUPS.items():
        screen = screens[g]['original_reserve']
        for v, name in VARIANTS.items():
            s = screen[v]
            status = '比较基线' if v == 'original' else ('全部通过' if s['passed'] else
                     '未通过（' + '、'.join(GATES[k] for k, passed in s['criteria'].items() if not passed) + '）')
            lines.append(f"| {title} | {name} | {pct(s['worst_return_pct'])} | {risk(s['worst_stress5_R'])} | {s['worst_drawdown_pct']:.2f}% | {status} |")
            if v != 'original':
                a, b = s['paired_worst_edge_delta_ci95']
                intervals.append(f'{title}的{name} [{a:+.3f}, {b:+.3f}]R')
    lines += ['', '将最后一年相邻三个月作为一块，所有币池共享同一次月份抽样，重复 20,000 次。候选相对于原版的最差币池压力收益差的描述性 95% 区间分别为' + '，'.join(intervals) + '。12 个月及重叠币池提供的独立信息有限。', '']
    differences = summary['turnover_veto_test_entry_changes']
    same = [f'{label} {n}' for g, label in GROUPS.items() for n in SIZES
            if not (differences[g][str(n)]['only_reference'] or differences[g][str(n)]['only_filtered'])]
    lines += ['固定参照版与量能过滤版的最后一年成交按开仓时间、币种配对。' +
              ('完全相同的组为' + '、'.join(same) + '。' if same else '每组至少有一笔入场不同。') +
              link('逐组开仓变化和分半年结果', OUT / 'summary.json'), '', '## 数据与复核', '']
    parity = next(x for x in verified['full_pool_parity'] if x['size'] == 50 and x['variant'] == 'original')
    participation = [results[g][str(n)][v]['volume'] for g in GROUPS for n in SIZES for v in VARIANTS]
    maximum_30_40 = max(results[g][str(n)][v]['volume']['above100'] for g in GROUPS for n in (30, 40) for v in VARIANTS)
    original60 = results['reserve_fixed']['60']['original']['volume']
    candidate50 = results['reserve_fixed']['50']['anchor_rebound']['volume']
    lines += [f"逐日重排使用 {daily['source_archives']:,} 份月度日 K 线归档的实际 USDT 成交额。独立程序逐日重算 {sum(x['days'] for x in verified['all_prior_utc_rankings'].values()):,} 个日期与规模组合，对照全部 24 份成交账本哈希，并在两个时间点截断输入验证成交额过滤。固定 50 币原版的 {parity['matched']} 笔逐笔核对了币种、时间、价格、数量、资金费和净盈亏。"
        + f"另从 {len(verified['minute_volume_spot_checks'])} 个合约日期分别逐分钟加总 1,440 根 K 线的成交额，与选币所用的日成交额一致。" + link('复核记录', OUT / 'verification.json'), '',
        f"24 个模拟账户中，各组发生的成交量超过该合约当分钟市场总成交量 10% 的分钟数为 {min(p['above10'] for p in participation)} 到 {max(p['above10'] for p in participation)}。30 和 40 币各组中，超过整分钟市场总量的分钟数最高为 {maximum_30_40}。固定 50 币参照版有 {candidate50['above100']} 个这样的分钟，扩展 60 币原版有 {original60['above100']} 个，后者最高达到当分钟总量的 {original60['max_pct']:.1f}%。历史分钟成交量不足以支持这些模拟成交按相同数量和价格执行。", '',
        '在桌面研究副本的 freqtrade_breakout_v9_grid_v7 目录、准备好三年基线数据后，可用以下命令重放。若从新的代码副本开始，先运行下方第一条生成用于逐笔复核的原版和固定参照账户。已有完整桌面数据时会校验并复用对应账本。', '',
        '```powershell', 'py -3.12 -X utf8 h04_research/rotation_pools/run_study.py --jobs 2',
        'py -3.12 -X utf8 h04_research/rotation_pools/turnover/closed_volume_schedule.py',
        'py -3.12 -X utf8 h04_research/rotation_pools/turnover/run_volume_checks.py reserve_fixed reserve_daily --jobs 2',
        'py -3.12 -X utf8 h04_research/rotation_pools/turnover/verify_turnover.py',
        'py -3.12 -X utf8 h04_research/rotation_pools/turnover/report_turnover.py', '```', '',
        link('按每日成交额选币的回测策略', HERE / 'TurnoverRotationResearch.py') + ' · ' +
        link('量能过滤规则', HERE / 'LiquidityTurnoverRotationResearch.py') + ' · ' +
        link('原名单顺序的补充实验', PROJECT.parent / '空头质量轮动跨币池优化.md')]
    REPORT.write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    data = evaluate()
    plot(data['results'])
    write_report(data)
    print(REPORT)
