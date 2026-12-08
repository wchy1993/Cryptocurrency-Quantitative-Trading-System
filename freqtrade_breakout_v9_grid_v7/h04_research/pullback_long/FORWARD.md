# 回踩做多前瞻验证

原回踩 V2 作对照，普通档保护版作候选。冻结的交易规则来自提交 `138db05`。保护版只在普通档盈利达到初始风险的 0.75 倍后，依据完整的分钟收盘价提前上移止损。两版的入场、强档退出和仓位预算相同。

## 为什么值得观察

2024-01-01 至 2026-11-30 的严格回放要求原名单 50 币全部就绪。首次满足条件是 2025-05-30 12:00 UTC，此前两个账户均持有现金。实际可交易的历史约 18 个月。原版和保护版各从 3,000 USDT 起步，压力口径计入单边 0.13% 成本和历史资金费。

| 严格回放 | 原回踩 V2 | 普通档保护 |
|---|---:|---:|
| 累计净收益率 | +89.23% | +82.64% |
| 扣费后胜率 | 53.57% | 58.82% |
| 分钟权益最大回撤 | 8.33% | 8.56% |
| 平仓笔数 | 84 | 85 |
| 每笔平均净盈利 | 31.87 U | 29.17 U |

按合约、开仓时刻配对的 84 笔，开仓价也全部相同。保护版有 24 笔提前退出，以相同开仓名义金额比较净收益，13 笔改善、11 笔变差，其中 4 笔由亏转盈。另外 40 个合约上，两版分别亏损 10.22% 和 10.19%。这批历史已经参与过策略比较，正式验收使用规则冻结以后新产生的行情。[历史对照与口径](README.md) · [逐笔账本](results/ledgers/individual_trades.csv)

## 下载与安装

在 Windows PowerShell 中运行以下命令。已检出本分支时，直接进入 `freqtrade_breakout_v9_grid_v7` 目录执行创建虚拟环境的步骤。首次安装需要 Python 3.12。[模拟运行依赖](requirements-paper.txt)

```powershell
git clone --single-branch --branch codex/pullback-forward-verification https://github.com/wchy1993/Cryptocurrency-Quantitative-Trading-System.git H04-Pullback-Forward
cd H04-Pullback-Forward/freqtrade_breakout_v9_grid_v7
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r h04_research/pullback_long/requirements-paper.txt
```

历史结果可以直接打开，重新跑完整历史回测还需要补齐研究行情归档。实时模拟从仓库内的 50 币初始化行情启动，并从交易所更新已收盘行情。Windows 启动器通过系统 DNS 解析交易所域名。

| 查找内容 | 仓库位置 |
|---|---|
| 普通档保护的触发条件及止损价 | [规则](../../user_data/strategies/pullback_refinement.py) · [保护价计算](../../user_data/strategies/pullback_policy.py) |
| 小时信号、下单时效、仓位和成交量约束 | [单策略执行](../../user_data/strategies/pullback_solo_runtime.py) · [继承的冻结风控](../../user_data/strategies/h04_priority_four/legacy/) |
| 两个模拟账户及小时信号记录 | [原版 V2 配置](../../config.pullback-v2-control.paper.json) · [普通档保护版配置](../../config.pullback-floor-forward.paper.json) · [记录入口](../../user_data/strategies/H04PullbackForward.py) |
| 已完成的单策略回测 | [回测报告](README.md) · [逐笔成交](results/ledgers/individual_trades.csv) · [逐月收益](results/ledgers/monthly.csv) · [逐小时权益](results/ledgers/hourly_equity.parquet) |

## 启动两个独立模拟账户

在项目目录用两个终端分别启动 `v2` 和 `floor`。同一台机器能减少网络和时钟差异。启动器会检查 Freqtrade 最终读取的交易设置。每个账户的交易库、状态、策略日志和终端日志分别保存。启动器在当前进程内忽略个人 `FREQTRADE__` 环境覆盖，固定使用模拟模式，关闭 API 服务，并为配置校验生成一次性随机值。

先检查配置，再单次联通交易所核对同一决策小时的候选与分数。`snapshot` 使用临时账户，退出时正式模拟账本仍为空或保持原有记录。

```powershell
.\.venv\Scripts\python.exe h04_research/pullback_long/forward_paper.py check
.\.venv\Scripts\python.exe h04_research/pullback_long/forward_paper.py snapshot
```

开始正式观测时，第一个终端运行

```powershell
.\.venv\Scripts\python.exe h04_research/pullback_long/forward_paper.py v2
```

第二个终端在同一项目目录运行

```powershell
.\.venv\Scripts\python.exe h04_research/pullback_long/forward_paper.py floor
```

预先选定一个未来的 UTC 整点，在前一小时的中段启动两个空账户。保存提交号、启动时间及初始余额，确认两版都已预热。若起点前已有模拟成交，该轮用于联调，正式观测另用空账户。每个完整行情批次会在各自的 `evidence/live_adapter_events.jsonl` 记录 `pullback_forward_hour`，包括决策小时、实际发布时间、就绪合约数和候选分数。重启时保留原数据库和风控状态。按日历小时核对两路日志，连同无候选小时、迟到、漏报、运行中断和单边成交一起留档。

| 文件 | 原回踩 V2 | 普通档保护 |
|---|---|---|
| 交易库 | `trades-h04-pullback-v2-control-paper.sqlite` | `trades-h04-pullback-normal-floor-forward-paper.sqlite` |
| 状态根目录 | `user_data/strategy_state/pullback_v2_control/paper/` | `user_data/strategy_state/pullback_floor_forward/paper/` |
| 进程日志 | `user_data/logs/pullback-forward-v2.log` | `user_data/logs/pullback-forward-floor.log` |

## 拟定的验收条件

1. **前 90 天核对运行。** 按 UTC 决策小时检查 50 币数据、信号一致性、90 秒入场窗口、成交数量和止损状态恢复。逐笔区分信号不同、盘口价格不同，以及早退后释放仓位造成的独有交易。保存盘口观测、模拟成交和资金费记录，用统一价格序列重建含持仓浮盈亏的分钟权益。日志有缺口时标明实际覆盖率。无法核对成交、持仓或权益的期间使该轮盈利结论待定。
2. **冻结收益验收日。** 建议起点后第 18 个月统一评估，两版至少有 50 笔共同入场、20 笔共同入场后因止损规则产生不同退出。历史密度约每月 1.3 笔不同退出。前三个月的胜率只作运行观察。中途调整阈值、币池或风控的版本另登记，重新积累前瞻样本。
3. **先比完整账户，再查逐笔。** 两版各从 3,000 U 起算，所有持仓按相同市价估值，计入手续费、资金费和滑点。候选需要同时取得较高净收益和较高净交易胜率，分钟最大回撤不超过原版。用相同月份的账户对数收益之差衡量相对增长，按连续 3 个月的区块配对重采样 6,000 次，报告 95% 区间。区间下限需高于零。另按开仓风险或名义金额归一化配对交易，列出大赢家缩短的成本、额外交易以及不同币种的贡献。
4. **检查成本与组合。** 对两版同样追加每边 5 个基点摩擦，并另测入场晚一分钟。组合对照采用拟用于实盘的另外三条策略、同一钱包、同一优先级、槽位、资金分配和风险上限，只替换回踩模块。比较组合净收益和分钟回撤，并查明哪些交易因抢占或释放资金发生变化。若成本压力、组合对照或剔除最大贡献币后令收益优势消失，保留原版。
5. **通过后验证交易所执行。** 在交易所测试环境核对下单、成交、止损新单获确认、断线重连和恢复持仓。小额实盘前单独确定单笔风险及可承受总亏损，逐笔核对真实成交滑点、资金费和止损回执。遇到保护单缺失、账实仓位有差异时暂停新开仓，优先恢复已有仓位保护。真实回执和风险表现达到预先约定的范围后再考虑扩大仓位。[Freqtrade 模拟撮合说明](https://www.freqtrade.io/en/stable/configuration/#considerations-for-dry-run) · [交易所止损](https://www.freqtrade.io/en/stable/stoploss/#stoploss_on_exchange-and-stoploss_on_exchange_limit_ratio)

币池、时间窗和样本门槛都在正式起点前确定。样本不足或优势不明时，沿用原版。本次两个 Freqtrade 原生模拟入口已用公开行情核验 2026-12-08 08:00 UTC 的决策批次，两边均有 50 个合约就绪，信号都是 0。该次短测使用临时账户，未产生模拟成交或实盘订单。
