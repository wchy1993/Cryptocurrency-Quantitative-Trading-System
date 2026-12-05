# H04 四策略 · 半仓补单版

这是 3,000 USDT 独立空头账户三年做到 9,428.65 USDT、平仓 469 笔的冻结版本。组合回测由 H04、回踩 V2、Recovery 和这个空头组件共用一个钱包。每次轮动先检查原质量信号。若全池没有质量信号，过去七天的滚动日成交额中位数达到 2,000 万 USDT 的合约才可使用 V2 模型补单。补单的目标名义金额为原 V2 的一半，两种信号共用一个空头仓位。

组合入口使用 Freqtrade 的历史回测模式。历史换仓和分钟适配器沿用三年重建回测，部署实盘还需前向成交验证。发布基于 H04 GUI 分支的 `a42ce282`。

## 三年回测

三个组合各自从 3,000 USDT 开始，在固定 50 个合约上连续复投。样本从 2023-12-01 至 2026-12-01，按 UTC 计时，右端不含。下表给出半仓组合的结果。

| 成交口径 | 期末权益 | 累计净收益率 | 小时最大回撤 | 分钟收盘最大回撤 | 胜率 | 平仓笔数 |
|---|---:|---:|---:|---:|---:|---:|
| 单边 0.08% | 2,888,007.41 U | +96,166.91% | 30.49% | 31.27% | 59.88% | 2,273 |
| 单边 0.13%，每个合约最多参与当分钟成交量的 5% | 109,906.65 U | +3,563.56% | 26.47% | 29.80% | 57.92% | 1,704 |

原口径有 839 个合约分钟的模拟成交量超过该分钟整个市场的成交量。加上成交限制后，半仓组合的三年期末权益仍居首，V2 的回撤最低，原质量轮动组合的最后一年收益最高。[完整三方对照](results/REPORT.md) · [三年净值曲线](results/four_portfolios.png)

每个账户目录都有逐笔平仓及其成交订单 `trades.parquet`、逐小时净值 `hourly_equity.parquet` 和含年度、月度及回撤指标的 `metrics.json`。[原口径的三个账户](results/original) · [限量口径的三个账户](results/limited) · [六组结果索引](results/comparison.json)

## 策略与风控源码

| 用途 | 入口 |
|---|---|
| 四策略组合、空头信号优先级、半仓规模 | [组合类](h04_research/short_v4/HalfModelPortfolio.py) · [信号路由及订单回调](h04_research/short_v4/QualityModelSlot.py) · [半仓规则](h04_research/short_v4/HalfModelRotation.py) |
| V2 信号、止损、止盈、模型权重与选用规则 | [V2 策略](user_data/strategies/WeaknessRetestShort.py) · [训练后权重](user_data/strategies/weakness_short_model.json) · [冻结规则](user_data/strategies/weakness_short_v2_rule.json) · [训练源码](h04_research/short_v2/train.py) |
| H04 优先级、结构突破、共用钱包及历史换仓 | [组合调度](user_data/strategies/h04_priority_four/composition.py) · [结构突破](user_data/strategies/h04_priority_four/continuation) · [历史适配器](h04_research/replay.py) |
| 质量轮动、回踩、Recovery、杠杆与仓位上限、清算距离、止损同步、数量精度 | [完整基础策略与风控模块](user_data/strategies/h04_priority_four/legacy) · [冻结经济参数](user_data/strategies/h04_priority_four/legacy/frozen_parameters.json) · [下单规模规则](user_data/strategies/h04_priority_four/legacy/execution_sizing_policy.json) |
| 撮合成本、分钟成交量限制、延后平仓与跳空 | [容量撮合](h04_research/short_v3/execution.py) · [组合限量撮合](h04_research/short_v4/shared_stress.py) · [分钟回撤重算](h04_research/short_v4/portfolio_minute.py) |
| 固定币池、钱包和研究参数 | [完整回测配置](config/backtest.json) · [模型及风控冻结记录](h04_research/short_v4/results/final.json) |

## 校验发布结果

在本目录运行。第一条仅使用 Python 标准库，第二条安装回测环境，第三条从六套交易流水和小时净值重新核对期末权益、三年收益、最大回撤、胜率、笔数及最后一年收益。

```powershell
py -3.12 verify.py
py -3.12 -m pip install -r requirements.txt
py -3.12 verify.py --ledgers
```

## 重新撮合

行情输入包含 250 个合约行情、标记价与资金费文件，以及 50 个结构特征文件，共约 2.51 GiB。将 `--market-store` 指向三年研究缓存的 `research/h04_deep` 目录，其中应有 `data/futures/`、`features/` 和 `shared_inputs.json`。迁移缓存时可使用随包的同名清单。入口逐一检查行情摘要，使用随包的交易所合约快照。[输入文件及 SHA-256](inputs/shared_inputs.json) · [合约快照](inputs/binance_contracts.json)

```powershell
$marketStore = 'D:\market\h04_deep'
py -3.12 replay_portfolio.py --execution original --market-store $marketStore
py -3.12 replay_portfolio.py --execution limited --market-store $marketStore
```

每次从空仓重新撮合，输出写入单独的 `local_runs/` 子目录。完整三年回放还会将新生成的逐笔账本和小时净值与发布文件逐项对照。短期诊断可加 `--end 2023-12-15`，该日零点为不含的终点。
