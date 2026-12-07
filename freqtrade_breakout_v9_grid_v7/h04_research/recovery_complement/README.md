# H04 第四策略补位研究

[35 个月对照报告](results/对照报告.md) · [账户与逐笔流水](results/wallets) · [逐月和风险指标](results/comparison.json)

研究覆盖 2024 年 1 月至 2026 年 11 月。主表对比各自从 3,000 USDT 开始、同一时刻最多开一仓的 Freqtrade 账户。交易使用冻结的原 50 币名单、实际分钟行情、资金费率和原版风险预算。当前适配器从本机历史数据读取行情。接入实盘需要验证实时标记价、可成交报价以及第四仓与前三仓的共同资金调度。

## 信号与账户

| 模块 | 作用 |
| --- | --- |
| [RecoveryOnly.py](RecoveryOnly.py) | 单独运行原版 Recovery，保留原始入场、仓位和离场参数 |
| [BasisOnly.py](BasisOnly.py) | 从已收盘的小时合约价格与标记价格寻找有流动性的短期偏离 |
| [DualOnly.py](DualOnly.py) | 同一仓位优先选择原 Recovery，然后才选择小时标记价回归 |
| [ProtectedContinuation.py](ProtectedContinuation.py) | 用已收盘的分钟价格锁盈并跟踪剩余趋势 |
| [PrimaryThree.py](PrimaryThree.py)、[quiet.py](quiet.py) | 生成另外三策略的独立成交时钟，按当时可知的信息判断空闲 |
| [results_audit.py](results_audit.py) | 核对账本哈希、费用、资金费、持仓重叠与分钟回撤 |

## 复算

在本研究仓库的 `freqtrade_breakout_v9_grid_v7` 目录中运行。脚本复用本仓库 `h04_research/short_v4` 的原生钱包与撮合引擎。需要已准备好的 `research/h04_deep` 原行情、合约快照和分钟缓存。早期对照另用 `standalone_short/early`。下载的 15 分钟标记价可以用 `mark_data.py` 从 Binance 补建。结果目录中的 CSV 和 Parquet 可直接检查。

```powershell
$study = 'h04_research/recovery_complement'
py -3.12 "$study/wallet.py" old 0
py -3.12 "$study/wallet.py" old 5
py -3.12 "$study/wallet.py" old 5 --end 2026-01-01
py -3.12 "$study/make_clock.py"
py -3.12 "$study/wallet.py" old 5 --quiet
py -3.12 "$study/basis_wallet.py" 5
py -3.12 "$study/basis_wallet.py" 5 --quiet
py -3.12 "$study/dual_wallet.py" 5 --end 2026-01-01
py -3.12 "$study/dual_wallet.py" 5
py -3.12 "$study/dual_wallet.py" 5 --quiet
py -3.12 "$study/entry_idle_wallet.py" dual
py -3.12 "$study/supplement_latency.py" dual
py -3.12 "$study/results_audit.py"
py -3.12 "$study/report.py"
```

每个账户的运行回执保留了成交哈希和本机计算缓存位置。`make_clock.py` 可以从附带的 `wallets/primary_shadow/trades.parquet` 验证并重建时钟。若要从行情重跑主策略，可在独立结果目录先执行 `wallet.py primary 5`，再比较成交哈希。严格补位在主策略重新开仓后退出；只限制入场的版本用 `entry_idle_wallet.py` 复算，允许一段时间的共同持仓。报告中的回撤按分钟收盘权益衡量。
