# H04 顺势优先四策略 GUI

本目录保存当前桌面 GUI 使用的完整 H04 版本：`H04PriorityFourLiveFreqtrade`，策略版本 `h04_priority_four_v1_20261114`。

组合为 **H04（原突破＋趋势延续）＋原回踩多头 V2＋空头质量轮动＋Recovery**。固定50币，全组合最多4仓；H04 两个入口共用1仓，回踩最多2仓，质量轮动和 Recovery 各最多1仓，仍受总4仓限制。数量上限保留10%余量，整个持仓不超过交易所一笔市价退出最大数量的90%。

这次发布整理目录、补齐依赖与测试，没有调整入场、风险、止损、加仓、退出或 GUI 累计盈利算法。旧 Grid 和 V6 不在当前组合中。

## 代码位置

| 路径 | 用途 |
|---|---|
| `gui_app/freqtrade_gui.py` | Tk 桌面界面、运行状态和交互 |
| `gui_app/gui_runtime.py` | 版本校验、配置生成、启动预检、进程锁和本地 API |
| `gui_app/live_statistics.py`、`readonly_sqlite.py` | 历史收益统计及只读账本访问 |
| `config.gui.json`、`gui_manifest.json` | 默认 DRY-RUN 配置与完整依赖校验清单 |
| `user_data/strategies/H04PriorityFourLiveFreqtrade.py` | 当前组合策略入口 |
| `user_data/strategies/h04_priority_four/adapter.py` | 实时行情、原生订单与组合执行适配 |
| `user_data/strategies/h04_priority_four/composition.py` | 四策略优先级、资金及仓位协调 |
| `user_data/strategies/h04_priority_four/continuation/` | H04 趋势延续、风险及订单恢复 |
| `user_data/strategies/h04_priority_four/legacy/` | 原突破、原 V2、轮动、Recovery 的冻结依赖 |
| `user_data/strategy_bootstrap/` | 启动必需的公开历史行情及校验清单 |
| `tests/` | 原生生命周期、止损确认、数量/杠杆、GUI 与统计回归测试 |
| `docs/PACKAGE_PROVENANCE.json` | 与部署源文件对应的哈希和配置脱敏记录 |

根目录的 `freqtrade_gui.py`、`gui_runtime.py`、`live_statistics.py`、`readonly_sqlite.py`、`launch_gui.command` 为兼容入口，实际实现在 `gui_app/`。

## 安装与校验

在本目录操作。已验证的运行环境为 **Python 3.12.11、Freqtrade 2026.6**；桌面窗口需要 Tk。现有 GUI 使用固定运行时目录 `.runtime/conda`。可用本机已安装的 Conda 建立该目录：

```sh
conda create --prefix .runtime/conda python=3.12.11 pip tk
.runtime/conda/bin/python -m pip install -r requirements-dev.txt
.runtime/conda/bin/python tools/check_release.py
.runtime/conda/bin/python -m pytest tests -q
```

`tools/check_release.py` 不读取密钥、不连接交易所、不创建窗口或交易进程。`--sources-only` 可在运行时尚未安装时校验源码和初始化数据。缺失的历史数据不能通过重新生成哈希绕过；启动会验证每个文件。

初始化数据约233 MB，是50币完整因果指标前缀所需的公开 OHLCV，已随分支保存。它们不包含账户持仓、历史交易、API 密钥或运行中的风险状态。较新的已收盘行情在运行时补齐。

## 打开 GUI

```sh
./launch_gui.command
```

没有应用包时，启动脚本直接使用 `.runtime/conda/bin/python` 打开窗口。打开 GUI 默认显示 DRY-RUN，模拟本金200 U，不自动启动交易。

macOS 可用已安装的 Xcode Command Line Tools 构建本机应用包：

```sh
./gui_app/build_macos_app_launcher.sh
```

构建会生成 `V16 Breakout MTF Max2 Trader.app`；保留原文件名用于兼容旧入口，显示名称为 H04。应用二进制和整个 Python 运行环境不提交到 Git。

需要 LIVE 时，在本机将 `.env.example` 复制为 `.env` 并自行填写密钥。GUI 会为每次启动生成独立本地 API 凭据，并以 STOPPED 状态加载引擎，完成版本、账户和持仓预检后由用户在界面启动。不要同时启动另一份控制台管理同一个账户。

## 账本与运行状态

数据库名称沿用 `user_data/tradesv3.adaptive_priority_four_v1.live.sqlite` 和对应的 `dryrun.sqlite`；原组合状态继续使用 `user_data/strategy_state/priority_four_v1/`，H04 新订单恢复状态使用 `user_data/strategy_state/h04_priority_four_v1/`。

这些私人文件不随代码发布。克隆本分支不等于迁移现有实盘账户；已有持仓的实例需要保留其原数据库和状态，不能用空账本替换。当前运行中的源目录没有因这次代码整理被切换或重启。

## 验证与回测边界

`tests/h04/` 保留适配阶段的原生订单、部分成交、未知订单、止损 ACK、同币接管、30秒 H04 入场窗口、收盘行情和风险预算测试，使用受控交易所替身，不发送真实订单。`tests/test_live_statistics.py` 使用临时 SQLite 账本校验收益统计。

`frozen_backtest_reference.json` 用于固定经济参数和 GUI 版本校验，其研究路径只记录来源。这里没有打包历史研究引擎、回测结果和全部分钟数据，不能把该配置单独传给原生回测并称为完整历史复现。

配置中的认证字段已清空，并移除了本机绝对研究路径；相应的非经济配置校验哈希已更新。策略 Python 文件、参数和启动行情保持部署时内容。回归测试通过不等于实盘盈利保证。
