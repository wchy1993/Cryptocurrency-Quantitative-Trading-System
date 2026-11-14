# GUI 源码

这个目录集中保存交易控制台的实现和 macOS 启动器源码：

- `freqtrade_gui.py`：Tk 窗口和交互逻辑。
- `gui_runtime.py`：启动前校验、API、进程锁及运行时工具。
- `live_statistics.py`：只读汇总历次实盘账本的 GUI 统计。
- `launch_gui.command`：Finder 双击启动入口。
- `macos_app_launcher.m`、`build_macos_app_launcher.sh`：macOS 应用启动器源码与构建脚本。

项目根目录的同名 Python 文件、`launch_gui.command` 和 `tools/` 中的启动器构建文件是指向这里的兼容链接，原有命令和测试路径可以继续使用。应用包 `V16 Breakout MTF Max2 Trader.app`、交易配置 `config.gui.json` 和冻结清单 `gui_manifest.json` 留在项目根目录，因为启动器及实盘引擎依赖这些固定路径。

Mac 重启后，在 Finder 中双击本目录的 `launch_gui.command`，或双击项目根目录的应用包，即可打开控制台。打开窗口本身不会自动启动实盘；请在界面中确认模式与状态后再启动。
